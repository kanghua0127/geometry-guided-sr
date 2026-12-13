import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from ggsr.data.paired_sr import pair_files
from ggsr.metrics.image_quality import uint8


DATASETS = ("Set5", "Set14", "B100", "Urban100", "Manga109")


def load_up_tensor(lr_path: Path, hr_hw: tuple[int, int]) -> torch.Tensor:
    h, w = hr_hw
    with Image.open(lr_path) as im:
        up = im.convert("RGB").resize((w, h), resample=Image.Resampling.LANCZOS)
    arr = np.array(up, dtype=np.float32) / 255.0
    return torch.from_numpy(arr.transpose(2, 0, 1).copy())[None]


def save_png(t_01: torch.Tensor, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(uint8(t_01[0])).save(path)


def pad_to_mult(x: torch.Tensor, mult: int = 64) -> tuple[torch.Tensor, int, int]:
    _, _, h, w = x.shape
    ph = (mult - h % mult) % mult
    pw = (mult - w % mult) % mult
    if ph == 0 and pw == 0:
        return x, h, w
    mode = "reflect" if (h > ph and w > pw) else "replicate"
    return F.pad(x, (0, pw, 0, ph), mode=mode), h, w


def run_tiled_or_full(fn, x_up: torch.Tensor, max_side: int = 896, tile: int = 640, overlap: int = 96) -> torch.Tensor:
    _, _, h, w = x_up.shape
    if max(h, w) <= max_side:
        xp, oh, ow = pad_to_mult(x_up, 64)
        out = fn(xp)
        return out[:, :, :oh, :ow].clamp(0.0, 1.0)

    # Smooth feathered tiling for very large images (e.g., Manga109 / large Urban100)
    stride = tile - overlap
    ys = list(range(0, max(1, h - tile + 1), stride))
    if ys[-1] + tile < h:
        ys.append(max(0, h - tile))
    xs = list(range(0, max(1, w - tile + 1), stride))
    if xs[-1] + tile < w:
        xs.append(max(0, w - tile))

    acc = None
    wgt = torch.zeros((1, 1, h, w), dtype=torch.float32, device=x_up.device)

    for y0 in ys:
        y1 = min(h, y0 + tile)
        for x0 in xs:
            x1 = min(w, x0 + tile)
            patch = x_up[:, :, y0:y1, x0:x1]
            pp, ph, pw = pad_to_mult(patch, 64)
            out_p = fn(pp)[:, :, :ph, :pw].float()
            if acc is None:
                acc = torch.zeros((out_p.shape[0], out_p.shape[1], h, w), dtype=torch.float32, device=x_up.device)

            # 2D raised-cosine / triangular feather weight
            wy = torch.ones((ph,), device=x_up.device, dtype=torch.float32)
            wx = torch.ones((pw,), device=x_up.device, dtype=torch.float32)
            ramp_y = min(overlap // 2, ph // 4)
            ramp_x = min(overlap // 2, pw // 4)
            if ramp_y > 0:
                r = torch.linspace(0.1, 1.0, ramp_y, device=x_up.device)
                if y0 > 0:
                    wy[:ramp_y] = r
                if y1 < h:
                    wy[-ramp_y:] = r.flip(0)
            if ramp_x > 0:
                r = torch.linspace(0.1, 1.0, ramp_x, device=x_up.device)
                if x0 > 0:
                    wx[:ramp_x] = r
                if x1 < w:
                    wx[-ramp_x:] = r.flip(0)
            w2d = (wy[:, None] * wx[None, :])[None, None]
            acc[:, :, y0:y1, x0:x1] += out_p * w2d
            wgt[:, :, y0:y1, x0:x1] += w2d

    return (acc / wgt.clamp_min(1e-6)).clamp(0.0, 1.0)


def run_v4_and_pisa(datasets: list[str], data_root: Path, out_root: Path, skip_existing: bool):
    from ggsr.models.struct_diff_v3 import StructDiffV3

    device = torch.device("cuda")
    gate_cfg = json.loads(Path("runs/phase_f_stage2/gate_cfg_selected.json").read_text())["cfg"]
    model = StructDiffV3(
        prior_ckpt="runs/phase_f_stage1/struct_prior_v2/last.pth",
        base_dtype=torch.bfloat16,
        attn_rank=96,
    ).to(device)
    sd = torch.load("runs/phase_f_stage2/struct_diff_v4/last.pth", map_location="cpu", weights_only=True)
    model.load_trainable_state_dict(sd["ema"])
    model.to(device).eval()

    with torch.no_grad():
        for ds in datasets:
            t0 = time.perf_counter()
            pairs = pair_files(str(data_root / ds / "HR"), str(data_root / ds / "LR_x4"))
            done = 0
            for key, hr_path, lr_path in pairs:
                p_pisa = out_root / ds / "outputs" / "pisa_global_1.0" / f"{key}.png"
                p_v4 = out_root / ds / "outputs" / "struct_v4_b05" / f"{key}.png"
                if skip_existing and p_pisa.exists() and p_v4.exists():
                    done += 1
                    continue
                with Image.open(hr_path) as im_hr:
                    w_hr, h_hr = im_hr.size
                x_up = load_up_tensor(lr_path, (h_hr, w_hr)).to(device)

                def _fn_both(xp):
                    base = model.extract_base(xp)
                    base["g_pix"], base["g_lat"] = model.compute_gate(base, gate_cfg)
                    sr_v4 = model.forward_from_base(
                        base, xp, gamma=1.0, beta=0.5, use_ckpt=False, gate_mode="dual_attn"
                    )["sr"]
                    return torch.cat([base["img_sem_base"].float(), sr_v4.float()], dim=1)

                both = run_tiled_or_full(_fn_both, x_up, max_side=896, tile=640, overlap=96)
                save_png(both[:, :3], p_pisa)
                save_png(both[:, 3:], p_v4)
                done += 1
            print(f"[PiSA + StructDiff-v4] {ds:10s} ({done} imgs) in {time.perf_counter() - t0:.1f}s", flush=True)


def run_tf1(datasets: list[str], data_root: Path, out_root: Path, skip_existing: bool):
    from ggsr.models.tangent_flow_sr import TangentFlowSR

    device = torch.device("cuda")
    gate_cfg = json.loads(Path("runs/phase_i_tangent/tangent_flow_sr/gate_cfg.json").read_text())["cfg"]
    model = TangentFlowSR(
        prior_ckpt="runs/phase_f_stage1/struct_prior_v2/last.pth",
        base_dtype=torch.bfloat16,
    ).to(device)
    sd = torch.load("runs/phase_i_tangent/tangent_flow_sr/last.pth", map_location="cpu", weights_only=True)
    model.load_trainable_state_dict(sd["ema"])
    model.to(device).eval()

    with torch.no_grad():
        for ds in datasets:
            t0 = time.perf_counter()
            pairs = pair_files(str(data_root / ds / "HR"), str(data_root / ds / "LR_x4"))
            done = 0
            for key, hr_path, lr_path in pairs:
                p_tf = out_root / ds / "outputs" / "tf_b05" / f"{key}.png"
                if skip_existing and p_tf.exists():
                    done += 1
                    continue
                with Image.open(hr_path) as im_hr:
                    w_hr, h_hr = im_hr.size
                x_up = load_up_tensor(lr_path, (h_hr, w_hr)).to(device)

                def _fn_tf(xp):
                    base = model.extract_base(xp, gate_cfg=gate_cfg)
                    return model.forward_from_base(base, xp, gamma=1.0, beta=0.5, use_ckpt=False)["sr"].float()

                sr_tf = run_tiled_or_full(_fn_tf, x_up, max_side=896, tile=640, overlap=96)
                save_png(sr_tf, p_tf)
                done += 1
            print(f"[TangentFlow-v1]      {ds:10s} ({done} imgs) in {time.perf_counter() - t0:.1f}s", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--which", choices=["v4_pisa", "tf1", "all"], default="all")
    p.add_argument("--datasets", nargs="+", default=list(DATASETS))
    p.add_argument("--data-root", default="data/classic_sr")
    p.add_argument("--out-root", default="runs/phase_j_classic5")
    p.add_argument("--skip-existing", action="store_true", default=True)
    args = p.parse_args()

    data_root = Path(args.data_root)
    out_root = Path(args.out_root)
    if args.which in ("v4_pisa", "all"):
        run_v4_and_pisa(args.datasets, data_root, out_root, args.skip_existing)
    if args.which in ("tf1", "all"):
        run_tf1(args.datasets, data_root, out_root, args.skip_existing)


if __name__ == "__main__":
    main()
