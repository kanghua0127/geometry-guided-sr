import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from ggsr.data.paired_sr import pair_files
from ggsr.metrics.image_quality import uint8
from ggsr.models.geo_ctrl_diff import GeoCtrlDiff


def load_rgb_tensor(path: Path) -> torch.Tensor:
    arr = np.array(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr.transpose(2, 0, 1).copy())


def geo_field_to_rgb(geo_3ch: torch.Tensor) -> np.ndarray:
    """Convert 3-ch [M_geo, cos2theta, sin2theta] -> HSV->RGB wheel visualization."""
    m = geo_3ch[0].clamp(0.0, 1.0).cpu().numpy()
    c2 = geo_3ch[1].clamp(-1.0, 1.0).cpu().numpy()
    s2 = geo_3ch[2].clamp(-1.0, 1.0).cpu().numpy()
    theta = 0.5 * np.arctan2(s2, c2)  # [-pi/2, pi/2]
    hue = ((theta % np.pi) / np.pi * 179.0).astype(np.uint8)
    sat = np.full_like(hue, 220, dtype=np.uint8)
    val = np.clip(np.round((0.15 + 0.85 * m) * 255.0), 0, 255).astype(np.uint8)
    hsv = np.stack([hue, sat, val], axis=-1)
    rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    return rgb


def main():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--sd-dir", default="checkpoints/sd-turbo")
    p.add_argument("--gamma", type=float, required=True)
    p.add_argument("--beta", type=float, default=None)
    p.add_argument("--hr-dir", required=True)
    p.add_argument("--lr-dir", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--tile-lr", type=int, default=128)
    p.add_argument("--overlap-lr", type=int, default=16)
    p.add_argument("--save-geo-dir", default="")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pairs = pair_files(args.hr_dir, args.lr_dir)

    sr_dir = Path(args.out_dir) / "outputs" / args.name
    sr_dir.mkdir(parents=True, exist_ok=True)
    geo_dir = Path(args.save_geo_dir) if args.save_geo_dir else None
    if geo_dir is not None:
        geo_dir.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    mode = ckpt.get("mode", "spatial")
    use_geo_attn = ckpt.get("use_geo_attn", True)
    beta_ckpt = ckpt.get("beta", 0.75)
    beta = beta_ckpt if args.beta is None else float(args.beta)
    stage = ckpt.get("stage", 2)
    lora_rank = ckpt.get("lora_rank", 16)

    model = GeoCtrlDiff(
        sd_dir=args.sd_dir,
        mode=mode,
        beta=beta,
        use_geo_attn=use_geo_attn,
        lora_rank=lora_rank,
        gradient_checkpointing=False,
    )
    model.load_stage1_anchor(ckpt)
    model.set_training_stage(1 if (stage == 1 or args.gamma == 0.0) else 2)
    model = model.to(device)
    if device.type == "cuda":
        model.cast_frozen_dtype(torch.bfloat16)
    model.eval()

    params_m = sum(p.numel() for p in model.parameters()) / 1e6
    added_m = sum(
        p.numel()
        for n, p in model.named_parameters()
        if any(k in n for k in ("pix_A", "pix_B", "sem_A", "sem_B", "skip_convs", "geo_predictor", "geo_mlps", "head_scale"))
    ) / 1e6

    latencies, peak_vrams = [], []
    for idx, (key, _, lr_path) in enumerate(pairs):
        lr_t = load_rgb_tensor(lr_path)[None].to(device)
        if device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats(device)
        t0 = time.perf_counter()
        with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            res = model.infer_tiled(
                lr_t,
                gamma=args.gamma,
                beta=beta,
                tile_lr=args.tile_lr,
                overlap_lr=args.overlap_lr,
                return_geo=(geo_dir is not None),
            )
            if geo_dir is not None:
                sr_t, geo_hr = res
                sr_t = sr_t[0].float().clamp(0.0, 1.0)
                geo_hr = geo_hr.float()
            else:
                sr_t = res[0].float().clamp(0.0, 1.0)
                geo_hr = None
        if device.type == "cuda":
            torch.cuda.synchronize()
            peak_vrams.append(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0))
        else:
            peak_vrams.append(0.0)
        latencies.append((time.perf_counter() - t0) * 1000.0)

        Image.fromarray(uint8(sr_t)).save(sr_dir / f"{key}.png")
        if geo_dir is not None and geo_hr is not None:
            m_u8 = (geo_hr[0, 0].clamp(0, 1).cpu().numpy() * 255.0).round().astype(np.uint8)
            Image.fromarray(m_u8).save(geo_dir / f"{key}_m.png")
            Image.fromarray(geo_field_to_rgb(geo_hr[0])).save(geo_dir / f"{key}_wheel.png")

        if (idx + 1) % 25 == 0 or (idx + 1) == len(pairs):
            print(f"[{args.name}] Inferred {idx + 1}/{len(pairs)}", flush=True)

    meta = {
        "name": args.name,
        "kind": f"diff_{mode}",
        "gamma": args.gamma,
        "beta": beta,
        "use_geo_attn": use_geo_attn,
        "params_m": params_m,
        "added_params_m": added_m,
        "latencies_ms": latencies,
        "peak_vrams_mb": peak_vrams,
    }
    (sr_dir / "timing.json").write_text(json.dumps(meta))
    print(f"[{args.name}] Done | mean latency={np.mean(latencies):.1f}ms | peak VRAM={np.max(peak_vrams):.1f}MB", flush=True)


if __name__ == "__main__":
    main()
