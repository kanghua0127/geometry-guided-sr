import argparse
import concurrent.futures as cf
import csv
import json
import os
import time
from pathlib import Path

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import numpy as np
import torch
from PIL import Image

from ggsr.data.paired_sr import pair_files
from ggsr.metrics.image_quality import quality, uint8
from ggsr.metrics.structure_quality import edge_f1, orientation_mae
from ggsr.models.controllable_swinir import ControllableSwinIR
from ggsr.models.spatial_residual_ctrl import SpatialResidualCtrlSwinIR
from ggsr.models.swinir_wrapper import GeometryGuidedSwinIR, backbone as build_swinir_backbone


def official_swinir_forward(model, lr):
    h, w = lr.shape[-2:]
    hp = (h // 8 + 1) * 8 - h
    wp = (w // 8 + 1) * 8 - w
    lr_pad = torch.cat([lr, lr.flip(2)], 2)[:, :, : h + hp, :]
    lr_pad = torch.cat([lr_pad, lr_pad.flip(3)], 3)[:, :, :, : w + wp]
    return model(lr_pad)[:, :, : h * 4, : w * 4]


def load_rgb_tensor(path: Path) -> torch.Tensor:
    arr = np.array(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr.transpose(2, 0, 1).copy())


def _cpu_worker_init():
    torch.set_num_threads(1)


def _compute_cpu_metrics(task):
    key, sr_path_s, hr_path_s, roi_xywh = task
    sr_t = load_rgb_tensor(Path(sr_path_s))
    hr_t = load_rgb_tensor(Path(hr_path_s))
    row = {"id": key, **quality(sr_t, hr_t)}
    sr_np = sr_t.numpy().transpose(1, 2, 0)
    hr_np = hr_t.numpy().transpose(1, 2, 0)
    row["edge_f1"] = edge_f1(sr_np.mean(-1), hr_np.mean(-1))
    row["orientation_mae"] = orientation_mae(sr_np, hr_np)
    rrow = None
    if roi_xywh is not None:
        x, y, w, h = roi_xywh
        hx, hy, hw, hh = x * 4, y * 4, w * 4, h * 4
        sr_roi = sr_t[:, hy : hy + hh, hx : hx + hw]
        hr_roi = hr_t[:, hy : hy + hh, hx : hx + hw]
        rrow = {"id": key, **quality(sr_roi, hr_roi)}
        sr_rnp = sr_roi.numpy().transpose(1, 2, 0)
        hr_rnp = hr_roi.numpy().transpose(1, 2, 0)
        rrow["edge_f1"] = edge_f1(sr_rnp.mean(-1), hr_rnp.mean(-1))
        rrow["orientation_mae"] = orientation_mae(sr_rnp, hr_rnp)
    return row, rrow


def build_dni_model(gamma: float, device: torch.device):
    base_ckpt = "checkpoints/pretrained/001_classicalSR_DIV2K_s48w8_SwinIR-M_x4.pth"
    perc_ckpt = "runs/phase_a/train/gan_uniform/last.pth"
    m_base = GeometryGuidedSwinIR(build_swinir_backbone(base_ckpt, tiny=False), kind="none")
    obj = torch.load(perc_ckpt, map_location="cpu", weights_only=False)
    perc_state = obj["model"] if isinstance(obj, dict) and "model" in obj else obj
    base_state = m_base.state_dict()
    interp = {}
    for k, v in base_state.items():
        if k in perc_state and perc_state[k].shape == v.shape:
            interp[k] = (1.0 - gamma) * v + gamma * perc_state[k].to(v.dtype)
        else:
            interp[k] = v
    m_base.load_state_dict(interp, strict=True)
    return m_base.to(device).eval()


def build_ctrl_model(checkpoint: str, kind: str, mode: str, beta: float | None, device: torch.device):
    base_ckpt = "checkpoints/pretrained/001_classicalSR_DIV2K_s48w8_SwinIR-M_x4.pth"
    obj = torch.load(checkpoint, map_location="cpu", weights_only=False)
    use_mode = obj.get("mode", mode)
    use_beta = obj.get("beta", 0.75) if beta is None else beta
    cls = SpatialResidualCtrlSwinIR if kind == "res" else ControllableSwinIR
    m = cls.from_pretrained(base_ckpt, mode=use_mode, beta=use_beta)
    m.load_state_dict(obj["model"], strict=True)
    return m.to(device).eval()


def build_iqa_suite(device: torch.device):
    import pyiqa

    metrics = {
        "lpips": pyiqa.create_metric("lpips", device=device),
        "dists": pyiqa.create_metric("dists", device=device),
    }
    for name in ("clipiqa", "musiq", "niqe"):
        metrics[name] = pyiqa.create_metric(name, device=device)
    return metrics


def main():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    p = argparse.ArgumentParser()
    p.add_argument("--kind", required=True, choices=["dni", "ctrl", "res"])
    p.add_argument("--name", required=True)
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--mode", default="spatial", choices=["spatial", "global"])
    p.add_argument("--gamma", type=float, required=True)
    p.add_argument("--beta", type=float, default=None)
    p.add_argument("--hr-dir", required=True)
    p.add_argument("--lr-dir", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--roi-json", default="")
    p.add_argument("--cpu-workers", type=int, default=16)
    p.add_argument("--save-geo-dir", default="")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pairs = pair_files(args.hr_dir, args.lr_dir)

    sr_dir = Path(args.out_dir) / "outputs" / args.name
    eval_dir = Path(args.out_dir) / "eval" / args.name
    sr_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)
    geo_dir = Path(args.save_geo_dir) if args.save_geo_dir else None
    if geo_dir is not None:
        geo_dir.mkdir(parents=True, exist_ok=True)

    roi_map = {}
    if args.roi_json and Path(args.roi_json).exists():
        roi_cfg = json.loads(Path(args.roi_json).read_text())
        for item in roi_cfg.get("images", []):
            roi_map[item["id"]] = item["roi_lr_xywh"]

    if args.kind == "dni":
        model = build_dni_model(args.gamma, device)
    else:
        assert args.checkpoint is not None
        model = build_ctrl_model(args.checkpoint, args.kind, args.mode, args.beta, device)
    params_m = sum(p.numel() for p in model.parameters()) / 1e6

    latencies, peak_vrams = [], []
    for idx, (key, _, lr_path) in enumerate(pairs):
        lr_t = load_rgb_tensor(lr_path)[None].to(device)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)
        t0 = time.perf_counter()
        with torch.no_grad():
            if args.kind == "dni":
                sr_t = official_swinir_forward(model, lr_t)[0]
                m_hat = None
            else:
                if geo_dir is not None:
                    sr_t, m_hat = model(lr_t, gamma=args.gamma, beta=args.beta, return_geo=True)
                else:
                    sr_t = model(lr_t, gamma=args.gamma, beta=args.beta, return_geo=False)
                    m_hat = None
                sr_t = sr_t[0]
        torch.cuda.synchronize()
        peak_vrams.append(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0))
        latencies.append((time.perf_counter() - t0) * 1000.0)
        Image.fromarray(uint8(sr_t)).save(sr_dir / f"{key}.png")
        if geo_dir is not None and m_hat is not None:
            g_u8 = (m_hat[0, 0].clamp(0, 1).cpu().numpy() * 255.0).round().astype(np.uint8)
            Image.fromarray(g_u8).save(geo_dir / f"{key}.png")
        if (idx + 1) % 25 == 0 or (idx + 1) == len(pairs):
            print(f"[{args.name}] Inferred {idx + 1}/{len(pairs)}", flush=True)

    del model
    torch.cuda.empty_cache()

    tasks = [(key, str(sr_dir / f"{key}.png"), str(hr_path), roi_map.get(key)) for key, hr_path, _ in pairs]
    with cf.ProcessPoolExecutor(max_workers=args.cpu_workers, initializer=_cpu_worker_init) as ex:
        cpu_results = list(ex.map(_compute_cpu_metrics, tasks))

    rows, roi_rows = [], []
    for idx, (row, rrow) in enumerate(cpu_results):
        row["latency_ms"] = latencies[idx]
        row["peak_vram_mb"] = peak_vrams[idx]
        rows.append(row)
        if rrow is not None:
            roi_rows.append(rrow)

    iqa = build_iqa_suite(device)
    roi_idx_map = {r["id"]: r for r in roi_rows}
    for idx, (key, hr_path, _) in enumerate(pairs):
        sr_t = load_rgb_tensor(sr_dir / f"{key}.png")
        hr_t = load_rgb_tensor(hr_path)
        sr_b = sr_t[None].to(device)
        hr_b = hr_t[None].to(device)
        with torch.no_grad():
            for mname, mfn in iqa.items():
                val = mfn(sr_b, hr_b) if mname in ("lpips", "dists") else mfn(sr_b)
                rows[idx][mname] = float(val.item())
        if key in roi_map:
            x, y, w, h = roi_map[key]
            hx, hy, hw, hh = x * 4, y * 4, w * 4, h * 4
            sr_roi = sr_t[:, hy : hy + hh, hx : hx + hw][None].to(device)
            hr_roi = hr_t[:, hy : hy + hh, hx : hx + hw][None].to(device)
            with torch.no_grad():
                roi_idx_map[key]["lpips"] = float(iqa["lpips"](sr_roi, hr_roi).item())
                roi_idx_map[key]["dists"] = float(iqa["dists"](sr_roi, hr_roi).item())

    keys = list(dict.fromkeys(k for r in rows for k in r))
    with (eval_dir / "per_image.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    summary = {"name": args.name, "kind": args.kind, "gamma": args.gamma, "images": len(rows), "params_m": params_m}
    for k in keys:
        if k == "id":
            continue
        vals = [r[k] for r in rows if r.get(k) is not None and np.isfinite(r[k])]
        if vals:
            summary[k] = float(np.mean(vals))

    summary["ntire_perceptual_5"] = (
        (1.0 - summary["lpips"])
        + (1.0 - summary["dists"])
        + summary["clipiqa"]
        + summary["musiq"] / 100.0
        + max(0.0, (10.0 - summary["niqe"]) / 10.0)
    )

    if roi_rows:
        rkeys = list(dict.fromkeys(k for r in roi_rows for k in r))
        with (eval_dir / "roi_per_image.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=rkeys)
            w.writeheader()
            w.writerows(roi_rows)
        for k in rkeys:
            if k == "id":
                continue
            vals = [r[k] for r in roi_rows if r.get(k) is not None and np.isfinite(r[k])]
            if vals:
                summary[f"roi_{k}"] = float(np.mean(vals))

    (eval_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
