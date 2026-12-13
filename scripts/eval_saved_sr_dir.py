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


def build_iqa_suite(device: torch.device):
    import pyiqa

    metrics = {
        "lpips": pyiqa.create_metric("lpips", device=device),
        "dists": pyiqa.create_metric("dists", device=device),
    }
    for name in ("clipiqa", "musiq", "niqe"):
        metrics[name] = pyiqa.create_metric(name, device=device)
    return metrics


def generate_baseline_outputs(kind: str, pairs, sr_dir: Path, device: torch.device):
    sr_dir.mkdir(parents=True, exist_ok=True)
    latencies, peak_vrams = [], []
    if kind == "bicubic":
        params_m = 0.0
        for _, _, lr_path in pairs:
            t0 = time.perf_counter()
            with Image.open(lr_path) as im:
                rgb = im.convert("RGB")
                up = rgb.resize((rgb.width * 4, rgb.height * 4), resample=Image.Resampling.BICUBIC)
            up.save(sr_dir / f"{lr_path.stem.removesuffix('x4')}.png")
            latencies.append((time.perf_counter() - t0) * 1000.0)
            peak_vrams.append(0.0)
    elif kind == "swinir_m":
        base_ckpt = "checkpoints/pretrained/001_classicalSR_DIV2K_s48w8_SwinIR-M_x4.pth"
        model = GeometryGuidedSwinIR(build_swinir_backbone(base_ckpt, tiny=False), kind="none").to(device).eval()
        params_m = sum(p.numel() for p in model.parameters()) / 1e6
        for key, _, lr_path in pairs:
            lr_t = load_rgb_tensor(lr_path)[None].to(device)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats(device)
            t0 = time.perf_counter()
            with torch.no_grad():
                sr_t = official_swinir_forward(model, lr_t)[0]
            torch.cuda.synchronize()
            peak_vrams.append(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0))
            latencies.append((time.perf_counter() - t0) * 1000.0)
            Image.fromarray(uint8(sr_t)).save(sr_dir / f"{key}.png")
        del model
        torch.cuda.empty_cache()
    else:
        raise ValueError(f"Unsupported kind: {kind}")
    return {"kind": kind, "params_m": params_m, "latencies_ms": latencies, "peak_vrams_mb": peak_vrams}


def main():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--kind", default="saved", choices=["saved", "bicubic", "swinir_m"])
    p.add_argument("--hr-dir", required=True)
    p.add_argument("--lr-dir", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--roi-json", default="")
    p.add_argument("--cpu-workers", type=int, default=16)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pairs = pair_files(args.hr_dir, args.lr_dir)
    sr_dir = Path(args.out_dir) / "outputs" / args.name
    eval_dir = Path(args.out_dir) / "eval" / args.name
    eval_dir.mkdir(parents=True, exist_ok=True)

    if args.kind != "saved":
        timing = generate_baseline_outputs(args.kind, pairs, sr_dir, device)
    else:
        timing_path = sr_dir / "timing.json"
        timing = json.loads(timing_path.read_text()) if timing_path.exists() else {}

    roi_map = {}
    if args.roi_json and Path(args.roi_json).exists():
        roi_cfg = json.loads(Path(args.roi_json).read_text())
        for item in roi_cfg.get("images", []):
            roi_map[item["id"]] = item["roi_lr_xywh"]

    tasks = [(key, str(sr_dir / f"{key}.png"), str(hr_path), roi_map.get(key)) for key, hr_path, _ in pairs]
    with cf.ProcessPoolExecutor(max_workers=args.cpu_workers, initializer=_cpu_worker_init) as ex:
        cpu_results = list(ex.map(_compute_cpu_metrics, tasks))

    latencies = timing.get("latencies_ms", [0.0] * len(pairs))
    vrams = timing.get("peak_vrams_mb", [0.0] * len(pairs))
    rows, roi_rows = [], []
    for idx, (row, rrow) in enumerate(cpu_results):
        row["latency_ms"] = latencies[idx] if idx < len(latencies) else 0.0
        row["peak_vram_mb"] = vrams[idx] if idx < len(vrams) else 0.0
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

    summary = {
        "name": args.name,
        "kind": timing.get("kind", args.kind),
        "gamma": timing.get("gamma", None),
        "beta": timing.get("beta", None),
        "use_geo_attn": timing.get("use_geo_attn", None),
        "images": len(rows),
        "params_m": timing.get("params_m", 0.0),
        "added_params_m": timing.get("added_params_m", 0.0),
    }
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
            rw = csv.DictWriter(f, fieldnames=rkeys)
            rw.writeheader()
            rw.writerows(roi_rows)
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
