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
from ggsr.models.dat_wrapper import DATWrapper
from ggsr.models.swinir_wrapper import GeometryGuidedSwinIR, backbone as build_swinir_backbone


def official_swinir_forward(model, lr):
    h, w = lr.shape[-2:]
    hp = (h // 8 + 1) * 8 - h
    wp = (w // 8 + 1) * 8 - w
    lr_pad = torch.cat([lr, lr.flip(2)], 2)[:, :, : h + hp, :]
    lr_pad = torch.cat([lr_pad, lr_pad.flip(3)], 3)[:, :, :, : w + wp]
    return model(lr_pad)[:, :, : h * 4, : w * 4]


def load_model_for_method(method: str, backbone: str, checkpoint: str | None, device: torch.device, dat_tile: int | None):
    if method in ("nearest", "bicubic", "lanczos"):
        return None, 0.0
    if method == "swinir_m" or (method == "checkpoint" and backbone == "swinir"):
        base_ckpt = checkpoint if method == "checkpoint" else "checkpoints/pretrained/001_classicalSR_DIV2K_s48w8_SwinIR-M_x4.pth"
        if method == "swinir_m":
            model = GeometryGuidedSwinIR(build_swinir_backbone(base_ckpt, tiny=False), kind="none")
        else:
            obj = torch.load(base_ckpt, map_location="cpu", weights_only=False)
            state = obj["model"] if isinstance(obj, dict) and "model" in obj else obj
            base_model = build_swinir_backbone("checkpoints/pretrained/001_classicalSR_DIV2K_s48w8_SwinIR-M_x4.pth", tiny=False)
            if any(k.startswith("swinir.") for k in state):
                model = GeometryGuidedSwinIR(base_model, kind="none")
                model.load_state_dict(state, strict=True)
            else:
                model = GeometryGuidedSwinIR(base_model, kind="none")
                model.swinir.load_state_dict(state, strict=True)
        model = model.to(device).eval()
        params_m = sum(p.numel() for p in model.parameters()) / 1e6
        return model, params_m
    if method == "dat" or (method == "checkpoint" and backbone == "dat"):
        ckpt = checkpoint if method == "checkpoint" else "checkpoints/pretrained/DAT_x4.safetensors"
        model = DATWrapper(checkpoint=ckpt, tile=dat_tile, tile_overlap=32).to(device).eval()
        params_m = sum(p.numel() for p in model.parameters()) / 1e6
        return model, params_m
    raise ValueError(f"Unknown method={method}, backbone={backbone}")


def build_iqa_suite(device: torch.device, include_noref: bool = True):
    import pyiqa

    metrics = {
        "lpips": pyiqa.create_metric("lpips", device=device),
        "dists": pyiqa.create_metric("dists", device=device),
    }
    if include_noref:
        for name in ("clipiqa", "musiq", "niqe"):
            try:
                metrics[name] = pyiqa.create_metric(name, device=device)
            except Exception as e:
                print(f"[WARN] Could not load {name}: {e}", flush=True)
    return metrics


def load_rgb_tensor(path: Path) -> torch.Tensor:
    arr = np.array(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr.transpose(2, 0, 1).copy())


def _cpu_worker_init():
    torch.set_num_threads(1)


def _compute_cpu_metrics(task):
    key, sr_path_s, hr_path_s, roi_xywh, skip_struct = task
    sr_t = load_rgb_tensor(Path(sr_path_s))
    hr_t = load_rgb_tensor(Path(hr_path_s))
    row = {"id": key, **quality(sr_t, hr_t)}
    if not skip_struct:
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


def main():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    p = argparse.ArgumentParser()
    p.add_argument("--method", required=True, choices=["nearest", "bicubic", "lanczos", "swinir_m", "dat", "checkpoint"])
    p.add_argument("--name", default=None)
    p.add_argument("--backbone", default="swinir", choices=["swinir", "dat"])
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--hr-dir", default="data/DIV2K_full/DIV2K_valid_HR")
    p.add_argument("--lr-dir", default="data/DIV2K_full/DIV2K_valid_LR_bicubic/X4")
    p.add_argument("--out-dir", default="runs/ntire2026")
    p.add_argument("--roi-json", default="reports/architecture_selection.json")
    p.add_argument("--dat-tile", type=int, default=256)
    p.add_argument("--cpu-workers", type=int, default=16)
    p.add_argument("--no-noref", action="store_true")
    p.add_argument("--skip-infer", action="store_true")
    p.add_argument("--skip-iqa", action="store_true")
    p.add_argument("--skip-struct", action="store_true")
    args = p.parse_args()

    name = args.name or args.method
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pairs = pair_files(args.hr_dir, args.lr_dir)

    sr_dir = Path(args.out_dir) / "outputs" / name
    eval_dir = Path(args.out_dir) / "eval" / name
    sr_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    roi_map = {}
    if args.roi_json and Path(args.roi_json).exists():
        roi_cfg = json.loads(Path(args.roi_json).read_text())
        for item in roi_cfg.get("images", []):
            roi_map[item["id"]] = item["roi_lr_xywh"]

    model, params_m = load_model_for_method(args.method, args.backbone, args.checkpoint, device, args.dat_tile)

    latencies = []
    peak_vrams = []

    if not args.skip_infer:
        resample_map = {
            "nearest": Image.Resampling.NEAREST,
            "bicubic": Image.Resampling.BICUBIC,
            "lanczos": Image.Resampling.LANCZOS,
        }
        for idx, (key, hr_path, lr_path) in enumerate(pairs):
            out_path = sr_dir / f"{key}.png"
            if args.method in resample_map:
                lr_img = Image.open(lr_path).convert("RGB")
                t0 = time.perf_counter()
                sr_img = lr_img.resize((lr_img.width * 4, lr_img.height * 4), resample=resample_map[args.method])
                latencies.append((time.perf_counter() - t0) * 1000.0)
                peak_vrams.append(0.0)
                sr_img.save(out_path)
            else:
                lr_t = load_rgb_tensor(lr_path)[None].to(device)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats(device)
                t0 = time.perf_counter()
                with torch.no_grad():
                    if args.method == "swinir_m" or args.backbone == "swinir":
                        sr_t = official_swinir_forward(model, lr_t)[0]
                    else:
                        try:
                            sr_t = model(lr_t)[0]
                        except torch.cuda.OutOfMemoryError:
                            torch.cuda.empty_cache()
                            model.tile = 192
                            sr_t = model(lr_t)[0]
                if device.type == "cuda":
                    torch.cuda.synchronize()
                    peak_vrams.append(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0))
                else:
                    peak_vrams.append(0.0)
                latencies.append((time.perf_counter() - t0) * 1000.0)
                Image.fromarray(uint8(sr_t)).save(out_path)
            if (idx + 1) % 25 == 0 or (idx + 1) == len(pairs):
                print(f"[{name}] Inferred {idx + 1}/{len(pairs)}", flush=True)

    if model is not None:
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Parallel CPU metrics (PSNR/SSIM/Edge F1/Orientation MAE)
    t_cpu0 = time.perf_counter()
    tasks = [(key, str(sr_dir / f"{key}.png"), str(hr_path), roi_map.get(key), args.skip_struct) for key, hr_path, _ in pairs]
    with cf.ProcessPoolExecutor(max_workers=args.cpu_workers, initializer=_cpu_worker_init) as ex:
        cpu_results = list(ex.map(_compute_cpu_metrics, tasks))
    print(f"[{name}] CPU fidelity+struct metrics done in {time.perf_counter() - t_cpu0:.1f}s", flush=True)

    rows = []
    roi_rows = []
    for idx, (row, rrow) in enumerate(cpu_results):
        if latencies:
            row["latency_ms"] = latencies[idx]
            row["peak_vram_mb"] = peak_vrams[idx]
        rows.append(row)
        if rrow is not None:
            roi_rows.append(rrow)

    iqa = {} if args.skip_iqa else build_iqa_suite(device, include_noref=not args.no_noref)
    if iqa:
        t_gpu0 = time.perf_counter()
        roi_idx_map = {r["id"]: r for r in roi_rows}
        for idx, (key, hr_path, _) in enumerate(pairs):
            sr_t = load_rgb_tensor(sr_dir / f"{key}.png")
            hr_t = load_rgb_tensor(hr_path)
            sr_b = sr_t[None].to(device)
            hr_b = hr_t[None].to(device)
            with torch.no_grad():
                for mname, mfn in iqa.items():
                    try:
                        val = mfn(sr_b, hr_b) if mname in ("lpips", "dists") else mfn(sr_b)
                        rows[idx][mname] = float(val.item())
                    except Exception as e:
                        print(f"[WARN] {key} {mname} failed: {e}", flush=True)
                        rows[idx][mname] = None
            if key in roi_map:
                x, y, w, h = roi_map[key]
                hx, hy, hw, hh = x * 4, y * 4, w * 4, h * 4
                sr_roi = sr_t[:, hy : hy + hh, hx : hx + hw][None].to(device)
                hr_roi = hr_t[:, hy : hy + hh, hx : hx + hw][None].to(device)
                with torch.no_grad():
                    if "lpips" in iqa:
                        roi_idx_map[key]["lpips"] = float(iqa["lpips"](sr_roi, hr_roi).item())
                    if "dists" in iqa:
                        roi_idx_map[key]["dists"] = float(iqa["dists"](sr_roi, hr_roi).item())
            if (idx + 1) % 25 == 0 or (idx + 1) == len(pairs):
                print(f"[{name}] IQA {idx + 1}/{len(pairs)}", flush=True)
        print(f"[{name}] GPU IQA metrics done in {time.perf_counter() - t_gpu0:.1f}s", flush=True)

    keys = list(dict.fromkeys(k for r in rows for k in r))
    with (eval_dir / "per_image.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    summary = {"name": name, "method": args.method, "backbone": args.backbone, "images": len(rows), "params_m": params_m}
    for k in keys:
        if k == "id":
            continue
        vals = [r[k] for r in rows if r.get(k) is not None and np.isfinite(r[k])]
        if vals:
            summary[k] = float(np.mean(vals))

    if all(k in summary for k in ("lpips", "dists", "clipiqa", "musiq", "niqe")):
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
