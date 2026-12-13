import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import hsv_to_rgb
import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from ggsr.data.paired_sr import pair_files
from ggsr.models.struct_prior_net import (
    StructPriorPredictor,
    StructPriorPredictorV2,
    extract_hr_struct_targets,
)


def load_rgb(path: Path) -> torch.Tensor:
    arr = np.array(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr.transpose(2, 0, 1).copy())[None]


def load_up_lanczos(lr_path: Path, size: int = 512) -> torch.Tensor:
    with Image.open(lr_path) as im:
        up = im.convert("RGB").resize((size, size), resample=Image.Resampling.LANCZOS)
    return torch.from_numpy(np.array(up, dtype=np.float32).transpose(2, 0, 1).copy())[None] / 255.0


def best_patch(hr_u8: np.ndarray, patch: int = 256):
    g = hr_u8.astype(np.float32).mean(axis=2)
    gx = np.abs(np.diff(g, axis=1, prepend=g[:, :1]))
    gy = np.abs(np.diff(g, axis=0, prepend=g[:1, :]))
    e = gx + gy
    h, w = e.shape
    best_s, best_xy = -1.0, (0, 0)
    for y in range(0, h - patch + 1, 32):
        for x in range(0, w - patch + 1, 32):
            s = float(e[y : y + patch, x : x + patch].mean())
            if s > best_s:
                best_s = s
                best_xy = (x, y)
    return best_xy


def ori_sketch_rgb(c2: torch.Tensor, s2: torch.Tensor, edge: torch.Tensor) -> np.ndarray:
    c2_np = c2[0, 0].cpu().numpy()
    s2_np = s2[0, 0].cpu().numpy()
    ed_np = edge[0, 0].cpu().numpy()
    theta = 0.5 * np.arctan2(s2_np, c2_np)
    hue = np.mod(theta, np.pi) / np.pi
    sat = np.full_like(hue, 0.92)
    val = np.clip(ed_np * 1.45, 0.0, 1.0)
    hsv = np.stack([hue, sat, val], axis=-1)
    return np.clip(hsv_to_rgb(hsv), 0.0, 1.0)


def compute_metrics(pred: dict, pred_dino: torch.Tensor, gt: dict, gt_dino: torch.Tensor) -> dict[str, float]:
    m_p, m_g = pred["m"], gt["m"]
    m_mae = float((m_p - m_g).abs().mean())
    m_dice = float((2.0 * (m_p * m_g).sum() + 1e-6) / (m_p.sum() + m_g.sum() + 1e-6))

    geo25 = m_g >= torch.quantile(m_g, 0.75)
    cos2_diff = (pred["c2"] * gt["c2"] + pred["s2"] * gt["s2"]).clamp(-1.0, 1.0)
    ang_deg = 0.5 * torch.rad2deg(torch.acos(cos2_diff))
    geo25_ori_deg = float(ang_deg[geo25].mean())

    gn_p = torch.sqrt(pred["gx"] ** 2 + pred["gy"] ** 2 + 1e-8)
    gn_g = torch.sqrt(gt["gx"] ** 2 + gt["gy"] ** 2 + 1e-8)
    g_cos = (pred["gx"] * gt["gx"] + pred["gy"] * gt["gy"]) / (gn_p * gn_g)
    geo25_grad_cos = float(g_cos[geo25].mean())

    dino_hr_cos = float(F.cosine_similarity(pred_dino, gt_dino, dim=1).mean())
    return {
        "m_mae": m_mae,
        "m_dice": m_dice,
        "geo25_ori_deg": geo25_ori_deg,
        "geo25_grad_cos": geo25_grad_cos,
        "dino_hr_cos": dino_hr_cos,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt-v1", default="runs/phase_f_stage1/struct_prior_v1/last.pth")
    p.add_argument("--ckpt-v2", default="runs/phase_f_stage1/struct_prior_v2/last.pth")
    p.add_argument("--out-dir", default="reports/phase_f_stage1")
    args = p.parse_args()

    device = torch.device("cuda")
    m_v1 = StructPriorPredictor(dino_dir="checkpoints/dinov2-small", dino_dtype=torch.bfloat16).to(device)
    has_v1 = Path(args.ckpt_v1).exists()
    if has_v1:
        sd1 = torch.load(args.ckpt_v1, map_location="cpu", weights_only=True)
        m_v1.load_trainable_state_dict(sd1["ema"])
    m_v1.to(device).eval()

    m_v2 = StructPriorPredictorV2(dino_dir="checkpoints/dinov2-small", dino_dtype=torch.bfloat16).to(device)
    sd2 = torch.load(args.ckpt_v2, map_location="cpu", weights_only=True)
    m_v2.load_trainable_state_dict(sd2["ema"])
    m_v2.to(device).eval()

    pairs = pair_files("data/PK16/HR", "data/PK16/LR_x4")
    methods = ["lr_xup", "pisa_pix", "pisa_global_1.0"]
    if has_v1:
        methods.append("struct_prior_v1")
    methods.append("struct_prior_v2")
    per_method_rows = {m: {} for m in methods}

    chosen = ["urban_img_092", "urban_img_061", "urban_img_044", "drealsr_Canon_40", "drealsr_P1140122"]
    vis_cache = {}

    with torch.no_grad():
        for key, hr_path, lr_path in pairs:
            hr = load_rgb(hr_path).to(device)
            x_up = load_up_lanczos(lr_path, size=512).to(device)
            p_pix = load_rgb(Path("runs/phase_d_pk/outputs/pisa_pix") / f"{key}.png").to(device)
            p_sem = load_rgb(Path("runs/phase_d_pk/outputs/pisa_global_1.0") / f"{key}.png").to(device)

            gt = extract_hr_struct_targets(m_v2.ms_geo, hr)
            gt_dino = m_v2.dino_extractor(hr, (64, 64))

            lr_st = extract_hr_struct_targets(m_v2.ms_geo, x_up)
            lr_dino = m_v2.dino_extractor(x_up, (64, 64))
            per_method_rows["lr_xup"][key] = compute_metrics(lr_st, lr_dino, gt, gt_dino)

            pix_st = extract_hr_struct_targets(m_v2.ms_geo, p_pix)
            pix_dino = m_v2.dino_extractor(p_pix, (64, 64))
            per_method_rows["pisa_pix"][key] = compute_metrics(pix_st, pix_dino, gt, gt_dino)

            sem_st = extract_hr_struct_targets(m_v2.ms_geo, p_sem)
            sem_dino = m_v2.dino_extractor(p_sem, (64, 64))
            per_method_rows["pisa_global_1.0"][key] = compute_metrics(sem_st, sem_dino, gt, gt_dino)

            if has_v1:
                pred1 = m_v1(x_up, dino_lr=lr_dino)
                per_method_rows["struct_prior_v1"][key] = compute_metrics(pred1, pred1["dino_hr_pred"], gt, gt_dino)
            else:
                pred1 = lr_st

            pred2 = m_v2(x_up, p_pix, p_sem, dino_pix=pix_dino, dino_sem=sem_dino)
            per_method_rows["struct_prior_v2"][key] = compute_metrics(pred2, pred2["dino_hr_pred"], gt, gt_dino)

            if key in chosen:
                lr_near = np.array(
                    Image.open(lr_path).convert("RGB").resize((512, 512), resample=Image.Resampling.NEAREST)
                )
                hr_u8 = np.array(Image.open(hr_path).convert("RGB"))
                vis_cache[key] = {
                    "hr_u8": hr_u8,
                    "lr_near": lr_near,
                    "pisa_sketch": ori_sketch_rgb(sem_st["c2"], sem_st["s2"], sem_st["edge"]),
                    "v1_sketch": ori_sketch_rgb(pred1["c2"], pred1["s2"], pred1["edge"]),
                    "v2_m": pred2["m"][0, 0].clamp(0.0, 1.0).cpu().numpy(),
                    "v2_sketch": ori_sketch_rgb(pred2["c2"], pred2["s2"], pred2["edge"]),
                    "hr_sketch": ori_sketch_rgb(gt["c2"], gt["s2"], gt["edge"]),
                }

    subsets = {
        "All-16": lambda k: True,
        "Urban8": lambda k: k.startswith("urban_"),
        "DRealSR8": lambda k: k.startswith("drealsr_"),
    }
    metrics = ("m_mae", "m_dice", "geo25_ori_deg", "geo25_grad_cos", "dino_hr_cos")
    summary = {}
    for sname, pred_fn in subsets.items():
        summary[sname] = {}
        print(f"=== {sname} Stage-1 HR Structure Prior Evaluation (v1 vs v2 vs PiSA-SR) ===")
        hdr = f"{'Method':<18} | {'m_MAE ↓':>8} | {'m_Dice ↑':>8} | {'Geo25 Ori° ↓':>12} | {'Geo25 GradCos ↑':>15} | {'DINO_HR Cos ↑':>13}"
        print(hdr)
        print("-" * len(hdr))
        for mname in methods:
            rows = [v for k, v in per_method_rows[mname].items() if pred_fn(k)]
            agg = {k: float(np.mean([r[k] for r in rows])) for k in metrics}
            summary[sname][mname] = agg
            print(
                f"{mname:<18} | {agg['m_mae']:8.4f} | {agg['m_dice']:8.4f} | "
                f"{agg['geo25_ori_deg']:12.2f} | {agg['geo25_grad_cos']:15.4f} | {agg['dino_hr_cos']:13.4f}"
            )
        print()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "stage1_pk16_v2_summary.json").write_text(json.dumps(summary, indent=2))

    cols = [
        ("Degraded LR", "lr_near", False),
        ("PiSA-SR (1.0)\nOri-Sketch", "pisa_sketch", False),
        ("Stage-1 v1 (LR-Only)\nOri-Sketch", "v1_sketch", False),
        ("Ours Stage-1 v2\nCoherence (m_hat)", "v2_m", True),
        ("Ours Stage-1 v2\nOri-Sketch", "v2_sketch", False),
        ("Ground-Truth HR\nOri-Sketch", "hr_sketch", False),
    ]
    fig, axes = plt.subplots(len(chosen), len(cols), figsize=(18.5, 14.5), dpi=200)
    for r_idx, key in enumerate(chosen):
        vc = vis_cache[key]
        x0, y0 = best_patch(vc["hr_u8"], patch=256)
        for c_idx, (title, ck, is_gray) in enumerate(cols):
            ax = axes[r_idx, c_idx]
            patch = vc[ck][y0 : y0 + 256, x0 : x0 + 256]
            if is_gray:
                ax.imshow(patch, cmap="inferno", vmin=0.0, vmax=1.0)
            else:
                ax.imshow(patch)
            ax.set_xticks([])
            ax.set_yticks([])
            if r_idx == 0:
                ax.set_title(title, fontsize=9.2, fontweight="bold", pad=6)
            if c_idx == 0:
                ax.set_ylabel(key, fontsize=8.8, fontweight="bold")
            if c_idx == 1:
                r = per_method_rows["pisa_global_1.0"][key]
                ax.set_xlabel(f"Ori {r['geo25_ori_deg']:.1f}° | GC {r['geo25_grad_cos']:.3f} | DINO {r['dino_hr_cos']:.3f}", fontsize=6.6)
            elif c_idx == 2 and has_v1:
                r = per_method_rows["struct_prior_v1"][key]
                ax.set_xlabel(f"Ori {r['geo25_ori_deg']:.1f}° | GC {r['geo25_grad_cos']:.3f} | DINO {r['dino_hr_cos']:.3f}", fontsize=6.6)
            elif c_idx == 3:
                r = per_method_rows["struct_prior_v2"][key]
                ax.set_xlabel(f"m_Dice {r['m_dice']:.3f} | m_MAE {r['m_mae']:.3f}", fontsize=6.8)
            elif c_idx == 4:
                r = per_method_rows["struct_prior_v2"][key]
                ax.set_xlabel(f"Ori {r['geo25_ori_deg']:.1f}° | GC {r['geo25_grad_cos']:.3f} | DINO {r['dino_hr_cos']:.3f}", fontsize=6.6)

    plt.tight_layout()
    vis_path = out_dir / "stage1_struct_prior_v2_pk16.png"
    plt.savefig(vis_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("Saved", vis_path)


if __name__ == "__main__":
    main()
