import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from ggsr.data.paired_sr import pair_files
from ggsr.losses.decoupled_gan_loss import MultiScaleGeoLoss


def load_rgb(path: Path) -> torch.Tensor:
    arr = np.array(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr.transpose(2, 0, 1).copy())[None]


def rgb_to_y(img: torch.Tensor) -> torch.Tensor:
    r, g, b = img[:, 0:1], img[:, 1:2], img[:, 2:3]
    return 16.0 + (65.481 * r + 128.553 * g + 24.966 * b)


def masked_psnr(sr_y: torch.Tensor, hr_y: torch.Tensor, mask: torch.Tensor) -> float:
    mse = float((((sr_y - hr_y) ** 2)[mask]).mean().item())
    if mse <= 1e-12:
        return 99.0
    return float(10.0 * np.log10((255.0 ** 2) / mse))


def load_pi(eval_dir: Path):
    p = eval_dir / "per_image.csv"
    if not p.exists():
        return {}
    with p.open() as f:
        return {
            r["id"]: {
                k: (v if k == "id" else (float(v) if v not in ("", "None", "nan") else np.nan))
                for k, v in r.items()
            }
            for r in csv.DictReader(f)
        }


def compute_ntire_p5(d: dict) -> float:
    return float(
        (1.0 - d["lpips"])
        + (1.0 - d["dists"])
        + d["clipiqa"]
        + d["musiq"] / 100.0
        + max(0.0, (10.0 - d["niqe"]) / 10.0)
    )


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pk_root = Path("runs/phase_d_pk")
    pairs = pair_files("data/PK16/HR", "data/PK16/LR_x4")
    ms_geo = MultiScaleGeoLoss().to(device)

    masks, hr_y_map = {}, {}
    for key, hr_path, _ in pairs:
        hr = load_rgb(hr_path).to(device)
        m_hr, _, _ = ms_geo.extract_hr_geometry_field(hr)
        geo25 = m_hr >= torch.quantile(m_hr, 0.75)
        tex50 = m_hr <= torch.quantile(m_hr, 0.50)
        masks[key] = (geo25.cpu(), tex50.cpu())
        hr_y_map[key] = rgb_to_y(hr).cpu()

    global_arms = [
        ("pisa_pix", "0.00"),
        ("pisa_global_0.5", "0.50"),
        ("pisa_global_0.70", "0.70"),
        ("pisa_global_0.76", "0.76"),
        ("pisa_global_0.84", "0.84"),
        ("pisa_global_1.0", "1.00"),
        ("pisa_global_1.15", "1.15"),
    ]
    spatial_arms = [
        "mode_b_spatial_b0.85",
        "dori_pure",
        "dori_plus_crack",
        "dori_crack_soft",
        "dori_boost_1.15",
        "dori_coh",
        "dori_coh_b110",
    ]
    all_arms = [a for a, _ in global_arms] + spatial_arms

    subsets = {
        "All-16": lambda k: True,
        "Urban8": lambda k: k.startswith("urban_"),
        "DRealSR8": lambda k: k.startswith("drealsr_"),
    }

    summary = {}
    for arm in all_arms:
        pi = load_pi(pk_root / "eval" / arm)
        if not pi:
            print(f"[WARN] Missing eval for {arm}")
            continue
        per_key = {}
        for key, _, _ in pairs:
            sr = load_rgb(pk_root / "outputs" / arm / f"{key}.png")
            y_sr = rgb_to_y(sr)
            y_hr = hr_y_map[key]
            geo25, tex50 = masks[key]
            row = dict(pi[key])
            row["geo25_psnr"] = masked_psnr(y_sr, y_hr, geo25)
            row["tex50_psnr"] = masked_psnr(y_sr, y_hr, tex50)
            row["ntire_p5"] = compute_ntire_p5(row)
            per_key[key] = row

        arm_res = {}
        metrics = [
            "y_psnr", "geo25_psnr", "tex50_psnr", "lpips", "dists",
            "musiq", "clipiqa", "niqe", "orientation_mae", "ntire_p5",
        ]
        for sname, pred in subsets.items():
            sub_rows = [v for k, v in per_key.items() if pred(k)]
            arm_res[sname] = {m: float(np.nanmean([r[m] for r in sub_rows])) for m in metrics}
        summary[arm] = arm_res

    (pk_root / "pk16_pareto_summary.json").write_text(json.dumps(summary, indent=2))

    for sname in ("All-16", "Urban8", "DRealSR8"):
        print(f"=== {sname} (Matched-Lambda Global vs Training-Free Spatial D_ori) ===")
        hdr = f"{'Arm':<22} | {'PSNR':>6} | {'Geo25':>6} | {'LPIPS':>6} | {'DISTS':>6} | {'MUSIQ':>5} | {'CLIP':>5} | {'NIQE':>5} | {'Ori°':>5} | {'P5':>5}"
        print(hdr)
        print("-" * len(hdr))
        for arm in all_arms:
            if arm not in summary:
                continue
            d = summary[arm][sname]
            print(
                f"{arm:<22} | {d['y_psnr']:6.3f} | {d['geo25_psnr']:6.3f} | {d['lpips']:6.4f} | "
                f"{d['dists']:6.4f} | {d['musiq']:5.2f} | {d['clipiqa']:5.3f} | {d['niqe']:5.3f} | "
                f"{d['orientation_mae']:5.2f} | {d['ntire_p5']:5.3f}"
            )
        print()

    # Exact matched-lambda delta printout
    matched_pairs = [
        ("dori_pure", "pisa_global_0.84"),
        ("dori_plus_crack", "pisa_global_0.76"),
        ("dori_boost_1.15", "pisa_global_0.84"),
        ("dori_coh", "pisa_global_0.84"),
    ]
    print("=== Direct Matched-Lambda Deltas (Spatial - Global) ===")
    for sp, gl in matched_pairs:
        if sp in summary and gl in summary:
            for sname in ("All-16", "Urban8", "DRealSR8"):
                ds, dg = summary[sp][sname], summary[gl][sname]
                print(
                    f"[{sname:<8}] {sp} vs {gl}: "
                    f"dPSNR={ds['y_psnr']-dg['y_psnr']:+.3f} | dGeo25={ds['geo25_psnr']-dg['geo25_psnr']:+.3f} | "
                    f"dLPIPS={ds['lpips']-dg['lpips']:+.4f} | dMUSIQ={ds['musiq']-dg['musiq']:+.2f} | "
                    f"dOri={ds['orientation_mae']-dg['orientation_mae']:+.2f}° | dP5={ds['ntire_p5']-dg['ntire_p5']:+.3f}"
                )

    # Plot 2x3 Pareto curves: Top = All-16, Bottom = DRealSR8
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.5), dpi=200)
    row_cfgs = [("All-16 (Urban8 + DRealSR8)", "All-16"), ("DRealSR8 (Real DSLR Photos)", "DRealSR8")]
    col_cfgs = [
        ("y_psnr", "musiq", "Y-PSNR (dB) ↑", "MUSIQ ↑", False, "MUSIQ vs. Y-PSNR (Top-Right Better)"),
        ("geo25_psnr", "musiq", "Geo25-PSNR (dB) ↑", "MUSIQ ↑", False, "MUSIQ vs. High-Geo PSNR (Top-Right Better)"),
        ("y_psnr", "lpips", "Y-PSNR (dB) ↑", "LPIPS ↓ (Higher = Better)", True, "LPIPS (Inverted) vs. Y-PSNR (Top-Right Better)"),
    ]

    spatial_styles = {
        "mode_b_spatial_b0.85": ("s", "#7f8c8d", "Old M_geo (b0.85)"),
        "dori_pure": ("*", "#d62728", "D_ori pure (lam~0.84)"),
        "dori_plus_crack": ("D", "#ff7f0e", "D_ori + Crack (lam~0.76)"),
        "dori_boost_1.15": ("^", "#9467bd", "D_ori Boost 1.15 (lam~0.87)"),
        "dori_coh": ("P", "#2ca02c", "D_ori Coh-Gated"),
        "dori_coh_b110": ("X", "#17becf", "D_ori Coh Boost 1.10"),
    }

    for r_idx, (r_title, sname) in enumerate(row_cfgs):
        for c_idx, (xk, yk, xl, yl, invert_y, c_title) in enumerate(col_cfgs):
            ax = axes[r_idx, c_idx]
            gx = [summary[a][sname][xk] for a, _ in global_arms if a in summary]
            gy = [summary[a][sname][yk] for a, _ in global_arms if a in summary]
            glabs = [lbl for a, lbl in global_arms if a in summary]
            ax.plot(gx, gy, "-o", color="#1f77b4", lw=2.2, ms=6, label="PiSA-SR Global Curve", zorder=3)
            for x0, y0, lb in zip(gx, gy, glabs):
                ax.annotate(lb, (x0, y0), textcoords="offset points", xytext=(4, 4), fontsize=7.5, color="#1f77b4")

            for sp, (mk, col, lbl) in spatial_styles.items():
                if sp not in summary:
                    continue
                sx, sy = summary[sp][sname][xk], summary[sp][sname][yk]
                ms_sz = 12 if mk == "*" else 8
                ax.scatter([sx], [sy], marker=mk, s=ms_sz ** 2, color=col, edgecolors="black", linewidths=0.7, label=lbl, zorder=5)

            if invert_y:
                ax.invert_yaxis()
            ax.grid(True, linestyle="--", alpha=0.35)
            ax.set_xlabel(xl, fontsize=9.5, fontweight="bold")
            ax.set_ylabel(yl, fontsize=9.5, fontweight="bold")
            if r_idx == 0:
                ax.set_title(c_title, fontsize=10, fontweight="bold")
            if c_idx == 0:
                ax.text(-0.18, 0.5, r_title, transform=ax.transAxes, rotation=90, va="center", ha="center", fontsize=10, fontweight="bold")
            if r_idx == 0 and c_idx == 2:
                ax.legend(fontsize=7.5, loc="best", framealpha=0.9)

    plt.tight_layout()
    out_p = Path("reports/phase_d_pk/pisa_pareto_dori_vs_global.png")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_p, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out_p)


if __name__ == "__main__":
    main()
