import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


EVAL_ROOT = Path("runs/ntire2026/eval")
OUT_ROOT = Path("runs/ntire2026/outputs")
HR_DIR = Path("data/DIV2K_full/DIV2K_valid_HR")
ROI_JSON = Path("reports/architecture_selection.json")
FIG_DIR = Path("reports/ntire2026_figures")


def load_summaries():
    data = {}
    for p in sorted(EVAL_ROOT.glob("*/summary.json")):
        obj = json.loads(p.read_text())
        data[obj["name"]] = obj
    return data


def load_per_image(name: str):
    p = EVAL_ROOT / name / "per_image.csv"
    if not p.exists():
        return {}
    out = {}
    with p.open() as f:
        for row in csv.DictReader(f):
            out[row["id"]] = {k: (float(v) if k != "id" and v != "" else v) for k, v in row.items()}
    return out


def plot_pareto(summaries):
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.6), dpi=200)

    display = {
        "nearest": ("Nearest", "#7f7f7f", "s", 60),
        "bicubic": ("Bicubic", "#8c564b", "v", 70),
        "lanczos": ("Lanczos", "#bcbd22", "^", 70),
        "swinir_m": ("SwinIR-M (Official L1)", "#1f77b4", "o", 90),
        "swinir_ft_l1": ("SwinIR-M (FT L1)", "#17becf", "o", 75),
        "swinir_perc_mid": ("SwinIR (L1+0.05 LPIPS)", "#2ca02c", "D", 85),
        "swinir_perc_strong": ("SwinIR (L1+0.15 LPIPS)", "#ff7f0e", "D", 85),
        "swinir_perc_mid_geo": ("SwinIR (L1+0.05 LPIPS+Geo)", "#d62728", "*", 170),
        "swinir_perc_strong_geo": ("SwinIR (L1+0.15 LPIPS+Geo)", "#9400d3", "*", 170),
        "dat": ("DAT (Official L1)", "#000080", "P", 110),
        "dat_perc": ("DAT (L1+0.15 LPIPS)", "#e377c2", "X", 110),
        "dat_perc_geo": ("DAT (L1+0.15 LPIPS+Geo)", "#b22222", "*", 200),
    }

    # Panel 1: Y-PSNR vs LPIPS (skip nearest so scale focuses on SR trade-off, or include all except nearest if far)
    ax = axes[0]
    for key, (label, color, marker, size) in display.items():
        if key not in summaries or key == "nearest":
            continue
        s = summaries[key]
        ax.scatter(s["lpips"], s["y_psnr"], c=color, marker=marker, s=size, label=label, zorder=4, edgecolors="k", linewidths=0.5)

    # Connect SwinIR L1+LPIPS frontier
    swin_base = [k for k in ("swinir_ft_l1", "swinir_perc_mid", "swinir_perc_strong") if k in summaries]
    if len(swin_base) >= 2:
        ax.plot([summaries[k]["lpips"] for k in swin_base], [summaries[k]["y_psnr"] for k in swin_base],
                "--", color="#2ca02c", alpha=0.7, linewidth=1.6, zorder=2)

    swin_geo = [k for k in ("swinir_ft_l1", "swinir_perc_mid_geo", "swinir_perc_strong_geo") if k in summaries]
    if len(swin_geo) >= 2:
        ax.plot([summaries[k]["lpips"] for k in swin_geo], [summaries[k]["y_psnr"] for k in swin_geo],
                "-", color="#d62728", alpha=0.85, linewidth=2.0, zorder=3)

    if "dat_perc" in summaries and "dat_perc_geo" in summaries:
        ax.annotate(
            "",
            xy=(summaries["dat_perc_geo"]["lpips"], summaries["dat_perc_geo"]["y_psnr"]),
            xytext=(summaries["dat_perc"]["lpips"], summaries["dat_perc"]["y_psnr"]),
            arrowprops=dict(arrowstyle="->", color="#b22222", lw=1.8),
        )

    ax.invert_xaxis()
    ax.set_xlabel("LPIPS ↓  (Right = Better Perceptual Quality)", fontsize=10.5)
    ax.set_ylabel("Y-PSNR (dB) ↑  (Higher = Better Fidelity)", fontsize=10.5)
    ax.set_title("Fidelity vs. LPIPS Pareto Trade-off (DIV2K-Val 100)", fontsize=11.5, fontweight="bold")
    ax.grid(True, linestyle=":", alpha=0.5)

    # Panel 2: Y-PSNR vs NTIRE-P5 Score (Higher is better on both axes!)
    ax2 = axes[1]
    for key, (label, color, marker, size) in display.items():
        if key not in summaries or key == "nearest" or "ntire_perceptual_5" not in summaries[key]:
            continue
        s = summaries[key]
        ax2.scatter(s["ntire_perceptual_5"], s["y_psnr"], c=color, marker=marker, s=size, label=label, zorder=4, edgecolors="k", linewidths=0.5)

    if len(swin_base) >= 2:
        ax2.plot([summaries[k]["ntire_perceptual_5"] for k in swin_base], [summaries[k]["y_psnr"] for k in swin_base],
                 "--", color="#2ca02c", alpha=0.7, linewidth=1.6, zorder=2)
    if len(swin_geo) >= 2:
        ax2.plot([summaries[k]["ntire_perceptual_5"] for k in swin_geo], [summaries[k]["y_psnr"] for k in swin_geo],
                 "-", color="#d62728", alpha=0.85, linewidth=2.0, zorder=3)

    if "dat_perc" in summaries and "dat_perc_geo" in summaries:
        ax2.annotate(
            "",
            xy=(summaries["dat_perc_geo"]["ntire_perceptual_5"], summaries["dat_perc_geo"]["y_psnr"]),
            xytext=(summaries["dat_perc"]["ntire_perceptual_5"], summaries["dat_perc"]["y_psnr"]),
            arrowprops=dict(arrowstyle="->", color="#b22222", lw=1.8),
        )

    ax2.set_xlabel("NTIRE 5-Metric Perceptual Score ↑  (Right = Better)", fontsize=10.5)
    ax2.set_ylabel("Y-PSNR (dB) ↑", fontsize=10.5)
    ax2.set_title("Fidelity vs. NTIRE Perceptual Score (Top-Right = Ideal)", fontsize=11.5, fontweight="bold")
    ax2.grid(True, linestyle=":", alpha=0.5)

    handles, labels = ax2.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8.5, frameon=True, bbox_to_anchor=(0.5, -0.02))
    plt.tight_layout(rect=[0, 0.12, 1, 1])
    out = FIG_DIR / "pareto_fidelity_vs_perceptual.png"
    plt.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out)


def find_best_texture_patch(hr_arr: np.ndarray, patch: int = 192):
    gray = hr_arr.mean(-1)
    gx = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
    gy = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))
    grad = gx + gy
    h, w = grad.shape
    best_score, best_xy = -1.0, (0, 0)
    step = 64
    for y in range(0, max(1, h - patch), step):
        for x in range(0, max(1, w - patch), step):
            sc = float(grad[y : y + patch, x : x + patch].mean())
            if sc > best_score:
                best_score = sc
                best_xy = (x, y)
    return best_xy[0], best_xy[1], patch, patch


def plot_qualitative(summaries):
    dat_pi = load_per_image("dat")
    perc_key = "dat_perc" if "dat_perc" in summaries else "swinir_perc_strong"
    geo_key = "dat_perc_geo" if "dat_perc_geo" in summaries else "swinir_perc_strong_geo"
    perc_pi = load_per_image(perc_key)

    # Auto-pick 2 DIV2K-val images where DAT (L1) beats perc on PSNR strongly, while perc has huge LPIPS gain
    candidates = []
    for k in sorted(dat_pi):
        if k in perc_pi and k not in ("0808", "0812", "0814", "0820"):
            dpsnr = dat_pi[k]["y_psnr"] - perc_pi[k]["y_psnr"]
            dlpips = dat_pi[k]["lpips"] - perc_pi[k]["lpips"]
            if dlpips > 0.12:
                candidates.append((dpsnr + 5.0 * dlpips, k, dpsnr, dlpips))
    candidates.sort(reverse=True)
    nat_ids = [c[1] for c in candidates[:2]]

    roi_cfg = json.loads(ROI_JSON.read_text())["images"]
    arch_rois = {item["id"]: [v * 4 for v in item["roi_lr_xywh"]] for item in roi_cfg}

    rows_spec = []
    for nid in nat_ids:
        hr_arr = np.array(Image.open(HR_DIR / f"{nid}.png").convert("RGB"), dtype=np.float32) / 255.0
        rows_spec.append((nid, "Natural Texture", find_best_texture_patch(hr_arr, 224)))
    for aid in ("0812", "0820"):
        if aid in arch_rois:
            rows_spec.append((aid, "Arch/Line ROI", arch_rois[aid]))

    cols = [
        ("bicubic", "Bicubic"),
        ("dat", "DAT (Official L1)"),
        ("swinir_perc_strong", "SwinIR (L1+0.15 LPIPS)"),
        ("swinir_perc_strong_geo", "SwinIR (+L_geo)"),
    ]
    if "dat_perc" in summaries and "dat_perc_geo" in summaries:
        cols.extend([("dat_perc", "DAT (L1+0.15 LPIPS)"), ("dat_perc_geo", "DAT (+L_geo)")])
    cols.append(("__HR__", "Ground Truth (HR)"))

    per_img_cache = {m: load_per_image(m) for m, _ in cols if m != "__HR__"}

    fig, axes = plt.subplots(len(rows_spec), len(cols), figsize=(3.0 * len(cols), 3.1 * len(rows_spec)), dpi=180)
    for r_idx, (img_id, tag, (x, y, w, h)) in enumerate(rows_spec):
        for c_idx, (mkey, mlabel) in enumerate(cols):
            ax = axes[r_idx, c_idx]
            img_path = (HR_DIR / f"{img_id}.png") if mkey == "__HR__" else (OUT_ROOT / mkey / f"{img_id}.png")
            im = Image.open(img_path).convert("RGB").crop((x, y, x + w, y + h))
            ax.imshow(im)
            ax.set_xticks([])
            ax.set_yticks([])
            if r_idx == 0:
                ax.set_title(mlabel, fontsize=9.5, fontweight="bold")
            if c_idx == 0:
                ax.set_ylabel(f"{img_id}\n({tag})", fontsize=9.5, fontweight="bold")
            if mkey != "__HR__" and img_id in per_img_cache.get(mkey, {}):
                row_m = per_img_cache[mkey][img_id]
                ax.set_xlabel(
                    f"PSNR {row_m['y_psnr']:.2f} | LPIPS {row_m['lpips']:.3f}\nOriMAE {row_m['orientation_mae']:.1f}°",
                    fontsize=7.8,
                )
    plt.tight_layout()
    out = FIG_DIR / "qualitative_psnr_vs_natural.png"
    plt.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out)


def plot_metric_limitations(summaries):
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.2), dpi=200)

    # Left: Per-image Delta Y-PSNR vs Delta LPIPS (SwinIR perc_strong vs Official SwinIR-M)
    base_pi = load_per_image("swinir_m")
    perc_pi = load_per_image("swinir_perc_strong")
    geo_pi = load_per_image("swinir_perc_strong_geo")

    ids = sorted(set(base_pi) & set(perc_pi) & set(geo_pi))
    dpsnr_p = [perc_pi[i]["y_psnr"] - base_pi[i]["y_psnr"] for i in ids]
    dlpips_p = [perc_pi[i]["lpips"] - base_pi[i]["lpips"] for i in ids]
    dpsnr_g = [geo_pi[i]["y_psnr"] - base_pi[i]["y_psnr"] for i in ids]
    dlpips_g = [geo_pi[i]["lpips"] - base_pi[i]["lpips"] for i in ids]

    ax = axes[0]
    ax.scatter(dlpips_p, dpsnr_p, s=22, alpha=0.65, c="#ff7f0e", label="L1+0.15 LPIPS vs SwinIR-M")
    ax.scatter(dlpips_g, dpsnr_g, s=22, alpha=0.65, c="#9400d3", marker="^", label="L1+0.15 LPIPS+Geo vs SwinIR-M")
    ax.axhline(0.0, color="gray", linestyle="--", lw=1.0)
    ax.axvline(0.0, color="gray", linestyle="--", lw=1.0)
    ax.set_xlabel("ΔLPIPS (Negative = Perceptual Gain) ↓", fontsize=10)
    ax.set_ylabel("ΔY-PSNR (dB, Positive = Fidelity Gain) ↑", fontsize=10)
    ax.set_title("Per-Image Fidelity–Perception Divergence (100 Images)", fontsize=11, fontweight="bold")
    ax.legend(fontsize=8.5)
    ax.grid(True, linestyle=":", alpha=0.5)

    # Right: Orientation MAE vs LPIPS across methods (exposing nearest & LPIPS distortion)
    ax2 = axes[1]
    order = [
        ("nearest", "Nearest", "#7f7f7f", (-48, -14)),
        ("bicubic", "Bicubic", "#8c564b", (-46, 6)),
        ("lanczos", "Lanczos", "#bcbd22", (-48, -14)),
        ("swinir_m", "SwinIR-M (L1)", "#1f77b4", (8, 5)),
        ("dat", "DAT (L1)", "#000080", (8, -6)),
        ("swinir_perc_mid", "SwinIR (0.05 LPIPS)", "#2ca02c", (10, 5)),
        ("swinir_perc_mid_geo", "SwinIR (0.05+Geo)", "#d62728", (10, -4)),
        ("swinir_perc_strong", "SwinIR (0.15 LPIPS)", "#ff7f0e", (10, 8)),
        ("swinir_perc_strong_geo", "SwinIR (0.15+Geo)", "#9400d3", (10, 4)),
        ("dat_perc", "DAT (0.15 LPIPS)", "#e377c2", (10, -6)),
        ("dat_perc_geo", "DAT (0.15+Geo)", "#b22222", (10, -14)),
    ]
    for k, lbl, col, (dx, dy) in order:
        if k not in summaries:
            continue
        s = summaries[k]
        ax2.scatter(s["lpips"], s["orientation_mae"], s=95, c=col, edgecolors="k", linewidths=0.6, zorder=4)
        ax2.annotate(
            lbl,
            (s["lpips"], s["orientation_mae"]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.8,
            arrowprops=dict(arrowstyle="-", color="gray", lw=0.6, alpha=0.7) if abs(dx) > 9 or abs(dy) > 9 else None,
        )
    ax2.set_xlim(0.075, 0.445)
    ax2.set_ylim(11.3, 22.4)

    ax2.set_xlabel("LPIPS ↓  (Left = Better)", fontsize=10)
    ax2.set_ylabel("Orientation MAE (°) ↓  (Lower = Straighter Edges)", fontsize=10)
    ax2.set_title("Metric Limitations: LPIPS vs. Edge Orientation Error", fontsize=11, fontweight="bold")
    ax2.grid(True, linestyle=":", alpha=0.5)

    plt.tight_layout()
    out = FIG_DIR / "metric_limitations_scatter.png"
    plt.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out)


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    summaries = load_summaries()
    plot_pareto(summaries)
    plot_qualitative(summaries)
    plot_metric_limitations(summaries)


if __name__ == "__main__":
    main()
