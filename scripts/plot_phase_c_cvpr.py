import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

FIG_DIR = Path("reports/phase_c_figures")


def load_sum(root: Path, name: str):
    p = root / "eval" / name / "summary.json"
    return json.loads(p.read_text()) if p.exists() else None


def load_pi(root: Path, name: str):
    p = root / "eval" / name / "per_image.csv"
    if not p.exists():
        return {}
    with p.open() as f:
        return {
            r["id"]: {
                k: (v if k == "id" else (float(v) if v not in ("", "None", "nan") else None))
                for k, v in r.items()
            }
            for r in csv.DictReader(f)
        }


def _annot(ax, x, y, text, dx, dy, color="#222222", fontsize=8.0, fontweight="normal"):
    ha = "left" if dx >= 0 else "right"
    va = "bottom" if dy >= 0 else "top"
    ax.annotate(
        text,
        (x, y),
        xytext=(dx, dy),
        textcoords="offset points",
        fontsize=fontsize,
        fontweight=fontweight,
        color=color,
        ha=ha,
        va=va,
        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.75),
        zorder=6,
    )


def plot_pareto():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    u_root = Path("runs/phase_c/urban100_real")
    r_root = Path("runs/phase_c/drealsr")

    u_anchor = load_sum(u_root, "diff_anchor")
    u_swinir = load_sum(u_root, "swinir_m")
    u_glob = [(0.0, u_anchor)] + [(g, load_sum(u_root, f"diff_glob_g{g:.2f}")) for g in (0.25, 0.50, 0.75, 1.0)]
    u_spat = [(0.0, u_anchor)] + [(g, load_sum(u_root, f"geo_ctrl_g{g:.2f}")) for g in (0.25, 0.50, 0.75, 1.0)]
    u_glob = [(g, s) for g, s in u_glob if s is not None]
    u_spat = [(g, s) for g, s in u_spat if s is not None]

    r_anchor = load_sum(r_root, "diff_anchor")
    r_swinir = load_sum(r_root, "swinir_m")
    r_glob = [(0.0, r_anchor)] + [(g, load_sum(r_root, f"diff_glob_g{g:.2f}")) for g in (0.50, 1.0)]
    r_spat = [(0.0, r_anchor)] + [(g, load_sum(r_root, f"geo_ctrl_g{g:.2f}")) for g in (0.50, 1.0)]
    r_glob = [(g, s) for g, s in r_glob if s is not None]
    r_spat = [(g, s) for g, s in r_spat if s is not None]

    beta_pts = [
        ("0.0", load_sum(u_root, "geo_ctrl_g1.00_b0.00")),
        ("0.75", load_sum(u_root, "geo_ctrl_g1.00")),
        ("1.0", load_sum(u_root, "geo_ctrl_g1.00_b1.00")),
    ]
    beta_pts = [(b, s) for b, s in beta_pts if s is not None]
    u_noattn = load_sum(u_root, "geo_noattn_g1.00")

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.6), dpi=200)
    styles = [
        ("Diff-Global (PiSA-SR style Dual-LoRA)", "#ff7f0e", "-.", "D", 70),
        ("Ours: GeoCtrlDiff (GeoMLP + GeoAttnBias)", "#d62728", "-", "*", 165),
    ]

    # (a) Urban100-RealDeg: Y-PSNR vs LPIPS (zoomed to Pareto region so curves fill canvas)
    ax = axes[0, 0]
    for idx, ((lbl, col, ls, mk, sz), pts) in enumerate(zip(styles, (u_glob, u_spat))):
        xs = [s["lpips"] for _, s in pts]
        ys = [s["y_psnr"] for _, s in pts]
        ax.plot(xs, ys, linestyle=ls, color=col, lw=2.2, zorder=3)
        ax.scatter(xs, ys, c=col, marker=mk, s=sz, label=lbl, edgecolors="k", linewidths=0.55, zorder=4)
        for g, s in pts:
            if g == 0.0 and idx == 1:
                _annot(ax, s["lpips"], s["y_psnr"], "γ=0.0 (Anchor)", 6, 4, color="#222222")
            elif g == 0.50:
                _annot(ax, s["lpips"], s["y_psnr"], "γ=0.5", -6 if idx == 0 else 6, -10 if idx == 0 else 5, color=col)
            elif g == 1.0:
                _annot(ax, s["lpips"], s["y_psnr"], "γ=1.0", -6 if idx == 0 else 6, -10 if idx == 0 else 5, color=col, fontweight=("bold" if idx == 1 else "normal"))
    if u_swinir is not None:
        ax.text(
            0.97, 0.96,
            f"Off-chart Clean Bicubic Baselines:\nSwinIR-M: {u_swinir['y_psnr']:.2f} dB, LPIPS {u_swinir['lpips']:.3f}\nBicubic: 21.49 dB, LPIPS 0.723",
            transform=ax.transAxes, ha="right", va="top", fontsize=7.8, color="#444444",
            bbox=dict(boxstyle="round,pad=0.3", fc="#f7f7f7", ec="#cccccc", alpha=0.9),
        )
    ax.invert_xaxis()
    ax.set_xlim(0.288, 0.244)
    ax.set_ylim(22.63, 22.99)
    ax.set_xlabel("LPIPS ↓  (Right = Better Perceptual)", fontsize=10)
    ax.set_ylabel("Y-PSNR (dB) ↑", fontsize=10)
    ax.set_title("(a) Urban100-RealDeg (100): Y-PSNR vs. LPIPS ↓", fontsize=11, fontweight="bold")
    ax.grid(True, linestyle=":", alpha=0.55)
    ax.legend(loc="lower left", fontsize=8.3, frameon=True)

    # (b) Urban100-RealDeg: OriMAE vs LPIPS
    ax2 = axes[0, 1]
    for idx, ((lbl, col, ls, mk, sz), pts) in enumerate(zip(styles, (u_glob, u_spat))):
        xs = [s["lpips"] for _, s in pts]
        ys = [s["orientation_mae"] for _, s in pts]
        ax2.plot(xs, ys, linestyle=ls, color=col, lw=2.2, zorder=3)
        ax2.scatter(xs, ys, c=col, marker=mk, s=sz, label=lbl, edgecolors="k", linewidths=0.55, zorder=4)
        for g, s in pts:
            if g == 0.0 and idx == 1:
                _annot(ax2, s["lpips"], s["orientation_mae"], "γ=0.0", -6, 4, color="#222222")
            elif g == 0.50:
                _annot(ax2, s["lpips"], s["orientation_mae"], "γ=0.5", 5, 5 if idx == 0 else -10, color=col)
            elif g == 1.0:
                _annot(ax2, s["lpips"], s["orientation_mae"], "γ=1.0", 6, 4 if idx == 0 else -10, color=col, fontweight=("bold" if idx == 1 else "normal"))
    ax2.set_xlim(0.244, 0.288)
    ax2.set_ylim(14.66, 15.42)
    ax2.set_xlabel("LPIPS ↓  (Left = Better Perceptual)", fontsize=10)
    ax2.set_ylabel("Orientation MAE (°) ↓  (Lower = Straighter)", fontsize=10)
    ax2.set_title("(b) Urban100-RealDeg (100): Line Distortion (OriMAE ↓ vs. LPIPS ↓)", fontsize=11, fontweight="bold")
    ax2.grid(True, linestyle=":", alpha=0.55)
    ax2.legend(loc="upper right", fontsize=8.3, frameon=True)

    # (c) DRealSR-Crop512 (93 Real DSLR): Y-PSNR vs MUSIQ
    ax3 = axes[1, 0]
    for idx, ((lbl, col, ls, mk, sz), pts) in enumerate(zip(styles, (r_glob, r_spat))):
        xs = [s["musiq"] for _, s in pts]
        ys = [s["y_psnr"] for _, s in pts]
        ax3.plot(xs, ys, linestyle=ls, color=col, lw=2.2, zorder=3)
        ax3.scatter(xs, ys, c=col, marker=mk, s=sz, label=lbl, edgecolors="k", linewidths=0.55, zorder=4)
        for g, s in pts:
            if g == 0.0 and idx == 1:
                _annot(ax3, s["musiq"], s["y_psnr"], "γ=0.0 (Anchor)", 6, 4, color="#222222")
            elif g in (0.50, 1.0):
                dx = -7 if idx == 0 else 6
                dy = -9 if (idx == 0 and g == 0.50) else (4 if idx == 0 else 5)
                _annot(ax3, s["musiq"], s["y_psnr"], f"γ={g:.1f}", dx, dy, color=col, fontweight=("bold" if idx == 1 else "normal"))
    ax3.set_xlim(51.1, 56.6)
    ax3.set_ylim(28.89, 29.245)
    ax3.set_xlabel("MUSIQ ↑  (Right = Higher Perceptual Quality)", fontsize=10)
    ax3.set_ylabel("Y-PSNR (dB) ↑", fontsize=10)
    ax3.set_title("(c) DRealSR-Crop512 (93 Real DSLR): Y-PSNR vs. MUSIQ ↑", fontsize=11, fontweight="bold")
    ax3.grid(True, linestyle=":", alpha=0.55)
    ax3.legend(loc="lower left", fontsize=8.3, frameon=True)

    # (d) Urban100-RealDeg: 2-Knob beta Steering & Attn Ablation
    ax4 = axes[1, 1]
    if u_anchor is not None:
        ax4.scatter([u_anchor["lpips"]], [u_anchor["y_psnr"]], c="#f1c40f", marker="*", s=210, edgecolors="k", linewidths=0.7, label="Diff-Anchor (γ=0.0)", zorder=5)
        _annot(ax4, u_anchor["lpips"], u_anchor["y_psnr"], f"Exact Anchor\n{u_anchor['y_psnr']:.2f} dB", 7, -4, color="#222222", fontweight="bold")
    if beta_pts:
        bxs = [s["lpips"] for _, s in beta_pts]
        bys = [s["y_psnr"] for _, s in beta_pts]
        ax4.plot(bxs, bys, linestyle="-", color="#8e24aa", lw=2.3, zorder=3)
        ax4.scatter(bxs, bys, c="#8e24aa", marker="P", s=95, edgecolors="k", linewidths=0.6, label="Ours (γ=1.0, β-sweep)", zorder=4)
        for b, s in beta_pts:
            if b == "0.0":
                _annot(ax4, s["lpips"], s["y_psnr"], f"β=0.0 ({s['orientation_mae']:.2f}°)", -7, -2, color="#6a1b9a", fontweight="bold")
            elif b == "0.75":
                _annot(ax4, s["lpips"], s["y_psnr"], f"β=0.75 ({s['orientation_mae']:.2f}°)", 6, -11, color="#6a1b9a", fontweight="bold")
            else:
                _annot(ax4, s["lpips"], s["y_psnr"], f"β=1.0 ({s['orientation_mae']:.2f}°)", 6, 5, color="#6a1b9a", fontweight="bold")
    if u_noattn is not None:
        ax4.scatter([u_noattn["lpips"]], [u_noattn["y_psnr"]], c="#1f77b4", marker="^", s=95, edgecolors="k", linewidths=0.6, label="GeoMLP Only (No GeoAttnBias)", zorder=4)
        _annot(ax4, u_noattn["lpips"], u_noattn["y_psnr"], f"No-Attn ({u_noattn['orientation_mae']:.2f}°)", -6, 5, color="#1f77b4")
    if u_glob:
        ug1 = u_glob[-1][1]
        ax4.scatter([ug1["lpips"]], [ug1["y_psnr"]], c="#ff7f0e", marker="D", s=85, edgecolors="k", linewidths=0.6, label="Diff-Global (γ=1.0)", zorder=4)
        _annot(ax4, ug1["lpips"], ug1["y_psnr"], f"Global ({ug1['orientation_mae']:.2f}°)", -6, -11, color="#cc5500")
    ax4.invert_xaxis()
    ax4.set_xlim(0.287, 0.242)
    ax4.set_ylim(22.59, 22.98)
    ax4.set_xlabel("LPIPS ↓  (Right = Better Perceptual)", fontsize=10)
    ax4.set_ylabel("Y-PSNR (dB) ↑", fontsize=10)
    ax4.set_title("(d) Urban100-RealDeg: 2-Knob β Steering & GeoAttnBias Ablation", fontsize=11, fontweight="bold")
    ax4.grid(True, linestyle=":", alpha=0.55)
    ax4.legend(loc="lower left", fontsize=8.1, frameon=True)

    plt.tight_layout()
    out = FIG_DIR / "phase_c_diffusion_pareto.png"
    plt.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out)


def best_line_patch(hr_arr: np.ndarray, patch: int = 192):
    gray = hr_arr.mean(-1)
    gx = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
    gy = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))
    grad = gx + gy
    h, w = grad.shape
    best_sc, best_xy = -1.0, (0, 0)
    for y in range(0, max(1, h - patch), 48):
        for x in range(0, max(1, w - patch), 48):
            sc = float(grad[y : y + patch, x : x + patch].mean())
            if sc > best_sc:
                best_sc, best_xy = sc, (x, y)
    return best_xy


def _pick_top_ids(root: Path, n: int = 2, exclude=()):
    pi_glob = load_pi(root, "diff_glob_g1.00")
    pi_spat = load_pi(root, "geo_ctrl_g1.00")
    scored = []
    for k, s in pi_spat.items():
        if k in exclude or k not in pi_glob:
            continue
        g = pi_glob[k]
        if not isinstance(s.get("orientation_mae"), float) or not isinstance(g.get("orientation_mae"), float):
            continue
        # Score positive gain on straightness + PSNR
        sc = (g["orientation_mae"] - s["orientation_mae"]) + 1.5 * (s["y_psnr"] - g["y_psnr"])
        scored.append((sc, k))
    scored.sort(reverse=True)
    return [k for _, k in scored[:n]]


def plot_teaser():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    u_root = Path("runs/phase_c/urban100_real")
    r_root = Path("runs/phase_c/drealsr")
    d_root = Path("runs/phase_c/div2k_real")

    u_ids = _pick_top_ids(u_root, n=2)
    r_ids = _pick_top_ids(r_root, n=1)
    d_ids = _pick_top_ids(d_root, n=1)

    rows_cfg = []
    for k in u_ids:
        rows_cfg.append((f"{k}\n(Urban100 RealDeg)", Path("data/Urban100_RealDeg/HR") / f"{k}.png", Path("data/Urban100_RealDeg/LR_x4") / f"{k}x4.png", u_root, k, 224))
    for k in r_ids:
        rows_cfg.append((f"{k}\n(DRealSR Real DSLR)", Path("data/DRealSR_Crop512/HR") / f"{k}.png", Path("data/DRealSR_Crop512/LR_x4") / f"{k}x4.png", r_root, k, 256))
    for k in d_ids:
        rows_cfg.append((f"{k}\n(DIV2K RealDeg)", Path("data/DIV2K_RealDeg/HR") / f"{k}.png", Path("data/DIV2K_RealDeg/LR_x4") / f"{k}x4.png", d_root, k, 256))

    fig, axes = plt.subplots(4, 6, figsize=(16.5, 11.4), dpi=200)
    col_titles = [
        "Real-Degraded LR (Bicubic)",
        "Pred 3-ch Geo (M + θ wheel)",
        "Diff-Anchor (γ=0.0)",
        "Diff-Global (γ=1.0)",
        "Ours: GeoCtrlDiff (γ=1.0)",
        "Ground Truth (HR)",
    ]

    for r_idx, (row_lbl, hr_p, lr_p, root, key, crop_sz) in enumerate(rows_cfg):
        hr = np.array(Image.open(hr_p).convert("RGB"))
        lr_up = np.array(Image.open(lr_p).convert("RGB").resize((hr.shape[1], hr.shape[0]), resample=Image.Resampling.NEAREST))
        geo = np.array(Image.open(root / "geo_maps" / f"{key}_wheel.png").convert("RGB"))
        anc = np.array(Image.open(root / "outputs" / "diff_anchor" / f"{key}.png").convert("RGB"))
        glb = np.array(Image.open(root / "outputs" / "diff_glob_g1.00" / f"{key}.png").convert("RGB"))
        our = np.array(Image.open(root / "outputs" / "geo_ctrl_g1.00" / f"{key}.png").convert("RGB"))

        pi_anc = load_pi(root, "diff_anchor").get(key, {})
        pi_glb = load_pi(root, "diff_glob_g1.00").get(key, {})
        pi_our = load_pi(root, "geo_ctrl_g1.00").get(key, {})

        x0, y0 = best_line_patch(hr, patch=crop_sz)
        patches = [arr[y0 : y0 + crop_sz, x0 : x0 + crop_sz] for arr in (lr_up, geo, anc, glb, our, hr)]
        subs = [
            "",
            "",
            f"PSNR {pi_anc.get('y_psnr',0):.2f} | LPIPS {pi_anc.get('lpips',0):.3f}\nOriMAE {pi_anc.get('orientation_mae',0):.1f}°",
            f"PSNR {pi_glb.get('y_psnr',0):.2f} | LPIPS {pi_glb.get('lpips',0):.3f}\nOriMAE {pi_glb.get('orientation_mae',0):.1f}°",
            f"PSNR {pi_our.get('y_psnr',0):.2f} | LPIPS {pi_our.get('lpips',0):.3f}\nOriMAE {pi_our.get('orientation_mae',0):.1f}°",
            "",
        ]
        for c_idx, (patch, sub) in enumerate(zip(patches, subs)):
            ax = axes[r_idx, c_idx]
            ax.imshow(patch)
            ax.set_xticks([])
            ax.set_yticks([])
            if r_idx == 0:
                ax.set_title(col_titles[c_idx], fontsize=10, fontweight="bold", pad=6)
            if c_idx == 0:
                ax.set_ylabel(row_lbl, fontsize=9, fontweight="bold")
            if sub:
                ax.set_xlabel(sub, fontsize=7.5, labelpad=3)

    plt.tight_layout()
    out = FIG_DIR / "phase_c_diffusion_teaser.png"
    plt.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out)


if __name__ == "__main__":
    plot_pareto()
    plot_teaser()
