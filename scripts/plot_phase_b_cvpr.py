import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


FIG_DIR = Path("reports/phase_b_figures")


def load_sum(root: Path, name: str):
    p = root / "eval" / name / "summary.json"
    return json.loads(p.read_text()) if p.exists() else None


def load_pi(root: Path, name: str):
    p = root / "eval" / name / "per_image.csv"
    if not p.exists():
        return {}
    with p.open() as f:
        return {r["id"]: {k: (float(v) if k != "id" and v != "" else v) for k, v in r.items()} for r in csv.DictReader(f)}


def get_urban_curves():
    u_phase_a = Path("runs/phase_a/urban100")
    u_phase_b = Path("runs/phase_b/urban100")
    dni = [
        (0.0, load_sum(u_phase_a, "swinir_m")),
        (0.25, load_sum(u_phase_b, "dni_g0.25")),
        (0.50, load_sum(u_phase_b, "dni_g0.50")),
        (0.75, load_sum(u_phase_b, "dni_g0.75")),
        (1.0, load_sum(u_phase_a, "gan_uniform")),
    ]
    gfilm = [(0.0, load_sum(u_phase_a, "swinir_m"))] + [
        (g, load_sum(u_phase_b, f"res_glob_g{g:.2f}")) for g in (0.25, 0.50, 0.75, 1.0)
    ]
    spatial = [(0.0, load_sum(u_phase_a, "swinir_m"))] + [
        (g, load_sum(u_phase_b, f"res_spat_g{g:.2f}")) for g in (0.25, 0.50, 0.75, 1.0)
    ]
    return (
        [(g, s) for g, s in dni if s is not None],
        [(g, s) for g, s in gfilm if s is not None],
        [(g, s) for g, s in spatial if s is not None],
    )


def get_div2k_curves():
    d_ntire = Path("runs/ntire2026")
    d_phase_a = Path("runs/phase_a/div2k")
    d_phase_b = Path("runs/phase_b/div2k")
    dni = [
        (0.0, load_sum(d_ntire, "swinir_m")),
        (0.50, load_sum(d_phase_b, "dni_g0.50")),
        (1.0, load_sum(d_phase_a, "gan_uniform")),
    ]
    gfilm = [(0.0, load_sum(d_ntire, "swinir_m"))] + [(g, load_sum(d_phase_b, f"res_glob_g{g:.2f}")) for g in (0.50, 1.0)]
    spatial = [(0.0, load_sum(d_ntire, "swinir_m"))] + [(g, load_sum(d_phase_b, f"res_spat_g{g:.2f}")) for g in (0.50, 1.0)]
    return (
        [(g, s) for g, s in dni if s is not None],
        [(g, s) for g, s in gfilm if s is not None],
        [(g, s) for g, s in spatial if s is not None],
    )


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
        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.72),
        zorder=6,
    )


def plot_curves():
    u_dni, u_glob, u_spat = get_urban_curves()
    d_dni, d_glob, d_spat = get_div2k_curves()

    u_phase_a = Path("runs/phase_a/urban100")
    u_phase_b = Path("runs/phase_b/urban100")
    anchor = load_sum(u_phase_a, "swinir_m")
    beta_pts = [
        ("0.0", load_sum(u_phase_b, "res_spat_g1.00_b0.00")),
        ("0.75", load_sum(u_phase_b, "res_spat_g1.00")),
        ("1.0", load_sum(u_phase_b, "res_spat_g1.00_b1.00")),
    ]
    beta_pts = [(b, s) for b, s in beta_pts if s is not None]
    film_glob = [(0.0, load_sum(u_phase_b, "film_glob_g0.00")), (1.0, load_sum(u_phase_b, "film_glob_g1.00"))]
    film_spat = [(0.0, load_sum(u_phase_b, "film_spat_g0.00")), (1.0, load_sum(u_phase_b, "film_spat_g1.00"))]
    film_glob = [(g, s) for g, s in film_glob if s is not None]
    film_spat = [(g, s) for g, s in film_spat if s is not None]

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.6), dpi=200)

    styles = [
        ("DNI (Weight Interp.)", "#6e6e6e", "--", "s", 62),
        ("Global Residual (Single Model)", "#ff7f0e", "-.", "D", 68),
        ("Ours: Spatial Decoupled CtrlSR", "#d62728", "-", "*", 160),
    ]

    # Panel (a) Top-Left: Urban100 Y-PSNR vs LPIPS
    ax = axes[0, 0]
    for idx, ((lbl, col, ls, mk, sz), pts) in enumerate(zip(styles, (u_dni, u_glob, u_spat))):
        xs = [s["lpips"] for _, s in pts]
        ys = [s["y_psnr"] for _, s in pts]
        ax.plot(xs, ys, linestyle=ls, color=col, lw=2.1, zorder=2)
        ax.scatter(xs, ys, c=col, marker=mk, s=sz, label=lbl, edgecolors="k", linewidths=0.55, zorder=4)
        for g, s in pts:
            if g == 0.0 and idx == 2:
                _annot(ax, s["lpips"], s["y_psnr"], "γ=0.0 (Anchor)", 6, 4, color="#222222")
            elif g == 0.50:
                if idx == 0:
                    _annot(ax, s["lpips"], s["y_psnr"], "γ=0.5", -6, -9, color=col)
                elif idx == 1:
                    _annot(ax, s["lpips"], s["y_psnr"], "γ=0.5", -7, -10, color=col)
                else:
                    _annot(ax, s["lpips"], s["y_psnr"], "γ=0.5", 5, 6, color=col, fontweight="bold")
            elif g == 1.0:
                if idx == 0:
                    _annot(ax, s["lpips"], s["y_psnr"], "γ=1.0", -5, 5, color=col)
                elif idx == 1:
                    _annot(ax, s["lpips"], s["y_psnr"], "γ=1.0", -5, 4, color=col)
                else:
                    _annot(ax, s["lpips"], s["y_psnr"], "γ=1.0", 5, 5, color=col, fontweight="bold")
    ax.invert_xaxis()
    ax.set_xlim(0.202, 0.095)
    ax.set_ylim(26.37, 27.14)
    ax.set_xlabel("LPIPS ↓  (Right = Better Perceptual)", fontsize=10)
    ax.set_ylabel("Y-PSNR (dB) ↑", fontsize=10)
    ax.set_title("(a) Urban100 (100): Y-PSNR vs. LPIPS ↓", fontsize=11, fontweight="bold")
    ax.grid(True, linestyle=":", alpha=0.55)
    ax.legend(loc="lower left", fontsize=8.5, frameon=True)

    # Panel (b) Top-Right: Urban100 OriMAE vs LPIPS
    ax2 = axes[0, 1]
    for idx, ((lbl, col, ls, mk, sz), pts) in enumerate(zip(styles, (u_dni, u_glob, u_spat))):
        xs = [s["lpips"] for _, s in pts]
        ys = [s["orientation_mae"] for _, s in pts]
        ax2.plot(xs, ys, linestyle=ls, color=col, lw=2.1, zorder=2)
        ax2.scatter(xs, ys, c=col, marker=mk, s=sz, label=lbl, edgecolors="k", linewidths=0.55, zorder=4)
        for g, s in pts:
            if g == 0.0 and idx == 2:
                _annot(ax2, s["lpips"], s["orientation_mae"], "γ=0.0", -5, -10, color="#222222")
            elif g == 0.50:
                if idx == 0:
                    _annot(ax2, s["lpips"], s["orientation_mae"], "γ=0.5", 4, -10, color=col)
                elif idx == 1:
                    _annot(ax2, s["lpips"], s["orientation_mae"], "γ=0.5", 5, 5, color=col)
                else:
                    _annot(ax2, s["lpips"], s["orientation_mae"], "γ=0.5", 4, 5, color=col, fontweight="bold")
            elif g == 1.0:
                if idx == 0:
                    _annot(ax2, s["lpips"], s["orientation_mae"], "γ=1.0", 5, 4, color=col)
                elif idx == 1:
                    _annot(ax2, s["lpips"], s["orientation_mae"], "γ=1.0", 6, -4, color=col)
                else:
                    _annot(ax2, s["lpips"], s["orientation_mae"], "γ=1.0", 5, 5, color=col, fontweight="bold")
    ax2.set_xlim(0.095, 0.203)
    ax2.set_ylim(8.95, 10.90)
    ax2.set_xlabel("LPIPS ↓  (Left = Better Perceptual)", fontsize=10)
    ax2.set_ylabel("Orientation MAE (°) ↓  (Lower = Straighter)", fontsize=10)
    ax2.set_title("(b) Urban100 (100): Line Distortion (OriMAE ↓ vs. LPIPS ↓)", fontsize=11, fontweight="bold")
    ax2.grid(True, linestyle=":", alpha=0.55)
    ax2.legend(loc="upper right", fontsize=8.5, frameon=True)

    # Panel (c) Bottom-Left: DIV2K-100 Y-PSNR vs LPIPS
    ax3 = axes[1, 0]
    for idx, ((lbl, col, ls, mk, sz), pts) in enumerate(zip(styles, (d_dni, d_glob, d_spat))):
        xs = [s["lpips"] for _, s in pts]
        ys = [s["y_psnr"] for _, s in pts]
        ax3.plot(xs, ys, linestyle=ls, color=col, lw=2.1, zorder=2)
        ax3.scatter(xs, ys, c=col, marker=mk, s=sz, label=lbl, edgecolors="k", linewidths=0.55, zorder=4)
        for g, s in pts:
            if g == 0.0 and idx == 2:
                _annot(ax3, s["lpips"], s["y_psnr"], "γ=0.0", 6, 4, color="#222222")
            elif g == 0.50:
                if idx == 0:
                    _annot(ax3, s["lpips"], s["y_psnr"], "γ=0.5", -6, 5, color=col)
                elif idx == 1:
                    _annot(ax3, s["lpips"], s["y_psnr"], "γ=0.5", -7, -10, color=col)
                else:
                    _annot(ax3, s["lpips"], s["y_psnr"], "γ=0.5", 5, 5, color=col, fontweight="bold")
            elif g == 1.0:
                if idx == 0:
                    _annot(ax3, s["lpips"], s["y_psnr"], "γ=1.0", -5, 5, color=col)
                elif idx == 1:
                    _annot(ax3, s["lpips"], s["y_psnr"], "γ=1.0", 6, 4, color=col)
                else:
                    _annot(ax3, s["lpips"], s["y_psnr"], "γ=1.0", -6, 6, color=col, fontweight="bold")
    ax3.invert_xaxis()
    ax3.set_xlim(0.268, 0.078)
    ax3.set_ylim(29.66, 31.05)
    ax3.set_xlabel("LPIPS ↓  (Right = Better Perceptual)", fontsize=10)
    ax3.set_ylabel("Y-PSNR (dB) ↑", fontsize=10)
    ax3.set_title("(c) DIV2K-Val (100): Y-PSNR vs. LPIPS ↓", fontsize=11, fontweight="bold")
    ax3.grid(True, linestyle=":", alpha=0.55)
    ax3.legend(loc="lower left", fontsize=8.5, frameon=True)

    # Panel (d) Bottom-Right: Urban100 2-Knob beta Control & Unfrozen-FiLM Drift
    ax4 = axes[1, 1]
    if anchor is not None:
        ax4.scatter(
            [anchor["lpips"]], [anchor["y_psnr"]],
            c="#f1c40f", marker="*", s=210, edgecolors="k", linewidths=0.7,
            label="SwinIR-M Anchor (γ=0.0)", zorder=5,
        )
        _annot(ax4, anchor["lpips"], anchor["y_psnr"], "Exact Anchor\n27.079 dB", 7, -4, color="#222222", fontweight="bold")

    if beta_pts:
        bxs = [s["lpips"] for _, s in beta_pts]
        bys = [s["y_psnr"] for _, s in beta_pts]
        ax4.plot(bxs, bys, linestyle="-", color="#8e24aa", lw=2.3, zorder=3)
        ax4.scatter(
            bxs, bys, c="#8e24aa", marker="P", s=95, edgecolors="k", linewidths=0.6,
            label="Ours (γ=1.0, β-sweep)", zorder=4,
        )
        offsets_b = {"0.0": (6, 4), "0.75": (-6, -11), "1.0": (6, 5)}
        for b, s in beta_pts:
            dx, dy = offsets_b.get(b, (5, 4))
            _annot(ax4, s["lpips"], s["y_psnr"], f"β={b}", dx, dy, color="#6a1b9a", fontweight="bold")

    if film_glob:
        fgx = [s["lpips"] for _, s in film_glob]
        fgy = [s["y_psnr"] for _, s in film_glob]
        ax4.plot(fgx, fgy, linestyle=":", color="#1f77b4", lw=2.0, zorder=2)
        ax4.scatter(
            fgx, fgy, c="#1f77b4", marker="^", s=75, edgecolors="k", linewidths=0.55,
            label="FiLM-Global (Unfrozen)", zorder=4,
        )
        _annot(ax4, film_glob[0][1]["lpips"], film_glob[0][1]["y_psnr"], "γ=0.0 (drift -0.50 dB)", -5, 5, color="#1f77b4")
        _annot(ax4, film_glob[1][1]["lpips"], film_glob[1][1]["y_psnr"], "γ=1.0", -5, -10, color="#1f77b4")

    if film_spat:
        fsx = [s["lpips"] for _, s in film_spat]
        fsy = [s["y_psnr"] for _, s in film_spat]
        ax4.plot(fsx, fsy, linestyle=":", color="#2ca02c", lw=2.0, zorder=2)
        ax4.scatter(
            fsx, fsy, c="#2ca02c", marker="v", s=75, edgecolors="k", linewidths=0.55,
            label="FiLM-Spatial (Unfrozen)", zorder=4,
        )
        _annot(ax4, film_spat[0][1]["lpips"], film_spat[0][1]["y_psnr"], "γ=0.0 (drift -0.53 dB)", -5, -13, color="#1e7e1e")
        _annot(ax4, film_spat[1][1]["lpips"], film_spat[1][1]["y_psnr"], "γ=1.0", -5, 5, color="#1e7e1e")

    ax4.invert_xaxis()
    ax4.set_xlim(0.204, 0.095)
    ax4.set_ylim(26.05, 27.16)
    ax4.set_xlabel("LPIPS ↓  (Right = Better Perceptual)", fontsize=10)
    ax4.set_ylabel("Y-PSNR (dB) ↑", fontsize=10)
    ax4.set_title("(d) Urban100 (100): 2-Knob β Control & Unfrozen-FiLM Drift", fontsize=11, fontweight="bold")
    ax4.grid(True, linestyle=":", alpha=0.55)
    ax4.legend(loc="lower left", fontsize=8.2, frameon=True)

    plt.tight_layout()
    out = FIG_DIR / "phase_b_controllable_curves.png"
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
                best_sc = sc
                best_xy = (x, y)
    return best_xy[0], best_xy[1], patch, patch


def plot_teaser():
    u_a = Path("runs/phase_a/urban100")
    u_b = Path("runs/phase_b/urban100")
    u_hr = Path("data/Urban100/HR")
    d_ntire = Path("runs/ntire2026")
    d_b = Path("runs/phase_b/div2k")
    d_hr = Path("data/DIV2K_full/DIV2K_valid_HR")

    g_pi = load_pi(u_b, "res_glob_g1.00")
    s_pi = load_pi(u_b, "res_spat_g1.00")
    cands = []
    for k in sorted(s_pi):
        if k in g_pi:
            d_ori = g_pi[k]["orientation_mae"] - s_pi[k]["orientation_mae"]
            d_psnr = s_pi[k]["y_psnr"] - g_pi[k]["y_psnr"]
            cands.append((d_ori + 1.5 * d_psnr, k, d_ori, d_psnr))
    cands.sort(reverse=True)
    urban_ids = [c[1] for c in cands[:3]]
    print("Auto-picked Urban100 Phase B teaser IDs:", cands[:5])

    rows_spec = []
    for uid in urban_ids:
        hr_arr = np.array(Image.open(u_hr / f"{uid}.png").convert("RGB"), dtype=np.float32) / 255.0
        rows_spec.append(("urban", uid, "Urban100", best_line_patch(hr_arr, 192), u_b, u_a, u_hr))
    # DIV2K 0893 texture
    hr_0893 = np.array(Image.open(d_hr / "0893.png").convert("RGB"), dtype=np.float32) / 255.0
    rows_spec.append(("div2k", "0893", "DIV2K Texture", best_line_patch(hr_0893, 224), d_b, d_ntire, d_hr))

    cols = [
        ("geo", "Pred M_hat (from LR)"),
        ("swinir_m", "SwinIR-M (L1, γ=0)"),
        ("res_glob_g1.00", "Global Res (γ=1.0)"),
        ("res_spat_g0.50", "Ours (γ=0.5)"),
        ("res_spat_g1.00", "Ours (γ=1.0)"),
        ("__HR__", "Ground Truth (HR)"),
    ]

    fig, axes = plt.subplots(len(rows_spec), len(cols), figsize=(3.0 * len(cols), 3.15 * len(rows_spec)), dpi=180)
    for r_idx, (kind, img_id, tag, (x, y, w, h), b_root, a_root, hr_dir) in enumerate(rows_spec):
        for c_idx, (mkey, mlabel) in enumerate(cols):
            ax = axes[r_idx, c_idx]
            if mkey == "__HR__":
                im = Image.open(hr_dir / f"{img_id}.png").convert("RGB").crop((x, y, x + w, y + h))
                ax.imshow(im)
            elif mkey == "geo":
                gpath = b_root / "geo_maps" / f"{img_id}.png"
                im = np.array(Image.open(gpath).convert("L").crop((x, y, x + w, y + h)))
                ax.imshow(im, cmap="inferno", vmin=0, vmax=255)
            else:
                p = (a_root / "outputs" / mkey / f"{img_id}.png") if mkey == "swinir_m" else (b_root / "outputs" / mkey / f"{img_id}.png")
                im = Image.open(p).convert("RGB").crop((x, y, x + w, y + h))
                ax.imshow(im)
            ax.set_xticks([])
            ax.set_yticks([])
            if r_idx == 0:
                ax.set_title(mlabel, fontsize=9.5, fontweight="bold")
            if c_idx == 0:
                ax.set_ylabel(f"{img_id}\n({tag})", fontsize=9.5, fontweight="bold")
            if mkey not in ("__HR__", "geo"):
                pi = load_pi(a_root if mkey == "swinir_m" else b_root, mkey)
                if img_id in pi:
                    rm = pi[img_id]
                    ax.set_xlabel(
                        f"PSNR {rm['y_psnr']:.2f} | LPIPS {rm['lpips']:.3f}\nOriMAE {rm['orientation_mae']:.1f}°",
                        fontsize=7.8,
                    )
    plt.tight_layout()
    out = FIG_DIR / "phase_b_spatial_teaser.png"
    plt.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out)


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plot_curves()
    plot_teaser()


if __name__ == "__main__":
    main()
