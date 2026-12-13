import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


FIG_DIR = Path("reports/phase_a_figures")


def load_summary(root: Path, name: str):
    p = root / "eval" / name / "summary.json"
    return json.loads(p.read_text()) if p.exists() else None


def load_per_image(root: Path, name: str):
    p = root / "eval" / name / "per_image.csv"
    if not p.exists():
        return {}
    with p.open() as f:
        return {r["id"]: {k: (float(v) if k != "id" and v != "" else v) for k, v in r.items()} for r in csv.DictReader(f)}


def plot_pareto():
    u_root = Path("runs/phase_a/urban100")
    d_phase = Path("runs/phase_a/div2k")
    d_base = Path("runs/ntire2026")

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=200)

    specs = [
        ("swinir_m", "SwinIR-M (Official L1)", "#1f77b4", "o", 90),
        ("dat", "DAT (Official L1)", "#000080", "P", 105),
        ("gan_uniform", "A: Uniform GAN (L1+LPIPS+GAN)", "#ff7f0e", "D", 95),
        ("gan_plain_grad", "B: +Plain Sobel Grad", "#2ca02c", "s", 90),
        ("gan_decoupled_msgeo", "C: Ours Decoupled MS-Geo", "#d62728", "*", 210),
    ]

    # Panel 1: Urban100 Y-PSNR vs LPIPS
    ax = axes[0]
    for k, lbl, col, mk, sz in specs:
        s = load_summary(u_root, k)
        if s is None:
            continue
        ax.scatter(s["lpips"], s["y_psnr"], c=col, marker=mk, s=sz, label=lbl, edgecolors="k", linewidths=0.6, zorder=4)
    ax.invert_xaxis()
    ax.set_xlabel("LPIPS ↓  (Right = Better Perceptual)", fontsize=10)
    ax.set_ylabel("Y-PSNR (dB) ↑  (Higher = Better Fidelity)", fontsize=10)
    ax.set_title("Urban100 (100): Fidelity vs. LPIPS", fontsize=11, fontweight="bold")
    ax.grid(True, linestyle=":", alpha=0.5)

    # Panel 2: Urban100 OriMAE vs LPIPS (Lower-left = straighter + better perceptual)
    ax2 = axes[1]
    for k, lbl, col, mk, sz in specs:
        s = load_summary(u_root, k)
        if s is None:
            continue
        ax2.scatter(s["lpips"], s["orientation_mae"], c=col, marker=mk, s=sz, label=lbl, edgecolors="k", linewidths=0.6, zorder=4)
    ax2.set_xlabel("LPIPS ↓  (Left = Better Perceptual)", fontsize=10)
    ax2.set_ylabel("Orientation MAE (°) ↓  (Lower = Straighter Edges)", fontsize=10)
    ax2.set_title("Urban100 (100): Geometry vs. LPIPS", fontsize=11, fontweight="bold")
    ax2.grid(True, linestyle=":", alpha=0.5)

    # Panel 3: DIV2K-100 Y-PSNR vs NTIRE-P5
    ax3 = axes[2]
    for k, lbl, col, mk, sz in specs:
        s = load_summary(d_phase, k) or load_summary(d_base, k)
        if s is None:
            continue
        ax3.scatter(s["ntire_perceptual_5"], s["y_psnr"], c=col, marker=mk, s=sz, label=lbl, edgecolors="k", linewidths=0.6, zorder=4)
    ax3.set_xlabel("NTIRE 5-Metric Perceptual Score ↑  (Right = Better)", fontsize=10)
    ax3.set_ylabel("Y-PSNR (dB) ↑", fontsize=10)
    ax3.set_title("DIV2K-Val (100): Fidelity vs. NTIRE-P5", fontsize=11, fontweight="bold")
    ax3.grid(True, linestyle=":", alpha=0.5)

    handles, labels = ax3.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, fontsize=8.8, frameon=True, bbox_to_anchor=(0.5, -0.02))
    plt.tight_layout(rect=[0, 0.08, 1, 1])
    out = FIG_DIR / "phase_a_pareto_urban100_div2k.png"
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
    u_root = Path("runs/phase_a/urban100")
    u_hr = Path("data/Urban100/HR")
    d_phase = Path("runs/phase_a/div2k")
    d_base = Path("runs/ntire2026")
    d_hr = Path("data/DIV2K_full/DIV2K_valid_HR")

    u_a = load_per_image(u_root, "gan_uniform")
    u_c = load_per_image(u_root, "gan_decoupled_msgeo")

    # Auto-pick top 3 Urban100 images where C beats A on (OriMAE improvement + PSNR improvement)
    cands = []
    for k in sorted(u_c):
        if k in u_a:
            d_ori = u_a[k]["orientation_mae"] - u_c[k]["orientation_mae"]
            d_psnr = u_c[k]["y_psnr"] - u_a[k]["y_psnr"]
            cands.append((d_ori + 1.5 * d_psnr, k, d_ori, d_psnr))
    cands.sort(reverse=True)
    urban_ids = [c[1] for c in cands[:3]]
    print("Auto-picked Urban100 teaser IDs:", cands[:5])

    rows_spec = []
    for uid in urban_ids:
        hr_arr = np.array(Image.open(u_hr / f"{uid}.png").convert("RGB"), dtype=np.float32) / 255.0
        rows_spec.append(("urban", uid, "Urban100", best_line_patch(hr_arr, 192), u_root, u_hr))

    # Add DIV2K 0893 (fabric weave) and 0812 (architectural columns)
    for did, tag, crop_box in [
        ("0893", "DIV2K Texture", best_line_patch(np.array(Image.open(d_hr / "0893.png").convert("RGB"), dtype=np.float32) / 255.0, 224)),
        ("0812", "DIV2K Columns", (110 * 4, 170 * 4, 64 * 4, 64 * 4)),
    ]:
        rows_spec.append(("div2k", did, tag, crop_box, d_phase, d_hr))

    cols = [
        ("bicubic", "Bicubic"),
        ("swinir_m", "SwinIR-M (L1)"),
        ("gan_uniform", "A: Uniform GAN"),
        ("gan_plain_grad", "B: +Plain Grad"),
        ("gan_decoupled_msgeo", "C: Ours Decoupled"),
        ("__HR__", "Ground Truth (HR)"),
    ]

    fig, axes = plt.subplots(len(rows_spec), len(cols), figsize=(3.0 * len(cols), 3.1 * len(rows_spec)), dpi=180)
    for r_idx, (kind, img_id, tag, (x, y, w, h), root, hr_dir) in enumerate(rows_spec):
        for c_idx, (mkey, mlabel) in enumerate(cols):
            ax = axes[r_idx, c_idx]
            if mkey == "__HR__":
                img_path = hr_dir / f"{img_id}.png"
            else:
                p1 = root / "outputs" / mkey / f"{img_id}.png"
                img_path = p1 if p1.exists() else (d_base / "outputs" / mkey / f"{img_id}.png")
            im = Image.open(img_path).convert("RGB").crop((x, y, x + w, y + h))
            ax.imshow(im)
            ax.set_xticks([])
            ax.set_yticks([])
            if r_idx == 0:
                ax.set_title(mlabel, fontsize=9.5, fontweight="bold")
            if c_idx == 0:
                ax.set_ylabel(f"{img_id}\n({tag})", fontsize=9.5, fontweight="bold")
            if mkey != "__HR__":
                pi = load_per_image(root, mkey)
                if not pi and kind == "div2k":
                    pi = load_per_image(d_base, mkey)
                if img_id in pi:
                    rm = pi[img_id]
                    ax.set_xlabel(
                        f"PSNR {rm['y_psnr']:.2f} | LPIPS {rm['lpips']:.3f}\nOriMAE {rm['orientation_mae']:.1f}°",
                        fontsize=7.8,
                    )
    plt.tight_layout()
    out = FIG_DIR / "phase_a_visual_teaser.png"
    plt.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out)


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plot_pareto()
    plot_teaser()


if __name__ == "__main__":
    main()
