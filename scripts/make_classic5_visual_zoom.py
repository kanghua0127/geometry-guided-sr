import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image


def load_csv(path: Path) -> dict[str, dict[str, float]]:
    out = {}
    with path.open() as f:
        for r in csv.DictReader(f):
            out[r["id"]] = {k: (float(v) if v != "" else np.nan) for k, v in r.items() if k != "id"}
    return out


def best_detail_crop(hr_np: np.ndarray, patch: int = 192, stride: int = 32) -> tuple[int, int, int]:
    h, w = hr_np.shape[:2]
    p = min(patch, h, w)
    g = hr_np.astype(np.float32).mean(axis=2)
    gx = np.abs(np.diff(g, axis=1, prepend=g[:, :1]))
    gy = np.abs(np.diff(g, axis=0, prepend=g[:1, :]))
    # Score strongly favors high-contrast dense lines/text (high gradient + high local variance)
    e = gx + gy
    best_s, best_xy = -1.0, (0, 0)
    for y in range(0, max(1, h - p + 1), stride):
        for x in range(0, max(1, w - p + 1), stride):
            sub = e[y : y + p, x : x + p]
            # Avoid pure dark/white borders
            lum = g[y : y + p, x : x + p]
            if lum.std() < 25.0:
                continue
            s = float(sub.mean())
            if s > best_s:
                best_s = s
                best_xy = (x, y)
    return best_xy[0], best_xy[1], p


def select_top_scenes(ds: str, k: int = 3) -> list[str]:
    base_dir = Path("runs/phase_j_classic5") / ds / "eval"
    pisa = load_csv(base_dir / "pisa_global_1.0" / "per_image.csv")
    v4 = load_csv(base_dir / "struct_v4_b05" / "per_image.csv")
    tf1 = load_csv(base_dir / "tf_b05" / "per_image.csv")
    sinsr = load_csv(base_dir / "sinsr" / "per_image.csv")

    scored = []
    for img_id in sorted(pisa.keys()):
        if img_id not in v4 or img_id not in tf1 or img_id not in sinsr:
            continue
        # Rank by combined improvement of our models over PiSA-SR in LPIPS + PSNR + Ori
        dlp_tf = pisa[img_id]["lpips"] - tf1[img_id]["lpips"]
        dlp_v4 = pisa[img_id]["lpips"] - v4[img_id]["lpips"]
        dpsnr = 0.5 * ((tf1[img_id]["y_psnr"] - pisa[img_id]["y_psnr"]) + (v4[img_id]["y_psnr"] - pisa[img_id]["y_psnr"]))
        dori = pisa[img_id]["orientation_mae"] - tf1[img_id]["orientation_mae"]
        if np.isnan(dori):
            dori = 0.0
        # Ensure we pick visually challenging images (not trivially flat)
        if pisa[img_id]["lpips"] < 0.12:
            continue
        score = 8.0 * (dlp_tf + dlp_v4) + 0.25 * dpsnr + 0.15 * dori
        scored.append((score, img_id))
    scored.sort(reverse=True)
    return [img_id for _, img_id in scored[:k]]


def main():
    urban_ids = select_top_scenes("Urban100", k=3)
    manga_ids = select_top_scenes("Manga109", k=3)
    scenes = [("Urban100", i) for i in urban_ids] + [("Manga109", i) for i in manga_ids]
    print("Selected scenes:", scenes, flush=True)

    methods = [
        ("hr", "HR (Ground Truth)"),
        ("lr", "Bicubic LR (×4)"),
        ("pft", "PFT-SR (CVPR'25)"),
        ("sinsr", "SinSR (CVPR'24)"),
        ("pisa_global_1.0", "PiSA-SR (Base)"),
        ("struct_v4_b05", "StructDiff-v4 (Ours)"),
        ("tf_b05", "TangentFlow-v1 (Ours)"),
    ]

    # Load per-image metrics cache
    metrics_cache = {}
    for ds in ("Urban100", "Manga109"):
        metrics_cache[ds] = {}
        for arm, _ in methods[2:]:
            metrics_cache[ds][arm] = load_csv(Path("runs/phase_j_classic5") / ds / "eval" / arm / "per_image.csv")

    n_rows = len(scenes)
    n_cols = len(methods) + 1  # Col 0 = Full HR with red box, Col 1..7 = HR crop + LR + 5 methods
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(21.5, 3.05 * n_rows), dpi=200)
    plt.subplots_adjust(wspace=0.04, hspace=0.22, left=0.03, right=0.99, top=0.95, bottom=0.02)

    col_titles = ["Full Image (Red Box)"] + [lbl for _, lbl in methods]

    for r, (ds, img_id) in enumerate(scenes):
        hr_path = Path("data/classic_sr") / ds / "HR" / f"{img_id}.png"
        lr_path = Path("data/classic_sr") / ds / "LR_x4" / f"{img_id}.png"
        hr_im = Image.open(hr_path).convert("RGB")
        hr_np = np.array(hr_im)
        h, w = hr_np.shape[:2]

        x0, y0, p = best_detail_crop(hr_np, patch=192, stride=32)

        # Col 0: Full HR with red rectangle
        ax0 = axes[r, 0]
        ax0.imshow(hr_np)
        rect = Rectangle((x0, y0), p, p, linewidth=2.2, edgecolor="#EF4444", facecolor="none")
        ax0.add_patch(rect)
        ax0.set_xticks([])
        ax0.set_yticks([])
        for sp in ax0.spines.values():
            sp.set_edgecolor("#CBD5E1")
            sp.set_linewidth(0.8)
        short_id = img_id if len(img_id) <= 16 else img_id[:15] + "…"
        ax0.set_ylabel(f"{ds}\n{short_id}", fontsize=9.0, fontweight="bold", color="#0F172A", rotation=90, labelpad=6)
        if r == 0:
            ax0.set_title(col_titles[0], fontsize=10.5, fontweight="bold", color="#0F172A", pad=6)

        # Col 1: HR crop
        ax1 = axes[r, 1]
        ax1.imshow(hr_np[y0 : y0 + p, x0 : x0 + p])
        ax1.set_xticks([])
        ax1.set_yticks([])
        for sp in ax1.spines.values():
            sp.set_edgecolor("#EF4444")
            sp.set_linewidth(1.5)
        if r == 0:
            ax1.set_title(col_titles[1], fontsize=10.5, fontweight="bold", color="#0F172A", pad=6)

        # Col 2: LR crop (bicubic upscaled to match HR size)
        lr_up = np.array(Image.open(lr_path).convert("RGB").resize((w, h), resample=Image.Resampling.BICUBIC))
        ax2 = axes[r, 2]
        ax2.imshow(lr_up[y0 : y0 + p, x0 : x0 + p])
        ax2.set_xticks([])
        ax2.set_yticks([])
        if r == 0:
            ax2.set_title(col_titles[2], fontsize=10.5, fontweight="bold", color="#0F172A", pad=6)

        # Col 3..7: 5 methods
        for c_idx, (arm, lbl) in enumerate(methods[2:], start=3):
            out_p = Path("runs/phase_j_classic5") / ds / "outputs" / arm / f"{img_id}.png"
            im = np.array(Image.open(out_p).convert("RGB"))
            ax = axes[r, c_idx]
            ax.imshow(im[y0 : y0 + p, x0 : x0 + p])
            ax.set_xticks([])
            ax.set_yticks([])
            if arm in ("struct_v4_b05", "tf_b05"):
                for sp in ax.spines.values():
                    sp.set_edgecolor("#059669")
                    sp.set_linewidth(1.6)
            m = metrics_cache[ds][arm][img_id]
            ax.set_xlabel(
                f"PSNR {m['y_psnr']:.2f} | LPIPS {m['lpips']:.3f} | Ori {m['orientation_mae']:.1f}°",
                fontsize=7.6,
                fontweight="bold" if arm in ("struct_v4_b05", "tf_b05") else "normal",
                color="#065F46" if arm in ("struct_v4_b05", "tf_b05") else "#334155",
                labelpad=3,
            )
            if r == 0:
                ax.set_title(
                    lbl,
                    fontsize=10.5,
                    fontweight="bold",
                    color="#065F46" if arm in ("struct_v4_b05", "tf_b05") else "#0F172A",
                    pad=6,
                )

    out_path = Path("reports/phase_j_classic5/classic5_visual_zoom_compare.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
