import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def load_pi(root: Path, name: str):
    p = root / "eval" / name / "per_image.csv"
    if not p.exists():
        return {}
    with p.open() as f:
        return {
            r["id"]: {
                k: (v if k == "id" else (float(v) if v not in ("", "None", "nan") else 0.0))
                for k, v in r.items()
            }
            for r in csv.DictReader(f)
        }


def best_patch(hr_arr: np.ndarray, patch: int = 256):
    gray = hr_arr.mean(-1)
    gx = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
    gy = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))
    grad = gx + gy
    h, w = grad.shape
    best_sc, best_xy = -1.0, (0, 0)
    for y in range(0, max(1, h - patch + 1), 32):
        for x in range(0, max(1, w - patch + 1), 32):
            sc = float(grad[y : y + patch, x : x + patch].mean())
            if sc > best_sc:
                best_sc, best_xy = sc, (x, y)
    return best_xy


def fmt_sub(d: dict) -> str:
    if not d:
        return ""
    return (
        f"PSNR {d.get('y_psnr', 0):.2f} | MUSIQ {d.get('musiq', 0):.1f}\n"
        f"LPIPS {d.get('lpips', 0):.3f} | Ori {d.get('orientation_mae', 0):.1f}°"
    )


def plot_grid(chosen, col_specs, out_path: Path, figsize=(22.0, 11.4)):
    root = Path("runs/phase_d_pk")
    fig, axes = plt.subplots(len(chosen), len(col_specs), figsize=figsize, dpi=200)
    for r_idx, key in enumerate(chosen):
        hr = np.array(Image.open(Path("data/PK16/HR") / f"{key}.png").convert("RGB"))
        x0, y0 = best_patch(hr, patch=256)
        for c_idx, (title, kind, pi_dict) in enumerate(col_specs):
            ax = axes[r_idx, c_idx]
            if kind == "lr":
                arr = np.array(
                    Image.open(Path("data/PK16/LR_x4") / f"{key}x4.png")
                    .convert("RGB")
                    .resize((512, 512), resample=Image.Resampling.NEAREST)
                )
            elif kind == "hr":
                arr = hr
            elif kind == "mpix":
                arr = np.array(Image.open(root / "geo_maps" / f"{key}_mpix.png").convert("RGB"))
            elif kind == "manc":
                arr = np.array(Image.open(root / "geo_maps" / f"{key}_manc.png").convert("RGB"))
            else:
                arr = np.array(Image.open(root / "outputs" / kind / f"{key}.png").convert("RGB"))

            patch = arr[y0 : y0 + 256, x0 : x0 + 256]
            if kind in ("mpix", "manc"):
                ax.imshow(patch[:, :, 0], cmap="inferno", vmin=0, vmax=255)
            else:
                ax.imshow(patch)
            ax.set_xticks([])
            ax.set_yticks([])
            if r_idx == 0:
                ax.set_title(title, fontsize=9.0, fontweight="bold", pad=6)
            if c_idx == 0:
                ax.set_ylabel(key, fontsize=8.5, fontweight="bold")
            sub = fmt_sub(pi_dict.get(key, {})) if pi_dict is not None else ""
            if sub:
                ax.set_xlabel(sub, fontsize=7.0, labelpad=3)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out_path)


def main():
    root = Path("runs/phase_d_pk")
    pis = {
        k: load_pi(root, k)
        for k in (
            "diff_anchor",
            "t2i_lr_raw",
            "t2i_anc_raw",
            "mode_a_t2i_lat",
            "pisa_pix",
            "pisa_global_1.0",
            "mode_b_spatial_b0.85",
            "mode_b_boost_1.3",
        )
    }

    def pick(prefix: str, n: int):
        cand = []
        pi_mb = pis["mode_b_boost_1.3"]
        pi_glb = pis["pisa_global_1.0"]
        for k, m in pi_mb.items():
            if not k.startswith(prefix) or k not in pi_glb:
                continue
            g = pi_glb[k]
            sc = (g["orientation_mae"] - m["orientation_mae"]) + 1.2 * (m["y_psnr"] - g["y_psnr"])
            cand.append((sc, k))
        cand.sort(reverse=True)
        return [k for _, k in cand[:n]]

    chosen = pick("urban_", 2) + pick("drealsr_", 2)

    cols_main = [
        ("Degraded LR", "lr", None),
        ("M_geo (from PiSA-Pix)", "mpix", None),
        ("Pure T2I SD-Turbo\n(No Geo)", "t2i_anc_raw", pis["t2i_anc_raw"]),
        ("Mode A: Pure T2I + Geo\n(Latent Feedback)", "mode_a_t2i_lat", pis["mode_a_t2i_lat"]),
        ("PiSA-SR Pixel\n(Anchor)", "pisa_pix", pis["pisa_pix"]),
        ("PiSA-SR Global\n(CVPR'25)", "pisa_global_1.0", pis["pisa_global_1.0"]),
        ("Mode B: Spatial PiSA-SR\n(Boost 1.3)", "mode_b_boost_1.3", pis["mode_b_boost_1.3"]),
        ("Ground Truth\n(HR)", "hr", None),
    ]
    plot_grid(chosen, cols_main, Path("reports/phase_d_pk/pisa_mode_a_vs_b_pk.png"), figsize=(22.4, 11.4))

    cols_mode_a = [
        ("Degraded LR", "lr", None),
        ("Diff-Anchor\n(Stage 1)", "diff_anchor", pis["diff_anchor"]),
        ("Pure T2I on LR\n(SD-Turbo)", "t2i_lr_raw", pis["t2i_lr_raw"]),
        ("Pure T2I on Anchor\n(SD-Turbo)", "t2i_anc_raw", pis["t2i_anc_raw"]),
        ("Mode A Latent + Geo\n(Filtered)", "mode_a_t2i_lat", pis["mode_a_t2i_lat"]),
        ("Ground Truth\n(HR)", "hr", None),
    ]
    plot_grid(chosen, cols_mode_a, Path("reports/phase_d_pk/mode_a_t2i_check.png"), figsize=(17.2, 11.4))


if __name__ == "__main__":
    main()
