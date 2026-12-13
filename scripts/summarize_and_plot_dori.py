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


def hf_energy(y_01: torch.Tensor) -> torch.Tensor:
    gx = torch.abs(y_01[:, :, :, 1:] - y_01[:, :, :, :-1])
    gy = torch.abs(y_01[:, :, 1:, :] - y_01[:, :, :-1, :])
    return torch.nn.functional.pad(gx, (0, 1, 0, 0)) + torch.nn.functional.pad(gy, (0, 0, 0, 1))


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


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pk_root = Path("runs/phase_d_pk")
    pairs = pair_files("data/PK16/HR", "data/PK16/LR_x4")
    ms_geo = MultiScaleGeoLoss().to(device)

    masks, hr_y_map, hr_hf_map = {}, {}, {}
    for key, hr_path, _ in pairs:
        hr = load_rgb(hr_path).to(device)
        m_hr, _, _ = ms_geo.extract_hr_geometry_field(hr)
        geo25 = m_hr >= torch.quantile(m_hr, 0.75)
        tex50 = m_hr <= torch.quantile(m_hr, 0.50)
        y_hr = rgb_to_y(hr)
        masks[key] = (geo25.cpu(), tex50.cpu())
        hr_y_map[key] = y_hr.cpu()
        hr_hf_map[key] = hf_energy(y_hr / 255.0).cpu()

    arms = [
        "pisa_pix",
        "pisa_global_0.5",
        "pisa_global_1.0",
        "mode_b_spatial_b0.85",
        "mode_b_boost_1.3",
        "dori_pure",
        "dori_strong",
        "dori_plus_crack",
        "dori_crack_soft",
        "dori_boost_1.15",
    ]
    subsets = {
        "All-16": lambda k: True,
        "Urban8": lambda k: k.startswith("urban_"),
        "DRealSR8": lambda k: k.startswith("drealsr_"),
    }

    pi_cache = {}
    all_summary = {}
    for arm in arms:
        pi = load_pi(pk_root / "eval" / arm)
        if not pi:
            print(f"[WARN] Missing eval for {arm}")
            continue
        pi_cache[arm] = pi
        per_key = {}
        for key, _, _ in pairs:
            sr = load_rgb(pk_root / "outputs" / arm / f"{key}.png")
            y_sr = rgb_to_y(sr)
            y_hr = hr_y_map[key]
            geo25, tex50 = masks[key]
            hf_sr = hf_energy(y_sr / 255.0)
            hf_hr = hr_hf_map[key]
            row = dict(pi[key])
            row["geo25_psnr"] = masked_psnr(y_sr, y_hr, geo25)
            row["tex50_psnr"] = masked_psnr(y_sr, y_hr, tex50)
            row["tex50_hf_ratio"] = float(hf_sr[tex50].mean().item() / (hf_hr[tex50].mean().item() + 1e-8))
            row["ntire_p5"] = compute_ntire_p5(row)
            per_key[key] = row

        arm_res = {}
        metrics = [
            "y_psnr", "y_ssim", "lpips", "dists", "musiq", "clipiqa", "niqe",
            "orientation_mae", "ntire_p5", "geo25_psnr", "tex50_psnr", "tex50_hf_ratio",
        ]
        for sname, pred in subsets.items():
            sub_rows = [v for k, v in per_key.items() if pred(k)]
            arm_res[sname] = {m: float(np.nanmean([r[m] for r in sub_rows])) for m in metrics}
        all_summary[arm] = arm_res

    out_json = pk_root / "pk16_dori_summary.json"
    out_json.write_text(json.dumps(all_summary, indent=2))
    print(f"Saved {out_json}\n")

    for sname in ("All-16", "Urban8", "DRealSR8"):
        print(f"=== {sname} ===")
        hdr = (
            f"{'Arm':<22} | {'PSNR':>6} | {'Geo25':>6} | {'Tex50':>6} | {'HF_R':>5} | "
            f"{'LPIPS':>6} | {'DISTS':>6} | {'MUSIQ':>5} | {'CLIP':>5} | {'NIQE':>5} | {'Ori°':>5} | {'P5':>5}"
        )
        print(hdr)
        print("-" * len(hdr))
        for arm in arms:
            if arm not in all_summary:
                continue
            d = all_summary[arm][sname]
            print(
                f"{arm:<22} | {d['y_psnr']:6.3f} | {d['geo25_psnr']:6.3f} | {d['tex50_psnr']:6.3f} | "
                f"{d['tex50_hf_ratio']:5.3f} | {d['lpips']:6.4f} | {d['dists']:6.4f} | {d['musiq']:5.2f} | "
                f"{d['clipiqa']:5.3f} | {d['niqe']:5.3f} | {d['orientation_mae']:5.2f} | {d['ntire_p5']:5.3f}"
            )
        print()

    # Visual comparison grid matching exact 4 scenes of pisa_mode_a_vs_b_pk.png
    chosen = ["urban_img_044", "urban_img_061", "drealsr_Canon_40", "drealsr_IMG_143"]
    col_specs = [
        ("Degraded LR", "lr", None),
        ("Old M_geo\n(Over-broad)", "mpix", None),
        ("New D_ori+Crack\n(Conflict)", "dhall", None),
        ("PiSA-SR Global\n(CVPR'25)", "pisa_global_1.0", pi_cache.get("pisa_global_1.0", {})),
        ("Old Mode B\n(M_geo)", "mode_b_spatial_b0.85", pi_cache.get("mode_b_spatial_b0.85", {})),
        ("New: D_ori+Crack\n(Lambda<=1.0)", "dori_plus_crack", pi_cache.get("dori_plus_crack", {})),
        ("New: D_ori+Crack\n(Boost 1.15)", "dori_boost_1.15", pi_cache.get("dori_boost_1.15", {})),
        ("Ground Truth\n(HR)", "hr", None),
    ]

    fig, axes = plt.subplots(len(chosen), len(col_specs), figsize=(22.4, 11.4), dpi=200)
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
                arr = np.array(Image.open(pk_root / "geo_maps" / f"{key}_mpix.png").convert("RGB"))
            elif kind == "dhall":
                arr = np.array(Image.open(pk_root / "geo_maps" / f"{key}_dhall.png").convert("RGB"))
            else:
                arr = np.array(Image.open(pk_root / "outputs" / kind / f"{key}.png").convert("RGB"))

            patch = arr[y0 : y0 + 256, x0 : x0 + 256]
            if kind in ("mpix", "dhall"):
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
    out_p = Path("reports/phase_d_pk/pisa_dori_ablation.png")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_p, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out_p)


if __name__ == "__main__":
    main()
