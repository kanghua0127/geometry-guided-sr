import argparse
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
from ggsr.metrics.image_quality import uint8


def load_rgb(path: Path) -> torch.Tensor:
    arr = np.array(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr.transpose(2, 0, 1).copy())[None]


def save_png(t_01: torch.Tensor, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(uint8(t_01[0])).save(path)


def run_infer(ckpt_name: str, prefix: str):
    from ggsr.models.struct_diff_sr import StructDiffSR

    device = torch.device("cuda")
    out_root = Path("runs/phase_d_pk")
    map_dir = out_root / "struct_maps"
    map_dir.mkdir(parents=True, exist_ok=True)
    pairs = pair_files("data/PK16/HR", "data/PK16/LR_x4")

    model = StructDiffSR(base_dtype=torch.bfloat16, attn_rank=96).to(device).eval()
    sd = torch.load(f"runs/phase_e_struct/{ckpt_name}/last.pth", map_location="cpu", weights_only=True)
    model.load_trainable_state_dict(sd["model"])
    model.to(device).eval()

    bases = {}
    ups = {}
    with torch.no_grad():
        for key, _, lr_path in pairs:
            with Image.open(lr_path) as im:
                up_pil = im.convert("RGB").resize((512, 512), resample=Image.Resampling.LANCZOS)
            x_up = torch.from_numpy((np.array(up_pil, dtype=np.float32) / 255.0).transpose(2, 0, 1).copy())[None].to(device)
            base = model.extract_base(x_up)
            # Save orientation-conflict map [0, 1] -> uint8 grayscale for visualization
            dori = (base["d_ori_n"][0, 0].clamp(0.0, 1.0).cpu().numpy() * 255.0).round().astype(np.uint8)
            Image.fromarray(dori).save(map_dir / f"{key}_dori.png")
            bases[key] = {k: v.cpu() for k, v in base.items()}
            ups[key] = x_up.cpu()

    knob_specs = [
        (f"{prefix}_g10_b05", 1.00, 0.50),
        (f"{prefix}_g10_b10", 1.00, 1.00),
        (f"{prefix}_g10_b15", 1.00, 1.50),
    ]
    with torch.no_grad():
        for arm, g_val, b_val in knob_specs:
            dhf_means = []
            for key, _, _ in pairs:
                base_gpu = {k: v.to(device) for k, v in bases[key].items()}
                x_up_gpu = ups[key].to(device)
                out = model.forward_from_base(base_gpu, x_up_gpu, gamma=g_val, beta=b_val, use_ckpt=False)
                save_png(out["sr"], out_root / "outputs" / arm / f"{key}.png")
                dhf_means.append(float(out["d_hf"].abs().mean().item()))
            print(f"[{arm}] saved 16 imgs | |d_hf|={np.mean(dhf_means):.4f}")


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
        f"LPIPS {d.get('lpips', 0):.3f} | NIQE {d.get('niqe', 0):.2f} | Ori {d.get('orientation_mae', 0):.1f}°"
    )


def run_plot():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pk_root = Path("runs/phase_d_pk")
    pairs = pair_files("data/PK16/HR", "data/PK16/LR_x4")
    ms_geo = MultiScaleGeoLoss().to(device)

    masks, hr_y_map = {}, {}
    for key, hr_path, _ in pairs:
        hr = load_rgb(hr_path).to(device)
        m_hr, _, _ = ms_geo.extract_hr_geometry_field(hr)
        geo25 = m_hr >= torch.quantile(m_hr, 0.75)
        masks[key] = geo25.cpu()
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
    nogeo_arms = ["rect_nogeo_g10_b05", "rect_nogeo_g10_b10", "rect_nogeo_g10_b15"]
    struct_v1_arms = ["struct_v1_g10_b05", "struct_v1_g10_b10", "struct_v1_g10_b15"]
    struct_v2_arms = ["struct_v2_g10_b05", "struct_v2_g10_b10", "struct_v2_g10_b15"]
    all_arms = [a for a, _ in global_arms] + nogeo_arms + struct_v1_arms + struct_v2_arms

    subsets = {
        "All-16": lambda k: True,
        "Urban8": lambda k: k.startswith("urban_"),
        "DRealSR8": lambda k: k.startswith("drealsr_"),
    }

    pi_cache = {}
    summary = {}
    for arm in all_arms:
        pi = load_pi(pk_root / "eval" / arm)
        if not pi:
            print(f"[WARN] Missing eval for {arm}")
            continue
        pi_cache[arm] = pi
        per_key = {}
        for key, _, _ in pairs:
            sr = load_rgb(pk_root / "outputs" / arm / f"{key}.png")
            y_sr = rgb_to_y(sr)
            row = dict(pi[key])
            row["geo25_psnr"] = masked_psnr(y_sr, hr_y_map[key], masks[key])
            row["ntire_p5"] = compute_ntire_p5(row)
            per_key[key] = row

        arm_res = {}
        metrics = [
            "y_psnr", "geo25_psnr", "lpips", "dists",
            "musiq", "clipiqa", "niqe", "orientation_mae", "ntire_p5",
        ]
        for sname, pred in subsets.items():
            sub_rows = [v for k, v in per_key.items() if pred(k)]
            arm_res[sname] = {m: float(np.nanmean([r[m] for r in sub_rows])) for m in metrics}
        summary[arm] = arm_res

    rep_dir = Path("reports/phase_e_struct")
    rep_dir.mkdir(parents=True, exist_ok=True)
    (rep_dir / "pk16_struct_diff_v2_summary.json").write_text(json.dumps(summary, indent=2))

    for sname in ("All-16", "Urban8", "DRealSR8"):
        print(f"=== {sname} (PiSA-SR Global vs NoGeo vs StructDiff-v1 vs StructDiff-v2 Ours) ===")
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

    print("=== Direct Deltas: StructDiff-v2 vs NoGeo (Same Step Budget) ===")
    for b_suf in ("b05", "b10", "b15"):
        sa, na = f"struct_v2_g10_{b_suf}", f"rect_nogeo_g10_{b_suf}"
        if sa in summary and na in summary:
            for sname in ("All-16", "Urban8", "DRealSR8"):
                ds, dn = summary[sa][sname], summary[na][sname]
                print(
                    f"[{sname:<8}] {b_suf}: "
                    f"dPSNR={ds['y_psnr']-dn['y_psnr']:+.3f} | dGeo25={ds['geo25_psnr']-dn['geo25_psnr']:+.3f} | "
                    f"dLPIPS={ds['lpips']-dn['lpips']:+.4f} | dMUSIQ={ds['musiq']-dn['musiq']:+.2f} | "
                    f"dNIQE={ds['niqe']-dn['niqe']:+.3f} | dOri={ds['orientation_mae']-dn['orientation_mae']:+.2f}° | dP5={ds['ntire_p5']-dn['ntire_p5']:+.3f}"
                )

    print("=== Direct Deltas: StructDiff-v2 vs Official PiSA-SR Global (1.0) ===")
    for b_suf in ("b05", "b10"):
        sa = f"struct_v2_g10_{b_suf}"
        if sa in summary and "pisa_global_1.0" in summary:
            for sname in ("All-16", "Urban8", "DRealSR8"):
                ds, dg = summary[sa][sname], summary["pisa_global_1.0"][sname]
                print(
                    f"[{sname:<8}] struct_v2_{b_suf} vs pisa_1.0: "
                    f"dPSNR={ds['y_psnr']-dg['y_psnr']:+.3f} | dGeo25={ds['geo25_psnr']-dg['geo25_psnr']:+.3f} | "
                    f"dLPIPS={ds['lpips']-dg['lpips']:+.4f} | dMUSIQ={ds['musiq']-dg['musiq']:+.2f} | "
                    f"dNIQE={ds['niqe']-dg['niqe']:+.3f} | dOri={ds['orientation_mae']-dg['orientation_mae']:+.2f}° | dP5={ds['ntire_p5']-dg['ntire_p5']:+.3f}"
                )

    # 1. Pareto curve plot (All-16 & DRealSR8)
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.5), dpi=200)
    row_cfgs = [("All-16 (Urban8 + DRealSR8)", "All-16"), ("DRealSR8 (Real DSLR Photos)", "DRealSR8")]
    col_cfgs = [
        ("y_psnr", "musiq", "Y-PSNR (dB) ↑", "MUSIQ ↑", False, "MUSIQ vs. Y-PSNR (Top-Right Better)"),
        ("geo25_psnr", "musiq", "Geo25-PSNR (dB) ↑", "MUSIQ ↑", False, "MUSIQ vs. High-Geo PSNR (Top-Right Better)"),
        ("y_psnr", "lpips", "Y-PSNR (dB) ↑", "LPIPS ↓ (Higher = Better)", True, "LPIPS (Inverted) vs. Y-PSNR (Top-Right Better)"),
    ]
    styles = {
        "rect_nogeo_g10_b05": ("o", "#7f8c8d", "NoGeo (b0.5/1.0/1.5)"),
        "rect_nogeo_g10_b10": ("o", "#7f8c8d", None),
        "rect_nogeo_g10_b15": ("o", "#7f8c8d", None),
        "struct_v1_g10_b05": ("^", "#ff7f0e", "StructDiff-v1 (b0.5/1.0/1.5)"),
        "struct_v1_g10_b10": ("^", "#ff7f0e", None),
        "struct_v1_g10_b15": ("^", "#ff7f0e", None),
        "struct_v2_g10_b05": ("*", "#d62728", "StructDiff-v2 (b0.5)"),
        "struct_v2_g10_b10": ("*", "#9467bd", "StructDiff-v2 (b1.0)"),
        "struct_v2_g10_b15": ("*", "#2ca02c", "StructDiff-v2 (b1.5)"),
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

            for arm_seq, ls, col, lw in (
                (nogeo_arms, "--", "#7f8c8d", 1.6),
                (struct_v1_arms, ":", "#ff7f0e", 1.6),
                (struct_v2_arms, "-", "#d62728", 2.4),
            ):
                xs = [summary[a][sname][xk] for a in arm_seq if a in summary]
                ys = [summary[a][sname][yk] for a in arm_seq if a in summary]
                if len(xs) >= 2:
                    ax.plot(xs, ys, ls, color=col, lw=lw, alpha=0.88, zorder=4)

            for sp, (mk, col, lbl) in styles.items():
                if sp not in summary:
                    continue
                sx, sy = summary[sp][sname][xk], summary[sp][sname][yk]
                ms_sz = 13 if mk == "*" else 8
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
                ax.legend(fontsize=7.0, loc="best", framealpha=0.9)

    plt.tight_layout()
    out_pareto = rep_dir / "struct_diff_v2_pareto_pk16.png"
    plt.savefig(out_pareto, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out_pareto)

    # 2. Visual comparison on 5 hard failure scenes
    chosen = ["urban_img_092", "urban_img_061", "urban_img_044", "drealsr_Canon_40", "drealsr_P1140122"]
    col_specs = [
        ("Degraded LR", "lr", None),
        ("Orientation Conflict\n(d_ori_n)", "dori", None),
        ("PiSA-SR Global\n(CVPR'25)", "pisa_global_1.0", pi_cache.get("pisa_global_1.0", {})),
        ("NoGeo Baseline\n(b1.0)", "rect_nogeo_g10_b10", pi_cache.get("rect_nogeo_g10_b10", {})),
        ("StructDiff-v1\n(b1.0)", "struct_v1_g10_b10", pi_cache.get("struct_v1_g10_b10", {})),
        ("StructDiff-v2 (Ours)\n(b1.0)", "struct_v2_g10_b10", pi_cache.get("struct_v2_g10_b10", {})),
        ("Ground Truth\n(HR)", "hr", None),
    ]
    fig, axes = plt.subplots(len(chosen), len(col_specs), figsize=(20.0, 14.2), dpi=200)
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
            elif kind == "dori":
                arr = np.array(Image.open(pk_root / "struct_maps" / f"{key}_dori.png").convert("RGB"))
            else:
                arr = np.array(Image.open(pk_root / "outputs" / kind / f"{key}.png").convert("RGB"))
            patch = arr[y0 : y0 + 256, x0 : x0 + 256]
            if kind == "dori":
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
                ax.set_xlabel(sub, fontsize=6.6, labelpad=3)

    plt.tight_layout()
    out_vis = rep_dir / "struct_diff_v2_visual_pk16.png"
    plt.savefig(out_vis, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out_vis)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", required=True, choices=["infer", "plot"])
    p.add_argument("--ckpt-name", default="struct_diff_v2")
    p.add_argument("--prefix", default="struct_v2")
    args = p.parse_args()
    if args.mode == "infer":
        run_infer(args.ckpt_name, args.prefix)
    else:
        run_plot()


if __name__ == "__main__":
    main()
