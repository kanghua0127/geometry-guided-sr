import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from eval_struct_diff_v3_pk16 import (
    best_patch,
    compute_ntire_p5,
    fmt_sub,
    load_pi,
    load_rgb,
    masked_psnr,
    rgb_to_y,
    save_png,
)
from ggsr.data.paired_sr import pair_files
from ggsr.losses.decoupled_gan_loss import MultiScaleGeoLoss


ARM_KNOBS = {
    "struct_v5_b05": (0.50, 0.50),
    "struct_v5_b08": (0.80, 0.80),
    "struct_v5_b10": (1.00, 1.00),
    "struct_v5_b12": (1.20, 1.20),
    "struct_v5_p10_s05": (1.00, 0.50),
    "struct_v5_p05_s10": (0.50, 1.00),
    "struct_v5_sft_only": (1.00, 0.00),
    "struct_v5_attn_only": (0.00, 1.00),
}

VAL24_ARMS = [
    "struct_v5_b05",
    "struct_v5_b08",
    "struct_v5_b10",
    "struct_v5_p10_s05",
    "struct_v5_p05_s10",
    "struct_v5_sft_only",
    "struct_v5_attn_only",
]

BASELINES = [
    "pisa_global_1.0",
    "nogeo_b05",
    "nogeo_b10",
    "struct_v3_b05",
    "struct_v3_b10",
    "struct_v4_b05",
    "struct_v4_b10",
]

METRICS = [
    "y_psnr",
    "geo25_psnr",
    "lpips",
    "dists",
    "musiq",
    "clipiqa",
    "niqe",
    "orientation_mae",
    "ntire_p5",
]


def load_up_512(lr_path: Path, device: torch.device) -> torch.Tensor:
    with Image.open(lr_path) as im:
        up_pil = im.convert("RGB").resize((512, 512), resample=Image.Resampling.LANCZOS)
    return torch.from_numpy((np.array(up_pil, dtype=np.float32) / 255.0).transpose(2, 0, 1).copy())[None].to(device)


def infer_dataset(model, gate_cfg: dict, hr_dir: str, lr_dir: str, out_dir: Path, arms: list[str], device: torch.device, tag: str):
    pairs = pair_files(hr_dir, lr_dir)
    with torch.no_grad():
        bases, ups = {}, {}
        for key, _, lr_path in pairs:
            x_up = load_up_512(lr_path, device)
            base = model.extract_base(x_up)
            base["g_pix"], base["g_lat"] = model.compute_gate(base, gate_cfg)
            bases[key] = {k: v.cpu() for k, v in base.items()}
            ups[key] = x_up.cpu()

        for arm in arms:
            bp, bs = ARM_KNOBS[arm]
            dzp_list, dzs_list = [], []
            for key, _, _ in pairs:
                bg = {k: v.to(device) for k, v in bases[key].items()}
                out = model.forward_from_base(
                    bg,
                    ups[key].to(device),
                    gamma=1.0,
                    beta_pix=bp,
                    beta_sem=bs,
                    use_ckpt=False,
                    gate_mode="dual_attn",
                )
                save_png(out["sr"], out_dir / "outputs" / arm / f"{key}.png")
                dzp_list.append(float(out["dz_pix"].abs().mean()))
                dzs_list.append(float(out["dz_sem"].abs().mean()))
            print(
                f"[{tag}] {arm:<19} ({len(pairs)} imgs) | |dz_p|={np.mean(dzp_list):.4f} |dz_s|={np.mean(dzs_list):.4f}",
                flush=True,
            )


def _load_v5_model(ckpt_path: str, device: torch.device):
    from ggsr.models.struct_diff_v5 import StructDiffV5

    gate_cfg = json.loads(Path("runs/phase_f_stage2/gate_cfg_selected.json").read_text())["cfg"]
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model = StructDiffV5(
        prior_ckpt="runs/phase_f_stage1/struct_prior_v2/last.pth",
        base_dtype=torch.bfloat16,
        attn_rank=96,
    ).to(device)
    model.load_trainable_state_dict(sd["ema"])
    model.to(device).eval()
    return model, gate_cfg


def _collect_bench_rows(bname: str, hr_dir: str, lr_dir: str, arms: list[str], ms_geo: MultiScaleGeoLoss, device: torch.device):
    out_root = Path("runs/phase_g_bench")
    pairs = pair_files(hr_dir, lr_dir)
    masks, hr_y_map = {}, {}
    for key, hr_path, _ in pairs:
        hr = load_rgb(hr_path).to(device)
        m_hr, _, _ = ms_geo.extract_hr_geometry_field(hr)
        masks[key] = (m_hr >= torch.quantile(m_hr, 0.75)).cpu()
        hr_y_map[key] = rgb_to_y(hr).cpu()

    arm_rows = {}
    for arm in arms:
        pi = load_pi(out_root / bname / "eval" / arm)
        if not pi:
            print(f"[WARN] Missing eval for {bname}/{arm}")
            continue
        rows = []
        for key, _, _ in pairs:
            sr = load_rgb(out_root / bname / "outputs" / arm / f"{key}.png")
            row = dict(pi[key])
            row["geo25_psnr"] = masked_psnr(rgb_to_y(sr), hr_y_map[key], masks[key])
            row["ntire_p5"] = compute_ntire_p5(row)
            row["_id"] = f"{bname}/{key}"
            rows.append(row)
        arm_rows[arm] = rows
    return arm_rows


def _print_table(title: str, arm_rows: dict, arms: list[str]) -> dict:
    n_imgs = len(next(iter(arm_rows.values())))
    print(f"=== {title} (N={n_imgs}) ===")
    hdr = f"{'Arm':<20} | {'PSNR':>6} | {'Geo25':>6} | {'LPIPS':>6} | {'DISTS':>6} | {'MUSIQ':>5} | {'CLIP':>5} | {'NIQE':>5} | {'Ori°':>5} | {'P5':>5}"
    print(hdr)
    print("-" * len(hdr))
    out = {}
    for arm in arms:
        rows = arm_rows.get(arm)
        if not rows:
            continue
        d = {m: float(np.nanmean([r.get(m, np.nan) for r in rows])) for m in METRICS}
        out[arm] = d
        print(
            f"{arm:<20} | {d['y_psnr']:6.3f} | {d['geo25_psnr']:6.3f} | {d['lpips']:6.4f} | "
            f"{d['dists']:6.4f} | {d['musiq']:5.2f} | {d['clipiqa']:5.3f} | {d['niqe']:5.3f} | "
            f"{d['orientation_mae']:5.2f} | {d['ntire_p5']:5.3f}"
        )
    print()
    return out


def _print_paired_deltas(title: str, arm_rows: dict, pairs_to_cmp: list[tuple[str, str]]):
    print(f"-- {title} --")
    for a, b in pairs_to_cmp:
        if a not in arm_rows or b not in arm_rows:
            continue
        ra = {r["_id"]: r for r in arm_rows[a]}
        rb = {r["_id"]: r for r in arm_rows[b]}
        keys = sorted(ra.keys())
        dp5 = np.array([ra[k]["ntire_p5"] - rb[k]["ntire_p5"] for k in keys])
        dps = np.array([ra[k]["y_psnr"] - rb[k]["y_psnr"] for k in keys])
        dg25 = np.array([ra[k]["geo25_psnr"] - rb[k]["geo25_psnr"] for k in keys])
        dori = np.array([ra[k].get("orientation_mae", np.nan) - rb[k].get("orientation_mae", np.nan) for k in keys])
        dniq = np.array([ra[k]["niqe"] - rb[k]["niqe"] for k in keys])
        n = len(keys)
        print(
            f"  {a:<18} vs {b:<15}: "
            f"dPSNR={dps.mean():+.3f}±{dps.std(ddof=1)/np.sqrt(n):.3f} ({(dps>0).mean()*100:4.1f}%) | "
            f"dGeo25={dg25.mean():+.3f} | "
            f"dP5={dp5.mean():+.3f}±{dp5.std(ddof=1)/np.sqrt(n):.3f} ({(dp5>0).mean()*100:4.1f}%) | "
            f"dNIQE={dniq.mean():+.3f} | dOri={np.nanmean(dori):+.2f}°"
        )


def run_val24_report():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ms_geo = MultiScaleGeoLoss().to(device)
    arms = BASELINES + VAL24_ARMS
    rows = _collect_bench_rows("Val24", "data/DIV2K_Val24_Crop512/HR", "data/DIV2K_Val24_Crop512/LR_x4", arms, ms_geo, device)
    summary = _print_table("Val24 (Leak-Free Validation)", rows, arms)

    cmps = []
    for va in VAL24_ARMS:
        cmps.append((va, "pisa_global_1.0"))
        cmps.append((va, "struct_v4_b05"))
    cmps.extend([("struct_v5_b05", "nogeo_b05"), ("struct_v5_b10", "nogeo_b10"), ("struct_v5_sft_only", "pisa_global_1.0"), ("struct_v5_attn_only", "pisa_global_1.0")])
    _print_paired_deltas("Val24 Paired Deltas", rows, cmps)

    rep_dir = Path("reports/phase_g_bench")
    rep_dir.mkdir(parents=True, exist_ok=True)
    (rep_dir / "val24_struct_diff_v5.json").write_text(json.dumps(summary, indent=2))
    print("Saved", rep_dir / "val24_struct_diff_v5.json")


def run_report_and_plot(selected_arms: list[str], best_arm: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ms_geo = MultiScaleGeoLoss().to(device)
    all_test_arms = BASELINES + selected_arms
    all_val_arms = BASELINES + VAL24_ARMS

    bench_cfg = [
        ("DRealSR93", "data/DRealSR_Crop512/HR", "data/DRealSR_Crop512/LR_x4", all_test_arms),
        ("Urban100", "data/Urban100_RealDeg_Crop512/HR", "data/Urban100_RealDeg_Crop512/LR_x4", all_test_arms),
        ("Val24", "data/DIV2K_Val24_Crop512/HR", "data/DIV2K_Val24_Crop512/LR_x4", all_val_arms),
    ]
    per_bench_rows = {}
    for bname, hr_dir, lr_dir, b_arms in bench_cfg:
        per_bench_rows[bname] = _collect_bench_rows(bname, hr_dir, lr_dir, b_arms, ms_geo, device)

    per_bench_rows["Combined193"] = {
        arm: per_bench_rows["DRealSR93"][arm] + per_bench_rows["Urban100"][arm]
        for arm in all_test_arms
        if arm in per_bench_rows["DRealSR93"] and arm in per_bench_rows["Urban100"]
    }

    summary = {}
    for sname, s_arms in [
        ("DRealSR93", all_test_arms),
        ("Urban100", all_test_arms),
        ("Combined193", all_test_arms),
        ("Val24", all_val_arms),
    ]:
        summary[sname] = _print_table(f"{sname} Benchmark", per_bench_rows[sname], s_arms)

    cmps = []
    for va in selected_arms:
        cmps.extend([
            (va, "pisa_global_1.0"),
            (va, "nogeo_b05"),
            (va, "nogeo_b10"),
            (va, "struct_v3_b05"),
            (va, "struct_v4_b05"),
        ])
    print("=== Paired Mean Deltas ± SEM & Win Rates ===")
    for sname in ("DRealSR93", "Urban100", "Combined193", "Val24"):
        _print_paired_deltas(sname, per_bench_rows[sname], cmps)

    rep_dir = Path("reports/phase_g_bench")
    rep_dir.mkdir(parents=True, exist_ok=True)
    (rep_dir / "struct_diff_v5_summary.json").write_text(json.dumps(summary, indent=2))
    print("Saved", rep_dir / "struct_diff_v5_summary.json")

    # 1. Pareto & Decoupling Attribution 2x2 Plot
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10.5), dpi=200)
    styles = {
        "pisa_global_1.0": ("s", "#1f77b4", 120, "PiSA-SR Global 1.0 (CVPR'25)"),
        "nogeo_b05": ("o", "#7f8c8d", 95, "NoGeo b0.5"),
        "nogeo_b10": ("o", "#555555", 95, "NoGeo b1.0"),
        "struct_v3_b05": ("^", "#ff7f0e", 105, "StructDiff-v3 b0.5"),
        "struct_v3_b10": ("^", "#d35400", 105, "StructDiff-v3 b1.0"),
        "struct_v4_b05": ("D", "#9467bd", 105, "StructDiff-v4 b0.5"),
        "struct_v4_b10": ("D", "#6c3483", 105, "StructDiff-v4 b1.0"),
        "struct_v5_b05": ("*", "#d62728", 230, "StructDiff-v5 b0.5 (Ours)"),
        "struct_v5_b08": ("*", "#e84393", 230, "StructDiff-v5 b0.8 (Ours)"),
        "struct_v5_b10": ("*", "#c0392b", 230, "StructDiff-v5 b1.0 (Ours)"),
        "struct_v5_p10_s05": ("P", "#2ca02c", 160, "StructDiff-v5 (bp=1.0, bs=0.5)"),
        "struct_v5_p05_s10": ("X", "#17becf", 160, "StructDiff-v5 (bp=0.5, bs=1.0)"),
    }

    def plot_panel(ax, sname, xk, yk, xl, yl, title, invert_y=False, arms_sub=all_test_arms):
        # Connect family curves cleanly
        for seq, col, ls in [
            (["nogeo_b05", "nogeo_b10"], "#7f8c8d", "--"),
            (["struct_v3_b05", "struct_v3_b10"], "#ff7f0e", ":"),
            (["struct_v4_b05", "struct_v4_b10"], "#9467bd", "-."),
            ([a for a in ["struct_v5_b05", "struct_v5_b08", "struct_v5_b10"] if a in arms_sub], "#d62728", "-"),
        ]:
            xs = [summary[sname][a][xk] for a in seq if a in summary[sname]]
            ys = [summary[sname][a][yk] for a in seq if a in summary[sname]]
            if len(xs) >= 2:
                ax.plot(xs, ys, ls, color=col, lw=1.8, alpha=0.85, zorder=3)

        for a in arms_sub:
            if a not in summary[sname] or a not in styles:
                continue
            mk, col, sz, lbl = styles[a]
            ax.scatter(
                [summary[sname][a][xk]],
                [summary[sname][a][yk]],
                marker=mk,
                s=sz,
                color=col,
                edgecolors="black",
                linewidths=0.7,
                label=lbl,
                zorder=5,
            )
        if invert_y:
            ax.invert_yaxis()
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.set_xlabel(xl, fontsize=10, fontweight="bold")
        ax.set_ylabel(yl, fontsize=10, fontweight="bold")
        ax.set_title(title, fontsize=10.5, fontweight="bold")

    plot_panel(
        axes[0, 0], "Combined193", "y_psnr", "ntire_p5",
        "Y-PSNR (dB) ↑", "NTIRE Perceptual P5 ↑",
        "(a) Combined-193 Held-Out: Fidelity vs. P5 (Top-Right Better)",
    )
    plot_panel(
        axes[0, 1], "DRealSR93", "y_psnr", "niqe",
        "Y-PSNR (dB) ↑", "NIQE ↓ (Higher = Better)",
        "(b) DRealSR93 Real DSLR: Fidelity vs. NIQE (Top-Right Better)",
        invert_y=True,
    )
    plot_panel(
        axes[1, 0], "Urban100", "geo25_psnr", "ntire_p5",
        "Geo25-PSNR (dB) ↑", "NTIRE Perceptual P5 ↑",
        "(c) Urban100 Structural: Geo25-PSNR vs. P5 (Top-Right Better)",
    )

    # Panel (d): Val24 Decoupling Attribution
    attr_arms = ["pisa_global_1.0", "struct_v5_sft_only", "struct_v5_attn_only", "struct_v5_b05", "struct_v5_b10"]
    attr_labels = ["PiSA-SR\n1.0", "v5 SFT\nOnly (pix)", "v5 Attn2\nOnly (full)", "v5 Full\nb0.5", "v5 Full\nb1.0"]
    ax_d = axes[1, 1]
    ax_d2 = ax_d.twinx()
    x_pos = np.arange(len(attr_arms))
    psnrs = [summary["Val24"][a]["y_psnr"] for a in attr_arms]
    p5s = [summary["Val24"][a]["ntire_p5"] for a in attr_arms]
    niqes = [summary["Val24"][a]["niqe"] for a in attr_arms]
    bars = ax_d.bar(x_pos - 0.16, psnrs, width=0.32, color="#2980b9", alpha=0.88, label="Y-PSNR (dB) ↑")
    ax_d2.bar(x_pos + 0.16, p5s, width=0.32, color="#e67e22", alpha=0.88, label="NTIRE P5 ↑")
    for xp, b, nq in zip(x_pos, bars, niqes):
        ax_d.text(xp - 0.16, b.get_height() + 0.04, f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=7.5)
        ax_d2.text(xp + 0.16, p5s[xp] + 0.008, f"{p5s[xp]:.3f}\n(N:{nq:.2f})", ha="center", va="bottom", fontsize=7.0)
    ax_d.set_ylim(min(psnrs) - 0.5, max(psnrs) + 0.6)
    ax_d2.set_ylim(min(p5s) - 0.06, max(p5s) + 0.08)
    ax_d.set_xticks(x_pos)
    ax_d.set_xticklabels(attr_labels, fontsize=8.5, fontweight="bold")
    ax_d.set_ylabel("Y-PSNR (dB) ↑", fontsize=10, fontweight="bold", color="#2980b9")
    ax_d2.set_ylabel("NTIRE P5 ↑", fontsize=10, fontweight="bold", color="#d35400")
    ax_d.set_title("(d) Val24 Branch Decoupling Attribution (SFT on pix vs. Attn2 on full)", fontsize=10.0, fontweight="bold")
    ax_d.grid(True, axis="y", linestyle="--", alpha=0.3)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, fontsize=8.2, frameon=True, bbox_to_anchor=(0.5, 1.01))
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_pareto = rep_dir / "struct_diff_v5_pareto_193.png"
    plt.savefig(out_pareto, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out_pareto)

    # 2. Visual Comparison on 5 representative PK16 scenes
    pk_old = Path("runs/phase_d_pk")
    pk_new = Path("runs/phase_g_bench/PK16")
    pi_pisa = load_pi(pk_old / "eval" / "pisa_global_1.0")
    pi_ng = load_pi(pk_old / "eval" / "rect_nogeo_g10_b05")
    pi_v4 = load_pi(pk_old / "eval" / "struct_v4_g10_b05")
    pi_v5 = load_pi(pk_new / "eval" / best_arm)

    chosen = ["urban_img_092", "urban_img_061", "urban_img_044", "drealsr_Canon_40", "drealsr_P1140122"]
    col_specs = [
        ("Ground Truth\n(HR)", "hr", None, None),
        ("Degraded\nLR (×4)", "lr", None, None),
        ("PiSA-SR Global 1.0\n(CVPR'25)", pk_old / "outputs" / "pisa_global_1.0", pi_pisa, "img"),
        ("NoGeo Baseline\n(b0.5)", pk_old / "outputs" / "rect_nogeo_g10_b05", pi_ng, "img"),
        ("StructDiff-v4\n(b0.5, unet_full)", pk_old / "outputs" / "struct_v4_g10_b05", pi_v4, "img"),
        (f"StructDiff-v5 (Ours)\n({best_arm})", pk_new / "outputs" / best_arm, pi_v5, "img"),
    ]
    fig, axes = plt.subplots(len(chosen), len(col_specs), figsize=(18.5, 14.5), dpi=200)
    for r_idx, key in enumerate(chosen):
        hr = np.array(Image.open(Path("data/PK16/HR") / f"{key}.png").convert("RGB"))
        x0, y0 = best_patch(hr, patch=256)
        for c_idx, (title, src, pi_dict, kind) in enumerate(col_specs):
            ax = axes[r_idx, c_idx]
            if src == "hr":
                arr = hr
            elif src == "lr":
                arr = np.array(
                    Image.open(Path("data/PK16/LR_x4") / f"{key}x4.png")
                    .convert("RGB")
                    .resize((512, 512), resample=Image.Resampling.NEAREST)
                )
            else:
                arr = np.array(Image.open(Path(src) / f"{key}.png").convert("RGB"))
            ax.imshow(arr[y0 : y0 + 256, x0 : x0 + 256])
            ax.set_xticks([])
            ax.set_yticks([])
            if r_idx == 0:
                ax.set_title(title, fontsize=9.2, fontweight="bold", pad=6)
            if c_idx == 0:
                ax.set_ylabel(key, fontsize=8.8, fontweight="bold")
            sub = fmt_sub(pi_dict.get(key, {})) if pi_dict is not None else ""
            if sub:
                ax.set_xlabel(sub, fontsize=6.5, labelpad=3)

    plt.tight_layout()
    out_vis = rep_dir / "struct_diff_v5_visual_pk16.png"
    plt.savefig(out_vis, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out_vis)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", required=True, choices=["val24", "val24_report", "test_full", "report_and_plot"])
    p.add_argument("--ckpt", default="runs/phase_f_stage2/struct_diff_v5/last.pth")
    p.add_argument("--arms", nargs="+", default=["struct_v5_b05", "struct_v5_b08", "struct_v5_b10", "struct_v5_p10_s05"])
    p.add_argument("--best-arm", default="struct_v5_b08")
    args = p.parse_args()

    if args.mode == "val24":
        device = torch.device("cuda")
        model, gate_cfg = _load_v5_model(args.ckpt, device)
        infer_dataset(
            model,
            gate_cfg,
            "data/DIV2K_Val24_Crop512/HR",
            "data/DIV2K_Val24_Crop512/LR_x4",
            Path("runs/phase_g_bench/Val24"),
            VAL24_ARMS,
            device,
            "Val24",
        )
    elif args.mode == "val24_report":
        run_val24_report()
    elif args.mode == "test_full":
        device = torch.device("cuda")
        model, gate_cfg = _load_v5_model(args.ckpt, device)
        for bname, hr_dir, lr_dir in [
            ("DRealSR93", "data/DRealSR_Crop512/HR", "data/DRealSR_Crop512/LR_x4"),
            ("Urban100", "data/Urban100_RealDeg_Crop512/HR", "data/Urban100_RealDeg_Crop512/LR_x4"),
            ("PK16", "data/PK16/HR", "data/PK16/LR_x4"),
        ]:
            infer_dataset(
                model,
                gate_cfg,
                hr_dir,
                lr_dir,
                Path("runs/phase_g_bench") / bname,
                args.arms,
                device,
                bname,
            )
    elif args.mode == "report_and_plot":
        run_report_and_plot(args.arms, args.best_arm)


if __name__ == "__main__":
    main()
