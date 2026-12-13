import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from eval_struct_diff_v3_pk16 import best_patch, compute_ntire_p5, fmt_sub, load_pi, load_rgb, masked_psnr, rgb_to_y, save_png
from eval_struct_diff_v5 import METRICS, _collect_bench_rows, _print_paired_deltas, _print_table, load_up_512
from ggsr.data.paired_sr import pair_files
from ggsr.losses.decoupled_gan_loss import MultiScaleGeoLoss


ARM_KNOBS = {
    "tf_b05": (0.50, 0.50),
    "tf_b08": (0.80, 0.80),
    "tf_b10": (1.00, 1.00),
    "tf_b12": (1.20, 1.20),
    "tf_unet_only": (1.00, 0.00),
    "tf_vae_only": (0.00, 1.00),
}

VAL24_ARMS = ["tf_b05", "tf_b08", "tf_b10", "tf_b12", "tf_unet_only", "tf_vae_only"]
BASELINES = ["pisa_global_1.0", "nogeo_b05", "nogeo_b10", "struct_v4_b05", "struct_v4_b10", "struct_v6_b05", "struct_v6_b08"]


def _load_tf_model(ckpt_path: str, device: torch.device):
    from ggsr.models.tangent_flow_sr import TangentFlowSR

    gate_cfg = json.loads(Path("runs/phase_f_stage2/gate_cfg_selected.json").read_text())["cfg"]
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model = TangentFlowSR(prior_ckpt="runs/phase_f_stage1/struct_prior_v2/last.pth", base_dtype=torch.bfloat16).to(device)
    model.load_trainable_state_dict(sd["ema"])
    model.to(device).eval()
    return model, gate_cfg


def infer_dataset(model, gate_cfg: dict, hr_dir: str, lr_dir: str, out_dir: Path, arms: list[str], device: torch.device, tag: str):
    pairs = pair_files(hr_dir, lr_dir)
    with torch.no_grad():
        bases, ups = {}, {}
        for key, _, lr_path in pairs:
            x_up = load_up_512(lr_path, device)
            base = model.extract_base(x_up, gate_cfg=gate_cfg)
            bases[key] = {k: v.cpu() for k, v in base.items()}
            ups[key] = x_up.cpu()

        for arm in arms:
            bu, bv = ARM_KNOBS[arm]
            dz_list, dx_list = [], []
            for key, _, _ in pairs:
                bg = {k: v.to(device) for k, v in bases[key].items()}
                out = model.forward_from_base(bg, ups[key].to(device), gamma=1.0, beta_unet=bu, beta_vae=bv, use_ckpt=False)
                save_png(out["sr"], out_dir / "outputs" / arm / f"{key}.png")
                dz_list.append(float((out["z_out"] - out["z_pisa"]).abs().mean()))
                dx_list.append(float((out["sr"] - bg["img_sem_base"]).abs().mean()))
            print(f"[{tag}] {arm:<15} ({len(pairs)} imgs) | |dz|={np.mean(dz_list):.4f} |dx|={np.mean(dx_list):.4f}", flush=True)


def run_val24_report():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ms_geo = MultiScaleGeoLoss().to(device)
    arms = BASELINES + VAL24_ARMS
    rows = _collect_bench_rows("Val24", "data/DIV2K_Val24_Crop512/HR", "data/DIV2K_Val24_Crop512/LR_x4", arms, ms_geo, device)
    summary = _print_table("Val24 (Leak-Free Validation)", rows, arms)
    cmps = []
    for va in VAL24_ARMS:
        cmps.extend([(va, "pisa_global_1.0"), (va, "struct_v6_b05")])
    cmps.extend([("tf_b05", "nogeo_b05"), ("tf_b10", "nogeo_b10")])
    _print_paired_deltas("Val24 Paired Deltas", rows, cmps)

    rep_dir = Path("reports/phase_i_tangent")
    rep_dir.mkdir(parents=True, exist_ok=True)
    (rep_dir / "val24_tangent_flow.json").write_text(json.dumps(summary, indent=2))
    print("Saved", rep_dir / "val24_tangent_flow.json")


def _subset_summary(rows_by_arm: dict, keys_sub: list[str], arms: list[str]) -> dict:
    out = {}
    key_set = set(keys_sub)
    for a in arms:
        if a not in rows_by_arm:
            continue
        sub = [r for r in rows_by_arm[a] if r["_id"].split("/")[-1] in key_set]
        out[a] = {m: float(np.nanmean([r.get(m, np.nan) for r in sub])) for m in METRICS}
    return out


def run_report_and_plot(selected_arms: list[str], best_arm: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ms_geo = MultiScaleGeoLoss().to(device)
    all_test_arms = BASELINES + selected_arms
    all_val_arms = BASELINES + VAL24_ARMS

    per_bench_rows = {
        "DRealSR93": _collect_bench_rows("DRealSR93", "data/DRealSR_Crop512/HR", "data/DRealSR_Crop512/LR_x4", all_test_arms, ms_geo, device),
        "Urban100": _collect_bench_rows("Urban100", "data/Urban100_RealDeg_Crop512/HR", "data/Urban100_RealDeg_Crop512/LR_x4", all_test_arms, ms_geo, device),
        "Val24": _collect_bench_rows("Val24", "data/DIV2K_Val24_Crop512/HR", "data/DIV2K_Val24_Crop512/LR_x4", all_val_arms, ms_geo, device),
    }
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

    # Hardest-25 Urban100 failure slices (by PiSA-SR orientation_mae and lpips)
    u_pisa = {r["_id"].split("/")[-1]: r for r in per_bench_rows["Urban100"]["pisa_global_1.0"]}
    u_keys = sorted(u_pisa.keys())
    hard_ori = sorted(u_keys, key=lambda k: u_pisa[k]["orientation_mae"], reverse=True)[:25]
    hard_lp = sorted(u_keys, key=lambda k: u_pisa[k]["lpips"], reverse=True)[:25]
    for tag, ks in [("Urban100_Hard25_Ori", hard_ori), ("Urban100_Hard25_LPIPS", hard_lp)]:
        sub_d = _subset_summary(per_bench_rows["Urban100"], ks, all_test_arms)
        summary[tag] = sub_d
        print(f"=== {tag} (N=25) ===")
        hdr = f"{'Arm':<20} | {'PSNR':>6} | {'Geo25':>6} | {'LPIPS':>6} | {'DISTS':>6} | {'MUSIQ':>5} | {'CLIP':>5} | {'NIQE':>5} | {'Ori°':>5} | {'P5':>5}"
        print(hdr)
        print("-" * len(hdr))
        for a in all_test_arms:
            if a not in sub_d:
                continue
            d = sub_d[a]
            print(
                f"{a:<20} | {d['y_psnr']:6.3f} | {d['geo25_psnr']:6.3f} | {d['lpips']:6.4f} | "
                f"{d['dists']:6.4f} | {d['musiq']:5.2f} | {d['clipiqa']:5.3f} | {d['niqe']:5.3f} | "
                f"{d['orientation_mae']:5.2f} | {d['ntire_p5']:5.3f}"
            )
        print()

    cmps = []
    for va in selected_arms:
        cmps.extend([(va, "pisa_global_1.0"), (va, "nogeo_b05"), (va, "struct_v4_b05"), (va, "struct_v6_b05")])
    print("=== Paired Mean Deltas ± SEM & Win Rates ===")
    for sname in ("DRealSR93", "Urban100", "Combined193", "Val24"):
        _print_paired_deltas(sname, per_bench_rows[sname], cmps)

    rep_dir = Path("reports/phase_i_tangent")
    rep_dir.mkdir(parents=True, exist_ok=True)
    (rep_dir / "tangent_flow_summary.json").write_text(json.dumps(summary, indent=2))
    print("Saved", rep_dir / "tangent_flow_summary.json")

    # 1. Pareto 2x2 figure
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10.5), dpi=200)
    styles = {
        "pisa_global_1.0": ("s", "#1f77b4", 120, "PiSA-SR Global 1.0 (CVPR'25)"),
        "nogeo_b05": ("o", "#7f8c8d", 95, "NoGeo b0.5"),
        "nogeo_b10": ("o", "#555555", 95, "NoGeo b1.0"),
        "struct_v4_b05": ("D", "#9467bd", 105, "StructDiff-v4 b0.5"),
        "struct_v4_b10": ("D", "#6c3483", 105, "StructDiff-v4 b1.0"),
        "struct_v6_b05": ("^", "#ff7f0e", 115, "StructDiff-v6 b0.5"),
        "struct_v6_b08": ("^", "#d35400", 115, "StructDiff-v6 b0.8"),
        "tf_b05": ("*", "#d62728", 240, "TangentFlow-SR b0.5 (Ours)"),
        "tf_b08": ("*", "#e84393", 240, "TangentFlow-SR b0.8 (Ours)"),
        "tf_b10": ("*", "#c0392b", 240, "TangentFlow-SR b1.0 (Ours)"),
        "tf_b12": ("*", "#900c3f", 240, "TangentFlow-SR b1.2 (Ours)"),
    }

    def plot_panel(ax, sname, xk, yk, xl, yl, title, invert_x=False, invert_y=False):
        for seq, col, ls in [
            (["nogeo_b05", "nogeo_b10"], "#7f8c8d", "--"),
            (["struct_v4_b05", "struct_v4_b10"], "#9467bd", "-."),
            (["struct_v6_b05", "struct_v6_b08"], "#ff7f0e", ":"),
            ([a for a in ["tf_b05", "tf_b08", "tf_b10", "tf_b12"] if a in selected_arms], "#d62728", "-"),
        ]:
            xs = [summary[sname][a][xk] for a in seq if a in summary[sname]]
            ys = [summary[sname][a][yk] for a in seq if a in summary[sname]]
            if len(xs) >= 2:
                ax.plot(xs, ys, ls, color=col, lw=1.9, alpha=0.88, zorder=3)
        for a in all_test_arms:
            if a not in summary[sname] or a not in styles:
                continue
            mk, col, sz, lbl = styles[a]
            ax.scatter([summary[sname][a][xk]], [summary[sname][a][yk]], marker=mk, s=sz, color=col, edgecolors="black", linewidths=0.7, label=lbl, zorder=5)
        if invert_x:
            ax.invert_xaxis()
        if invert_y:
            ax.invert_yaxis()
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.set_xlabel(xl, fontsize=10, fontweight="bold")
        ax.set_ylabel(yl, fontsize=10, fontweight="bold")
        ax.set_title(title, fontsize=10.5, fontweight="bold")

    plot_panel(axes[0, 0], "Combined193", "y_psnr", "ntire_p5", "Y-PSNR (dB) ↑", "NTIRE Perceptual P5 ↑", "(a) Combined-193 Held-Out: Fidelity vs. P5 (Top-Right Better)")
    plot_panel(axes[0, 1], "DRealSR93", "y_psnr", "niqe", "Y-PSNR (dB) ↑", "NIQE ↓ (Higher = Better)", "(b) DRealSR93 Real DSLR: Fidelity vs. NIQE (Top-Right Better)", invert_y=True)
    plot_panel(axes[1, 0], "Urban100_Hard25_LPIPS", "lpips", "ntire_p5", "LPIPS ↓ (Right = Lower/Better)", "NTIRE Perceptual P5 ↑", "(c) Urban100 Hardest-25 Failures: LPIPS vs. P5 (Top-Right Better)", invert_x=True)

    attr_arms = ["pisa_global_1.0", "tf_unet_only", "tf_vae_only", "tf_b05", "tf_b10"]
    attr_labels = ["PiSA-SR\n1.0", "TF UNet\nOnly", "TF VAE\nOnly", "TF Full\nb0.5", "TF Full\nb1.0"]
    ax_d = axes[1, 1]
    ax_d2 = ax_d.twinx()
    x_pos = np.arange(len(attr_arms))
    psnrs = [summary["Val24"][a]["y_psnr"] for a in attr_arms]
    p5s = [summary["Val24"][a]["ntire_p5"] for a in attr_arms]
    niqes = [summary["Val24"][a]["niqe"] for a in attr_arms]
    bars = ax_d.bar(x_pos - 0.16, psnrs, width=0.32, color="#2980b9", alpha=0.88)
    ax_d2.bar(x_pos + 0.16, p5s, width=0.32, color="#e67e22", alpha=0.88)
    for xp, b, nq in zip(x_pos, bars, niqes):
        ax_d.text(xp - 0.16, b.get_height() + 0.02, f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=7.5)
        ax_d2.text(xp + 0.16, p5s[xp] + 0.004, f"{p5s[xp]:.3f}\n(N:{nq:.2f})", ha="center", va="bottom", fontsize=7.0)
    ax_d.set_ylim(min(psnrs) - 0.35, max(psnrs) + 0.45)
    ax_d2.set_ylim(min(p5s) - 0.04, max(p5s) + 0.06)
    ax_d.set_xticks(x_pos)
    ax_d.set_xticklabels(attr_labels, fontsize=8.5, fontweight="bold")
    ax_d.set_ylabel("Y-PSNR (dB) ↑", fontsize=10, fontweight="bold", color="#2980b9")
    ax_d2.set_ylabel("NTIRE P5 ↑", fontsize=10, fontweight="bold", color="#d35400")
    ax_d.set_title("(d) Val24 UNet vs. VAE-Decoder Tangent Attribution", fontsize=10.0, fontweight="bold")
    ax_d.grid(True, axis="y", linestyle="--", alpha=0.3)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, fontsize=8.2, frameon=True, bbox_to_anchor=(0.5, 1.01))
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_pareto = rep_dir / "tangent_flow_pareto_193.png"
    plt.savefig(out_pareto, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out_pareto)

    # 2. Visual Comparison on 5 hard structural PK16 scenes
    pk_old = Path("runs/phase_d_pk")
    pk_v6 = Path("runs/phase_g_bench/PK16")
    pk_tf = Path("runs/phase_g_bench/PK16")
    pi_pisa = load_pi(pk_old / "eval" / "pisa_global_1.0")
    pi_ng = load_pi(pk_old / "eval" / "rect_nogeo_g10_b05")
    pi_v6 = load_pi(pk_v6 / "eval" / "struct_v6_b05")
    pi_tf = load_pi(pk_tf / "eval" / best_arm)

    chosen = ["urban_img_092", "urban_img_061", "urban_img_044", "urban_img_011", "drealsr_Canon_40"]
    col_specs = [
        ("Ground Truth\n(HR)", "hr", None),
        ("Degraded\nLR (×4)", "lr", None),
        ("PiSA-SR 1.0\n(CVPR'25)", pk_old / "outputs" / "pisa_global_1.0", pi_pisa),
        ("NoGeo Baseline\n(b0.5)", pk_old / "outputs" / "rect_nogeo_g10_b05", pi_ng),
        ("StructDiff-v6\n(b0.5)", pk_v6 / "outputs" / "struct_v6_b05", pi_v6),
        (f"TangentFlow-SR (Ours)\n({best_arm})", pk_tf / "outputs" / best_arm, pi_tf),
    ]
    fig, axes = plt.subplots(len(chosen), len(col_specs), figsize=(18.5, 14.5), dpi=200)
    for r_idx, key in enumerate(chosen):
        hr = np.array(Image.open(Path("data/PK16/HR") / f"{key}.png").convert("RGB"))
        x0, y0 = best_patch(hr, patch=256)
        for c_idx, (title, src, pi_dict) in enumerate(col_specs):
            ax = axes[r_idx, c_idx]
            if src == "hr":
                arr = hr
            elif src == "lr":
                arr = np.array(Image.open(Path("data/PK16/LR_x4") / f"{key}x4.png").convert("RGB").resize((512, 512), resample=Image.Resampling.NEAREST))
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
    out_vis = rep_dir / "tangent_flow_visual_pk16.png"
    plt.savefig(out_vis, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out_vis)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", required=True, choices=["val24", "val24_report", "test_full", "report_and_plot"])
    p.add_argument("--ckpt", default="runs/phase_i_tangent/tangent_flow_sr/last.pth")
    p.add_argument("--arms", nargs="+", default=["tf_b05", "tf_b08", "tf_b10"])
    p.add_argument("--best-arm", default="tf_b08")
    args = p.parse_args()

    if args.mode == "val24":
        device = torch.device("cuda")
        model, gate_cfg = _load_tf_model(args.ckpt, device)
        infer_dataset(model, gate_cfg, "data/DIV2K_Val24_Crop512/HR", "data/DIV2K_Val24_Crop512/LR_x4", Path("runs/phase_g_bench/Val24"), VAL24_ARMS, device, "Val24")
    elif args.mode == "val24_report":
        run_val24_report()
    elif args.mode == "test_full":
        device = torch.device("cuda")
        model, gate_cfg = _load_tf_model(args.ckpt, device)
        for bname, hr_dir, lr_dir in [
            ("DRealSR93", "data/DRealSR_Crop512/HR", "data/DRealSR_Crop512/LR_x4"),
            ("Urban100", "data/Urban100_RealDeg_Crop512/HR", "data/Urban100_RealDeg_Crop512/LR_x4"),
            ("PK16", "data/PK16/HR", "data/PK16/LR_x4"),
        ]:
            infer_dataset(model, gate_cfg, hr_dir, lr_dir, Path("runs/phase_g_bench") / bname, args.arms, device, bname)
    elif args.mode == "report_and_plot":
        run_report_and_plot(args.arms, args.best_arm)


if __name__ == "__main__":
    main()
