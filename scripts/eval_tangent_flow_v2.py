import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from eval_struct_diff_v3_pk16 import best_patch, fmt_sub, load_pi, save_png
from eval_struct_diff_v5 import METRICS, _collect_bench_rows, _print_paired_deltas, _print_table, load_up_512
from eval_tangent_flow_sr import _subset_summary
from ggsr.data.paired_sr import pair_files
from ggsr.losses.decoupled_gan_loss import MultiScaleGeoLoss


ARM_KNOBS = {
    "tf2_b05": (0.50, 0.50, 0.50),
    "tf2_b08": (0.80, 0.80, 0.80),
    "tf2_b10": (1.00, 1.00, 1.00),
    "tf2_b12": (1.20, 1.20, 1.20),
    "tf2_geo_only": (1.00, 1.00, 0.00),
    "tf2_sem_only": (0.00, 0.00, 1.00),
    "tf2_g05_s10": (0.50, 0.50, 1.00),
    "tf2_g10_s05": (1.00, 1.00, 0.50),
}

VAL24_ARMS = ["tf2_b05", "tf2_b08", "tf2_b10", "tf2_geo_only", "tf2_sem_only", "tf2_g05_s10"]
BASELINES = [
    "pisa_global_1.0",
    "nogeo_b05",
    "nogeo_b10",
    "struct_v4_b05",
    "struct_v4_b10",
    "struct_v6_b05",
    "tf_b05",
    "tf_b08",
]


def _load_tf2_model(ckpt_path: str, device: torch.device):
    from ggsr.models.tangent_flow_v2 import TangentFlowV2

    gate_cfg = json.loads(Path("runs/phase_f_stage2/gate_cfg_selected.json").read_text())["cfg"]
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model = TangentFlowV2(
        prior_ckpt="runs/phase_f_stage1/struct_prior_v2/last.pth",
        base_dtype=torch.bfloat16,
        attn_rank=32,
    ).to(device)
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
            bg_v, bv_v, bs_v = ARM_KNOBS[arm]
            dz_list, dx_list = [], []
            for key, _, _ in pairs:
                bg = {k: v.to(device) for k, v in bases[key].items()}
                out = model.forward_from_base(
                    bg,
                    ups[key].to(device),
                    gamma=1.0,
                    beta_geo=bg_v,
                    beta_vae=bv_v,
                    beta_sem=bs_v,
                    use_ckpt=False,
                )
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
        cmps.extend([(va, "pisa_global_1.0"), (va, "tf_b05"), (va, "struct_v4_b05")])
    cmps.extend([("tf2_b05", "nogeo_b05"), ("tf2_b08", "nogeo_b05")])
    _print_paired_deltas("Val24 Paired Deltas", rows, cmps)

    rep_dir = Path("reports/phase_i_tangent")
    rep_dir.mkdir(parents=True, exist_ok=True)
    (rep_dir / "val24_tangent_flow_v2.json").write_text(json.dumps(summary, indent=2))
    print("Saved", rep_dir / "val24_tangent_flow_v2.json")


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
        cmps.extend([
            (va, "pisa_global_1.0"),
            (va, "nogeo_b05"),
            (va, "struct_v4_b05"),
            (va, "struct_v6_b05"),
            (va, "tf_b05"),
        ])
    print("=== Paired Mean Deltas ± SEM & Win Rates ===")
    for sname in ("DRealSR93", "Urban100", "Combined193", "Val24"):
        _print_paired_deltas(sname, per_bench_rows[sname], cmps)

    rep_dir = Path("reports/phase_i_tangent")
    rep_dir.mkdir(parents=True, exist_ok=True)
    (rep_dir / "tangent_flow_v2_summary.json").write_text(json.dumps(summary, indent=2))
    print("Saved", rep_dir / "tangent_flow_v2_summary.json")

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10.5), dpi=200)
    styles = {
        "pisa_global_1.0": ("s", "#1f77b4", 120, "PiSA-SR Global 1.0 (CVPR'25)"),
        "nogeo_b05": ("o", "#7f8c8d", 95, "NoGeo b0.5"),
        "nogeo_b10": ("o", "#555555", 95, "NoGeo b1.0"),
        "struct_v4_b05": ("D", "#9467bd", 105, "StructDiff-v4 b0.5"),
        "struct_v4_b10": ("D", "#6c3483", 105, "StructDiff-v4 b1.0"),
        "struct_v6_b05": ("^", "#ff7f0e", 110, "StructDiff-v6 b0.5"),
        "tf_b05": ("P", "#2ca02c", 120, "TangentFlow-v1 b0.5"),
        "tf_b08": ("P", "#1e8449", 120, "TangentFlow-v1 b0.8"),
        "tf2_b05": ("*", "#d62728", 250, "TangentFlow-v2 b0.5 (Ours)"),
        "tf2_b08": ("*", "#e84393", 250, "TangentFlow-v2 b0.8 (Ours)"),
        "tf2_b10": ("*", "#c0392b", 250, "TangentFlow-v2 b1.0 (Ours)"),
        "tf2_g05_s10": ("X", "#17becf", 180, "TangentFlow-v2 (g0.5, s1.0)"),
    }

    def plot_panel(ax, sname, xk, yk, xl, yl, title, invert_x=False, invert_y=False):
        for seq, col, ls in [
            (["nogeo_b05", "nogeo_b10"], "#7f8c8d", "--"),
            (["struct_v4_b05", "struct_v4_b10"], "#9467bd", "-."),
            (["tf_b05", "tf_b08"], "#2ca02c", ":"),
            ([a for a in ["tf2_b05", "tf2_b08", "tf2_b10"] if a in selected_arms], "#d62728", "-"),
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

    attr_arms = ["pisa_global_1.0", "tf2_geo_only", "tf2_sem_only", "tf2_b05", "tf2_b10"]
    attr_labels = ["PiSA-SR\n1.0", "TF2 Geo\nOnly", "TF2 Sem\nOnly", "TF2 Full\nb0.5", "TF2 Full\nb1.0"]
    ax_d = axes[1, 1]
    ax_d2 = ax_d.twinx()
    x_pos = np.arange(len(attr_arms))
    psnrs = [summary["Val24"][a]["y_psnr"] for a in attr_arms]
    p5s = [summary["Val24"][a]["ntire_p5"] for a in attr_arms]
    clips = [summary["Val24"][a]["clipiqa"] for a in attr_arms]
    bars = ax_d.bar(x_pos - 0.16, psnrs, width=0.32, color="#2980b9", alpha=0.88)
    ax_d2.bar(x_pos + 0.16, p5s, width=0.32, color="#e67e22", alpha=0.88)
    for xp, b, cl in zip(x_pos, bars, clips):
        ax_d.text(xp - 0.16, b.get_height() + 0.02, f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=7.5)
        ax_d2.text(xp + 0.16, p5s[xp] + 0.004, f"{p5s[xp]:.3f}\n(C:{cl:.3f})", ha="center", va="bottom", fontsize=7.0)
    ax_d.set_ylim(min(psnrs) - 0.35, max(psnrs) + 0.45)
    ax_d2.set_ylim(min(p5s) - 0.04, max(p5s) + 0.06)
    ax_d.set_xticks(x_pos)
    ax_d.set_xticklabels(attr_labels, fontsize=8.5, fontweight="bold")
    ax_d.set_ylabel("Y-PSNR (dB) ↑", fontsize=10, fontweight="bold", color="#2980b9")
    ax_d2.set_ylabel("NTIRE P5 ↑", fontsize=10, fontweight="bold", color="#d35400")
    ax_d.set_title("(d) Val24 Geo-Flow vs. Semantic-Attn2 Attribution", fontsize=10.0, fontweight="bold")
    ax_d.grid(True, axis="y", linestyle="--", alpha=0.3)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, fontsize=8.0, frameon=True, bbox_to_anchor=(0.5, 1.01))
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_pareto = rep_dir / "tangent_flow_v2_pareto_193.png"
    plt.savefig(out_pareto, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out_pareto)

    # 2. Visual Comparison on the 5 high-structure Urban100 scenes
    u_root = Path("runs/phase_g_bench/Urban100")
    pairs_u = {k: (hr, lr) for k, hr, lr in pair_files("data/Urban100_RealDeg_Crop512/HR", "data/Urban100_RealDeg_Crop512/LR_x4")}
    pi_pisa = load_pi(u_root / "eval" / "pisa_global_1.0")
    pi_v4 = load_pi(u_root / "eval" / "struct_v4_b05")
    pi_tf1 = load_pi(u_root / "eval" / "tf_b05")
    pi_tf2 = load_pi(u_root / "eval" / best_arm)

    chosen = ["img_018", "img_022", "img_073", "img_003", "img_054"]
    col_specs = [
        ("Ground Truth\n(HR)", "hr", None),
        ("Degraded\nLR (×4)", "lr", None),
        ("PiSA-SR 1.0\n(CVPR'25)", u_root / "outputs" / "pisa_global_1.0", pi_pisa),
        ("StructDiff-v4\n(b0.5)", u_root / "outputs" / "struct_v4_b05", pi_v4),
        ("TangentFlow-v1\n(tf_b05)", u_root / "outputs" / "tf_b05", pi_tf1),
        (f"TangentFlow-v2 (Ours)\n({best_arm})", u_root / "outputs" / best_arm, pi_tf2),
    ]
    fig, axes = plt.subplots(len(chosen), len(col_specs), figsize=(18.5, 14.5), dpi=200)
    for r_idx, key in enumerate(chosen):
        hr_p, lr_p = pairs_u[key]
        hr = np.array(Image.open(hr_p).convert("RGB"))
        x0, y0 = best_patch(hr, patch=256)
        for c_idx, (title, src, pi_dict) in enumerate(col_specs):
            ax = axes[r_idx, c_idx]
            if src == "hr":
                arr = hr
            elif src == "lr":
                arr = np.array(Image.open(lr_p).convert("RGB").resize((512, 512), resample=Image.Resampling.NEAREST))
            else:
                arr = np.array(Image.open(Path(src) / f"{key}.png").convert("RGB"))
            ax.imshow(arr[y0 : y0 + 256, x0 : x0 + 256])
            ax.set_xticks([])
            ax.set_yticks([])
            if r_idx == 0:
                ax.set_title(title, fontsize=9.2, fontweight="bold", pad=6)
            if c_idx == 0:
                ax.set_ylabel(f"urban_{key}", fontsize=8.8, fontweight="bold")
            sub = fmt_sub(pi_dict.get(key, {})) if pi_dict is not None else ""
            if sub:
                ax.set_xlabel(sub, fontsize=6.5, labelpad=3)

    plt.tight_layout()
    out_vis = rep_dir / "tangent_flow_v2_visual_urban5.png"
    plt.savefig(out_vis, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out_vis)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", required=True, choices=["val24", "val24_report", "test_full", "report_and_plot"])
    p.add_argument("--ckpt", default="runs/phase_i_tangent/tangent_flow_v2/last.pth")
    p.add_argument("--arms", nargs="+", default=["tf2_b05", "tf2_b08", "tf2_b10", "tf2_g05_s10"])
    p.add_argument("--best-arm", default="tf2_b05")
    args = p.parse_args()

    if args.mode == "val24":
        device = torch.device("cuda")
        model, gate_cfg = _load_tf2_model(args.ckpt, device)
        infer_dataset(model, gate_cfg, "data/DIV2K_Val24_Crop512/HR", "data/DIV2K_Val24_Crop512/LR_x4", Path("runs/phase_g_bench/Val24"), VAL24_ARMS, device, "Val24")
    elif args.mode == "val24_report":
        run_val24_report()
    elif args.mode == "test_full":
        device = torch.device("cuda")
        model, gate_cfg = _load_tf2_model(args.ckpt, device)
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
