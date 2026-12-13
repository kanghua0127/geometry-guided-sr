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


def run_infer(
    ckpt_path: str,
    arm_specs: list[tuple[str, float, float, str]],
    save_gates: bool = True,
    gate_cfg: dict | None = None,
):
    from ggsr.models.struct_diff_v3 import StructDiffV3

    device = torch.device("cuda")
    out_root = Path("runs/phase_d_pk")
    map_dir = out_root / "struct_maps"
    map_dir.mkdir(parents=True, exist_ok=True)
    pairs = pair_files("data/PK16/HR", "data/PK16/LR_x4")

    model = StructDiffV3(
        prior_ckpt="runs/phase_f_stage1/struct_prior_v2/last.pth",
        base_dtype=torch.bfloat16,
        attn_rank=96,
    ).to(device)
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model.load_trainable_state_dict(sd["ema"])
    model.to(device).eval()

    bases, ups = {}, {}
    g_means_urban, g_means_dslr = [], []
    with torch.no_grad():
        for key, _, lr_path in pairs:
            with Image.open(lr_path) as im:
                up_pil = im.convert("RGB").resize((512, 512), resample=Image.Resampling.LANCZOS)
            x_up = torch.from_numpy((np.array(up_pil, dtype=np.float32) / 255.0).transpose(2, 0, 1).copy())[None].to(device)
            base = model.extract_base(x_up)
            if gate_cfg is not None:
                base["g_pix"], base["g_lat"] = model.compute_gate(base, gate_cfg)
            gm = float(base["g_pix"].mean())
            if key.startswith("urban_"):
                g_means_urban.append(gm)
            else:
                g_means_dslr.append(gm)
            if save_gates:
                g_u8 = (base["g_pix"][0, 0].clamp(0.0, 1.0).cpu().numpy() * 255.0).round().astype(np.uint8)
                Image.fromarray(g_u8).save(map_dir / f"{key}_gate.png")
            bases[key] = {k: v.cpu() for k, v in base.items()}
            ups[key] = x_up.cpu()
    print(f"[Gate stats] Urban8 mean g_pix={np.mean(g_means_urban):.3f} | DRealSR8 mean g_pix={np.mean(g_means_dslr):.3f}")

    with torch.no_grad():
        for arm, g_val, b_val, gmode in arm_specs:
            dz_list = []
            for key, _, _ in pairs:
                base_gpu = {k: v.to(device) for k, v in bases[key].items()}
                x_up_gpu = ups[key].to(device)
                out = model.forward_from_base(
                    base_gpu, x_up_gpu, gamma=g_val, beta=b_val, use_ckpt=False, gate_mode=gmode
                )
                save_png(out["sr"], out_root / "outputs" / arm / f"{key}.png")
                dz_list.append(float((out["z_out"] - out["z_pisa"]).abs().mean()))
            print(f"[{arm}] ({gmode}) saved 16 imgs | |dz|={np.mean(dz_list):.4f}")


def collect_summary(all_arms: list[str]):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pk_root = Path("runs/phase_d_pk")
    pairs = pair_files("data/PK16/HR", "data/PK16/LR_x4")
    ms_geo = MultiScaleGeoLoss().to(device)

    masks, hr_y_map = {}, {}
    for key, hr_path, _ in pairs:
        hr = load_rgb(hr_path).to(device)
        m_hr, _, _ = ms_geo.extract_hr_geometry_field(hr)
        masks[key] = (m_hr >= torch.quantile(m_hr, 0.75)).cpu()
        hr_y_map[key] = rgb_to_y(hr).cpu()

    subsets = {
        "All-16": lambda k: True,
        "Urban8": lambda k: k.startswith("urban_"),
        "DRealSR8": lambda k: k.startswith("drealsr_"),
    }
    metrics = [
        "y_psnr", "geo25_psnr", "lpips", "dists",
        "musiq", "clipiqa", "niqe", "orientation_mae", "ntire_p5",
    ]
    pi_cache, summary = {}, {}
    for arm in all_arms:
        pi = load_pi(pk_root / "eval" / arm)
        if not pi:
            print(f"[WARN] Missing eval for {arm}")
            continue
        pi_cache[arm] = pi
        per_key = {}
        for key, _, _ in pairs:
            sr = load_rgb(pk_root / "outputs" / arm / f"{key}.png")
            row = dict(pi[key])
            row["geo25_psnr"] = masked_psnr(rgb_to_y(sr), hr_y_map[key], masks[key])
            row["ntire_p5"] = compute_ntire_p5(row)
            per_key[key] = row
        summary[arm] = {
            sname: {m: float(np.nanmean([v[m] for k, v in per_key.items() if pred(k)])) for m in metrics}
            for sname, pred in subsets.items()
        }
    return summary, pi_cache


def print_tables(summary: dict, arms: list[str], title_tag: str):
    for sname in ("All-16", "Urban8", "DRealSR8"):
        print(f"=== {sname} ({title_tag}) ===")
        hdr = f"{'Arm':<22} | {'PSNR':>6} | {'Geo25':>6} | {'LPIPS':>6} | {'DISTS':>6} | {'MUSIQ':>5} | {'CLIP':>5} | {'NIQE':>5} | {'Ori°':>5} | {'P5':>5}"
        print(hdr)
        print("-" * len(hdr))
        for arm in arms:
            if arm not in summary:
                continue
            d = summary[arm][sname]
            print(
                f"{arm:<22} | {d['y_psnr']:6.3f} | {d['geo25_psnr']:6.3f} | {d['lpips']:6.4f} | "
                f"{d['dists']:6.4f} | {d['musiq']:5.2f} | {d['clipiqa']:5.3f} | {d['niqe']:5.3f} | "
                f"{d['orientation_mae']:5.2f} | {d['ntire_p5']:5.3f}"
            )
        print()


def run_step1_report():
    arms = [
        "pisa_global_1.0",
        "rect_nogeo_g10_b05",
        "rect_nogeo_g10_b10",
        "struct_v3_g10_b05",
        "struct_v3_g10_b10",
        "v3_glat_g10_b05",
        "v3_glat_g10_b10",
        "v3_gdual_g10_b05",
        "v3_gdual_g10_b10",
    ]
    summary, _ = collect_summary(arms)
    print_tables(summary, arms, "Step-1 Zero-Training Spatial Gate Ablation")
    for b_suf in ("b05", "b10"):
        u = summary[f"struct_v3_g10_{b_suf}"]["DRealSR8"]
        dl = summary[f"v3_glat_g10_{b_suf}"]["DRealSR8"]
        dd = summary[f"v3_gdual_g10_{b_suf}"]["DRealSR8"]
        print(
            f"[Step-1 DRealSR8 NIQE check ({b_suf})] ungated_v3={u['niqe']:.3f} -> "
            f"glat={dl['niqe']:.3f} ({dl['niqe']-u['niqe']:+.3f}) | "
            f"gdual={dd['niqe']:.3f} ({dd['niqe']-u['niqe']:+.3f})"
        )


def run_plot_v4():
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
    v3_arms = ["struct_v3_g10_b05", "struct_v3_g10_b08", "struct_v3_g10_b10", "struct_v3_g10_b13"]
    step1_arms = ["v3_gdual_g10_b10", "gs_me25d3_b10"]
    v4_g10_arms = ["struct_v4_g10_b05", "struct_v4_g10_b08", "struct_v4_g10_b10", "struct_v4_g10_b13"]
    v4_all_arms = v4_g10_arms + ["struct_v4_g084_b10"]
    all_arms = [a for a, _ in global_arms] + nogeo_arms + v3_arms + step1_arms + v4_all_arms

    summary, pi_cache = collect_summary(all_arms)
    rep_dir = Path("reports/phase_f_stage2")
    rep_dir.mkdir(parents=True, exist_ok=True)
    (rep_dir / "pk16_struct_diff_v4_summary.json").write_text(json.dumps(summary, indent=2))
    print_tables(summary, all_arms, "PiSA-SR vs NoGeo vs v3 vs v3+Gate vs StructDiff-v4 Ours")

    print("=== Direct Deltas: StructDiff-v4 vs NoGeo ===")
    for sa, na in (
        ("struct_v4_g10_b05", "rect_nogeo_g10_b05"),
        ("struct_v4_g10_b08", "rect_nogeo_g10_b10"),
        ("struct_v4_g10_b10", "rect_nogeo_g10_b10"),
    ):
        if sa in summary and na in summary:
            for sname in ("All-16", "Urban8", "DRealSR8"):
                ds, dn = summary[sa][sname], summary[na][sname]
                print(
                    f"[{sname:<8}] {sa} vs {na}: "
                    f"dPSNR={ds['y_psnr']-dn['y_psnr']:+.3f} | dGeo25={ds['geo25_psnr']-dn['geo25_psnr']:+.3f} | "
                    f"dLPIPS={ds['lpips']-dn['lpips']:+.4f} | dMUSIQ={ds['musiq']-dn['musiq']:+.2f} | "
                    f"dCLIP={ds['clipiqa']-dn['clipiqa']:+.3f} | dNIQE={ds['niqe']-dn['niqe']:+.3f} | "
                    f"dOri={ds['orientation_mae']-dn['orientation_mae']:+.2f}° | dP5={ds['ntire_p5']-dn['ntire_p5']:+.3f}"
                )

    print("=== Direct Deltas: StructDiff-v4 vs Official PiSA-SR Global (1.0) ===")
    for sa in v4_all_arms:
        if sa in summary and "pisa_global_1.0" in summary:
            for sname in ("All-16", "Urban8", "DRealSR8"):
                ds, dg = summary[sa][sname], summary["pisa_global_1.0"][sname]
                print(
                    f"[{sname:<8}] {sa} vs pisa_1.0: "
                    f"dPSNR={ds['y_psnr']-dg['y_psnr']:+.3f} | dGeo25={ds['geo25_psnr']-dg['geo25_psnr']:+.3f} | "
                    f"dLPIPS={ds['lpips']-dg['lpips']:+.4f} | dMUSIQ={ds['musiq']-dg['musiq']:+.2f} | "
                    f"dCLIP={ds['clipiqa']-dg['clipiqa']:+.3f} | dNIQE={ds['niqe']-dg['niqe']:+.3f} | "
                    f"dOri={ds['orientation_mae']-dg['orientation_mae']:+.2f}° | dP5={ds['ntire_p5']-dg['ntire_p5']:+.3f}"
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
        "struct_v3_g10_b05": ("^", "#ff7f0e", "StructDiff-v3 Ungated"),
        "struct_v3_g10_b08": ("^", "#ff7f0e", None),
        "struct_v3_g10_b10": ("^", "#ff7f0e", None),
        "struct_v3_g10_b13": ("^", "#ff7f0e", None),
        "v3_gdual_g10_b10": ("s", "#8c564b", "v3 + Gate (Step 1: m22 / me25d3)"),
        "gs_me25d3_b10": ("s", "#8c564b", None),
        "struct_v4_g10_b05": ("*", "#d62728", "StructDiff-v4 (g1.0, b0.5)"),
        "struct_v4_g10_b08": ("*", "#e377c2", "StructDiff-v4 (g1.0, b0.8)"),
        "struct_v4_g10_b10": ("*", "#9467bd", "StructDiff-v4 (g1.0, b1.0)"),
        "struct_v4_g10_b13": ("*", "#2ca02c", "StructDiff-v4 (g1.0, b1.3)"),
        "struct_v4_g084_b10": ("D", "#17becf", "StructDiff-v4 (g0.84, b1.0)"),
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
                (nogeo_arms, "--", "#7f8c8d", 1.5),
                (v3_arms, ":", "#ff7f0e", 1.6),
                (step1_arms, "-.", "#8c564b", 1.5),
                (v4_g10_arms, "-", "#d62728", 2.4),
            ):
                xs = [summary[a][sname][xk] for a in arm_seq if a in summary]
                ys = [summary[a][sname][yk] for a in arm_seq if a in summary]
                if len(xs) >= 2:
                    ax.plot(xs, ys, ls, color=col, lw=lw, alpha=0.90, zorder=4)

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
                ax.legend(fontsize=6.4, loc="best", framealpha=0.9)

    plt.tight_layout()
    out_pareto = rep_dir / "struct_diff_v4_pareto_pk16.png"
    plt.savefig(out_pareto, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out_pareto)

    # 2. Visual comparison on 5 hard failure scenes
    chosen = ["urban_img_092", "urban_img_061", "urban_img_044", "drealsr_Canon_40", "drealsr_P1140122"]
    col_specs = [
        ("Degraded LR", "lr", None),
        ("Spatial Struct Gate\nG(x, y) me25d3", "gate", None),
        ("PiSA-SR Global\n(CVPR'25)", "pisa_global_1.0", pi_cache.get("pisa_global_1.0", {})),
        ("NoGeo Baseline\n(b1.0)", "rect_nogeo_g10_b10", pi_cache.get("rect_nogeo_g10_b10", {})),
        ("v3 + Gate me25d3\n(Step 1, b1.0)", "gs_me25d3_b10", pi_cache.get("gs_me25d3_b10", {})),
        ("StructDiff-v4 (Ours)\n(b1.0)", "struct_v4_g10_b10", pi_cache.get("struct_v4_g10_b10", {})),
        ("Ground Truth\n(HR)", "hr", None),
    ]
    pk_root = Path("runs/phase_d_pk")
    fig, axes = plt.subplots(len(chosen), len(col_specs), figsize=(20.5, 14.2), dpi=200)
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
            elif kind == "gate":
                arr = np.array(Image.open(pk_root / "struct_maps" / f"{key}_gate_me25d3.png").convert("RGB"))
            else:
                arr = np.array(Image.open(pk_root / "outputs" / kind / f"{key}.png").convert("RGB"))
            patch = arr[y0 : y0 + 256, x0 : x0 + 256]
            if kind == "gate":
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
                ax.set_xlabel(sub, fontsize=6.4, labelpad=3)

    plt.tight_layout()
    out_vis = rep_dir / "struct_diff_v4_visual_pk16.png"
    plt.savefig(out_vis, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out_vis)


GATE_SWEEP_CFGS = [
    ("m22", {"kind": "m", "thr": 0.22, "width": 0.45, "dil": 0}),
    ("m45", {"kind": "m", "thr": 0.45, "width": 0.30, "dil": 0}),
    ("me10d2", {"kind": "me", "thr": 0.10, "width": 0.25, "dil": 2}),
    ("me18d2", {"kind": "me", "thr": 0.18, "width": 0.25, "dil": 2}),
    ("me25d3", {"kind": "me", "thr": 0.25, "width": 0.30, "dil": 3}),
]


def run_gate_sweep_infer():
    from ggsr.models.struct_diff_v3 import StructDiffV3

    device = torch.device("cuda")
    out_root = Path("runs/phase_d_pk")
    map_dir = out_root / "struct_maps"
    map_dir.mkdir(parents=True, exist_ok=True)
    pairs = pair_files("data/PK16/HR", "data/PK16/LR_x4")

    model = StructDiffV3(
        prior_ckpt="runs/phase_f_stage1/struct_prior_v2/last.pth",
        base_dtype=torch.bfloat16,
        attn_rank=96,
    ).to(device)
    sd = torch.load("runs/phase_f_stage2/struct_diff_v3/last.pth", map_location="cpu", weights_only=True)
    model.load_trainable_state_dict(sd["ema"])
    model.to(device).eval()

    bases, ups = {}, {}
    with torch.no_grad():
        for key, _, lr_path in pairs:
            with Image.open(lr_path) as im:
                up_pil = im.convert("RGB").resize((512, 512), resample=Image.Resampling.LANCZOS)
            x_up = torch.from_numpy((np.array(up_pil, dtype=np.float32) / 255.0).transpose(2, 0, 1).copy())[None].to(device)
            bases[key] = {k: v.cpu() for k, v in model.extract_base(x_up).items()}
            ups[key] = x_up.cpu()

    with torch.no_grad():
        for tag, cfg in GATE_SWEEP_CFGS:
            arm = f"gs_{tag}_b10"
            gu, gd = [], []
            for key, _, _ in pairs:
                base_gpu = {k: v.to(device) for k, v in bases[key].items()}
                g_pix, g_lat = model.compute_gate(base_gpu, cfg)
                base_gpu["g_pix"], base_gpu["g_lat"] = g_pix, g_lat
                (gu if key.startswith("urban_") else gd).append(float(g_pix.mean()))
                g_u8 = (g_pix[0, 0].clamp(0.0, 1.0).cpu().numpy() * 255.0).round().astype(np.uint8)
                Image.fromarray(g_u8).save(map_dir / f"{key}_gate_{tag}.png")
                out = model.forward_from_base(
                    base_gpu, ups[key].to(device), gamma=1.0, beta=1.0, use_ckpt=False, gate_mode="dual_attn"
                )
                save_png(out["sr"], out_root / "outputs" / arm / f"{key}.png")
            print(f"[{arm}] cfg={cfg} | mean g_pix Urban8={np.mean(gu):.3f} DRealSR8={np.mean(gd):.3f}", flush=True)


def run_gate_sweep_report():
    sweep_arms = [f"gs_{tag}_b10" for tag, _ in GATE_SWEEP_CFGS]
    arms = ["pisa_global_1.0", "rect_nogeo_g10_b10", "struct_v3_g10_b10", "v3_gdual_g10_b10"] + sweep_arms
    summary, _ = collect_summary(arms)
    print_tables(summary, arms, "Gate Calibration Sweep (zero training, b1.0, dual_attn)")

    candidates = []
    for tag, cfg in GATE_SWEEP_CFGS:
        arm = f"gs_{tag}_b10"
        if arm not in summary:
            continue
        s = summary[arm]
        candidates.append((tag, cfg, s))
    ok = [c for c in candidates if c[2]["DRealSR8"]["niqe"] <= 9.0 and c[2]["Urban8"]["ntire_p5"] >= 3.12]
    if ok:
        best = max(ok, key=lambda c: c[2]["All-16"]["ntire_p5"])
        rule = "max All-16 P5 s.t. DRealSR8 NIQE<=9.0 & Urban8 P5>=3.12"
    else:
        pool = [c for c in candidates if c[2]["All-16"]["y_psnr"] >= 21.5] or candidates
        best = min(pool, key=lambda c: c[2]["DRealSR8"]["niqe"])
        rule = "fallback: min DRealSR8 NIQE s.t. All-16 PSNR>=21.5"
    sel = {"tag": best[0], "cfg": best[1], "rule": rule, "metrics": best[2]}
    out_p = Path("runs/phase_f_stage2/gate_cfg_selected.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(sel, indent=2))
    print(f"[Gate selected] tag={best[0]} cfg={best[1]} rule={rule}")
    print(
        f"  All-16 P5={best[2]['All-16']['ntire_p5']:.3f} PSNR={best[2]['All-16']['y_psnr']:.3f} | "
        f"Urban8 P5={best[2]['Urban8']['ntire_p5']:.3f} | DRealSR8 NIQE={best[2]['DRealSR8']['niqe']:.3f}"
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--mode",
        required=True,
        choices=["step1_infer", "step1_report", "gate_sweep_infer", "gate_sweep_report", "infer_v4", "plot_v4"],
    )
    p.add_argument("--ckpt", default="runs/phase_f_stage2/struct_diff_v4/last.pth")
    args = p.parse_args()
    if args.mode == "gate_sweep_infer":
        run_gate_sweep_infer()
        return
    if args.mode == "gate_sweep_report":
        run_gate_sweep_report()
        return
    if args.mode == "step1_infer":
        run_infer(
            "runs/phase_f_stage2/struct_diff_v3/last.pth",
            [
                ("v3_glat_g10_b05", 1.00, 0.50, "lat"),
                ("v3_glat_g10_b10", 1.00, 1.00, "lat"),
                ("v3_gdual_g10_b05", 1.00, 0.50, "dual"),
                ("v3_gdual_g10_b10", 1.00, 1.00, "dual"),
            ],
            save_gates=True,
        )
    elif args.mode == "step1_report":
        run_step1_report()
    elif args.mode == "infer_v4":
        gate_cfg = json.loads(Path("runs/phase_f_stage2/gate_cfg_selected.json").read_text())["cfg"]
        print(f"[infer_v4] gate cfg = {gate_cfg}, gate_mode = dual_attn")
        run_infer(
            args.ckpt,
            [
                ("struct_v4_g10_b05", 1.00, 0.50, "dual_attn"),
                ("struct_v4_g10_b08", 1.00, 0.80, "dual_attn"),
                ("struct_v4_g10_b10", 1.00, 1.00, "dual_attn"),
                ("struct_v4_g10_b13", 1.00, 1.30, "dual_attn"),
                ("struct_v4_g084_b10", 0.84, 1.00, "dual_attn"),
            ],
            save_gates=False,
            gate_cfg=gate_cfg,
        )
    else:
        run_plot_v4()


if __name__ == "__main__":
    main()
