import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from eval_struct_diff_v3_pk16 import (
    compute_ntire_p5,
    load_pi,
    load_rgb,
    masked_psnr,
    rgb_to_y,
    save_png,
)
from ggsr.data.paired_sr import pair_files
from ggsr.losses.decoupled_gan_loss import MultiScaleGeoLoss
from ggsr.models.struct_prior_net import extract_hr_struct_targets


ORACLE_ARMS = [
    ("oracle_ori_lat", "lat"),
    ("oracle_top30_lat", "lat"),
    ("oracle_soft_lat", "lat"),
    ("oracle_soft_dual", "dual_attn"),
]
ATTRIB_ARMS = [
    ("v3_sft_only_b10", "v3", 1.00, "none", True, False),
    ("v3_attn_only_b10", "v3", 1.00, "none", False, True),
    ("v4_sft_only_b05", "v4", 0.50, "dual_attn", True, False),
    ("v4_attn_only_b05", "v4", 0.50, "dual_attn", False, True),
]


def _smooth_and_pool(mask: torch.Tensor, ms_geo: MultiScaleGeoLoss):
    g_pix = mask.float().clamp(0.0, 1.0)
    for _ in range(2):
        g_pix = F.conv2d(F.pad(g_pix, (2, 2, 2, 2), mode="replicate"), ms_geo.smooth1).clamp(0.0, 1.0)
    g_lat = F.avg_pool2d(g_pix, kernel_size=8, stride=8)
    return g_pix, g_lat


def build_oracle_masks(ms_geo: MultiScaleGeoLoss, img_sem: torch.Tensor, hr: torch.Tensor):
    st_sem = extract_hr_struct_targets(ms_geo, img_sem)
    st_hr = extract_hr_struct_targets(ms_geo, hr)
    m_hr = st_hr["m"]

    cos2 = (st_sem["c2"] * st_hr["c2"] + st_sem["s2"] * st_hr["s2"]).clamp(-1.0, 1.0)
    ang_deg = 0.5 * torch.rad2deg(torch.acos(cos2))
    err = (img_sem.float() - hr.float()).abs().mean(dim=1, keepdim=True)

    m_ori = ((m_hr > 0.25) & (ang_deg > 12.0)).float()
    score = m_hr * err
    q70 = torch.quantile(score, 0.70)
    m_top30 = (score >= q70).float()
    m_soft = (m_hr * (err / 0.08 + ang_deg / 25.0)).clamp(0.0, 1.0)

    return {
        "oracle_ori_lat": _smooth_and_pool(m_ori, ms_geo),
        "oracle_top30_lat": _smooth_and_pool(m_top30, ms_geo),
        "oracle_soft_lat": _smooth_and_pool(m_soft, ms_geo),
        "oracle_soft_dual": _smooth_and_pool(m_soft, ms_geo),
    }


def run_infer():
    from ggsr.models.struct_diff_v3 import StructDiffV3

    device = torch.device("cuda")
    diag_root = Path("runs/phase_g_diag")
    gate_cfg = json.loads(Path("runs/phase_f_stage2/gate_cfg_selected.json").read_text())["cfg"]
    sd_v3 = torch.load("runs/phase_f_stage2/struct_diff_v3/last.pth", map_location="cpu", weights_only=True)["ema"]
    sd_v4 = torch.load("runs/phase_f_stage2/struct_diff_v4/last.pth", map_location="cpu", weights_only=True)["ema"]

    model = StructDiffV3(
        prior_ckpt="runs/phase_f_stage1/struct_prior_v2/last.pth",
        base_dtype=torch.bfloat16,
        attn_rank=96,
    ).to(device).eval()

    sets = [
        ("PK16", "data/PK16/HR", "data/PK16/LR_x4"),
        ("Val24", "data/DIV2K_Val24_Crop512/HR", "data/DIV2K_Val24_Crop512/LR_x4"),
    ]
    for sname, hr_dir, lr_dir in sets:
        pairs = pair_files(hr_dir, lr_dir)
        model.load_trainable_state_dict(sd_v3)
        model.to(device).eval()

        oracle_cov = {arm: [] for arm, _ in ORACLE_ARMS}
        bases_pk = {}
        ups_pk = {}
        with torch.no_grad():
            for key, hr_path, lr_path in pairs:
                with Image.open(lr_path) as im:
                    up_pil = im.convert("RGB").resize((512, 512), resample=Image.Resampling.LANCZOS)
                x_up = torch.from_numpy((np.array(up_pil, dtype=np.float32) / 255.0).transpose(2, 0, 1).copy())[None].to(device)
                hr = load_rgb(hr_path).to(device)
                base = model.extract_base(x_up)
                if sname == "PK16":
                    bases_pk[key] = {k: v.cpu() for k, v in base.items()}
                    ups_pk[key] = x_up.cpu()

                omasks = build_oracle_masks(model.ms_geo, base["img_sem_base"], hr)
                for arm, gmode in ORACLE_ARMS:
                    gp, gl = omasks[arm]
                    base["g_pix"], base["g_lat"] = gp, gl
                    oracle_cov[arm].append((key, float(gp.mean())))
                    out = model.forward_from_base(base, x_up, gamma=1.0, beta=1.0, use_ckpt=False, gate_mode=gmode)
                    save_png(out["sr"], diag_root / sname / "outputs" / arm / f"{key}.png")

            for arm, _ in ORACLE_ARMS:
                rows = oracle_cov[arm]
                if sname == "PK16":
                    u_m = np.mean([v for k, v in rows if k.startswith("urban_")])
                    d_m = np.mean([v for k, v in rows if k.startswith("drealsr_")])
                    print(f"[PK16 {arm}] mean G_oracle: Urban8={u_m:.3f} | DRealSR8={d_m:.3f}", flush=True)
                else:
                    print(f"[Val24 {arm}] mean G_oracle={np.mean([v for _, v in rows]):.3f}", flush=True)

            # Component attribution on PK16 (SFT-only vs Attn2-only)
            if sname == "PK16":
                for arm, ver, b_val, gmode, use_sft, use_attn in ATTRIB_ARMS:
                    model.load_trainable_state_dict(sd_v3 if ver == "v3" else sd_v4)
                    model.to(device).eval()
                    for key, _, _ in pairs:
                        bg = {k: v.to(device) for k, v in bases_pk[key].items()}
                        if gmode == "dual_attn":
                            bg["g_pix"], bg["g_lat"] = model.compute_gate(bg, gate_cfg)
                        out = model.forward_from_base(
                            bg,
                            ups_pk[key].to(device),
                            gamma=1.0,
                            beta=b_val,
                            use_ckpt=False,
                            gate_mode=gmode,
                            use_sft=use_sft,
                            use_attn=use_attn,
                        )
                        save_png(out["sr"], diag_root / "PK16" / "outputs" / arm / f"{key}.png")
                    print(f"[PK16 {arm}] saved {len(pairs)} imgs (sft={use_sft}, attn={use_attn})", flush=True)


def eval_subset(pairs, out_root: Path, eval_root: Path, arms: list[str], ms_geo: MultiScaleGeoLoss, device: torch.device):
    masks, hr_y_map = {}, {}
    for key, hr_path, _ in pairs:
        hr = load_rgb(hr_path).to(device)
        m_hr, _, _ = ms_geo.extract_hr_geometry_field(hr)
        masks[key] = (m_hr >= torch.quantile(m_hr, 0.75)).cpu()
        hr_y_map[key] = rgb_to_y(hr).cpu()

    metrics = [
        "y_psnr", "geo25_psnr", "lpips", "dists",
        "musiq", "clipiqa", "niqe", "orientation_mae", "ntire_p5",
    ]
    res = {}
    for arm, sr_base, ev_base in arms:
        pi = load_pi(ev_base / arm)
        if not pi:
            print(f"[WARN] Missing {ev_base / arm}")
            continue
        rows = {}
        for key, _, _ in pairs:
            sr = load_rgb(sr_base / arm / f"{key}.png")
            row = dict(pi[key])
            row["geo25_psnr"] = masked_psnr(rgb_to_y(sr), hr_y_map[key], masks[key])
            row["ntire_p5"] = compute_ntire_p5(row)
            rows[key] = row
        res[arm] = rows
    return res, metrics


def print_block(title: str, arm_names: list[str], rows_dict: dict, pred_fn, metrics: list[str]):
    print(f"=== {title} ===")
    hdr = f"{'Arm':<20} | {'PSNR':>6} | {'Geo25':>6} | {'LPIPS':>6} | {'DISTS':>6} | {'MUSIQ':>5} | {'CLIP':>5} | {'NIQE':>5} | {'Ori°':>5} | {'P5':>5}"
    print(hdr)
    print("-" * len(hdr))
    out = {}
    for arm in arm_names:
        if arm not in rows_dict:
            continue
        sub = [v for k, v in rows_dict[arm].items() if pred_fn(k)]
        d = {m: float(np.nanmean([r.get(m, np.nan) for r in sub])) for m in metrics}
        out[arm] = d
        print(
            f"{arm:<20} | {d['y_psnr']:6.3f} | {d['geo25_psnr']:6.3f} | {d['lpips']:6.4f} | "
            f"{d['dists']:6.4f} | {d['musiq']:5.2f} | {d['clipiqa']:5.3f} | {d['niqe']:5.3f} | "
            f"{d['orientation_mae']:5.2f} | {d['ntire_p5']:5.3f}"
        )
    print()
    return out


def run_report():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ms_geo = MultiScaleGeoLoss().to(device)
    pk_root = Path("runs/phase_d_pk")
    diag_root = Path("runs/phase_g_diag")
    bench_root = Path("runs/phase_g_bench")

    pk_pairs = pair_files("data/PK16/HR", "data/PK16/LR_x4")
    pk_arm_specs = [
        ("pisa_global_1.0", pk_root / "outputs", pk_root / "eval"),
        ("rect_nogeo_g10_b10", pk_root / "outputs", pk_root / "eval"),
        ("struct_v3_g10_b10", pk_root / "outputs", pk_root / "eval"),
        ("v3_gdual_g10_b10", pk_root / "outputs", pk_root / "eval"),
        ("gs_me25d3_b10", pk_root / "outputs", pk_root / "eval"),
        ("struct_v4_g10_b05", pk_root / "outputs", pk_root / "eval"),
    ] + [
        (a, diag_root / "PK16" / "outputs", diag_root / "PK16" / "eval")
        for a, _ in ORACLE_ARMS
    ] + [
        (a, diag_root / "PK16" / "outputs", diag_root / "PK16" / "eval")
        for a, *_ in ATTRIB_ARMS
    ]
    pk_rows, metrics = eval_subset(pk_pairs, pk_root / "outputs", pk_root / "eval", pk_arm_specs, ms_geo, device)

    oracle_list = ["pisa_global_1.0", "struct_v3_g10_b10", "gs_me25d3_b10", "oracle_ori_lat", "oracle_top30_lat", "oracle_soft_lat", "oracle_soft_dual"]
    pk_summary = {}
    for sname, pred in (("PK16 All-16", lambda k: True), ("PK16 Urban8", lambda k: k.startswith("urban_")), ("PK16 DRealSR8", lambda k: k.startswith("drealsr_"))):
        pk_summary[sname] = print_block(f"{sname}: Oracle Error Gate Upper Bound", oracle_list, pk_rows, pred, metrics)

    attrib_list = ["pisa_global_1.0", "struct_v3_g10_b10", "v3_sft_only_b10", "v3_attn_only_b10", "struct_v4_g10_b05", "v4_sft_only_b05", "v4_attn_only_b05"]
    pk_attrib = print_block("PK16 All-16: SFT vs Attn2 Component Attribution", attrib_list, pk_rows, lambda k: True, metrics)

    val_pairs = pair_files("data/DIV2K_Val24_Crop512/HR", "data/DIV2K_Val24_Crop512/LR_x4")
    val_arm_specs = [
        ("pisa_global_1.0", bench_root / "Val24" / "outputs", bench_root / "Val24" / "eval"),
        ("nogeo_b10", bench_root / "Val24" / "outputs", bench_root / "Val24" / "eval"),
        ("struct_v3_b10", bench_root / "Val24" / "outputs", bench_root / "Val24" / "eval"),
        ("struct_v4_b05", bench_root / "Val24" / "outputs", bench_root / "Val24" / "eval"),
    ] + [
        (a, diag_root / "Val24" / "outputs", diag_root / "Val24" / "eval")
        for a, _ in ORACLE_ARMS
    ]
    val_rows, _ = eval_subset(val_pairs, diag_root / "Val24" / "outputs", diag_root / "Val24" / "eval", val_arm_specs, ms_geo, device)
    val_list = ["pisa_global_1.0", "nogeo_b10", "struct_v3_b10", "struct_v4_b05", "oracle_ori_lat", "oracle_top30_lat", "oracle_soft_lat", "oracle_soft_dual"]
    val_summary = print_block("Val24 (Leak-Free Validation): Oracle Error Gate Upper Bound", val_list, val_rows, lambda k: True, metrics)

    rep_dir = Path("reports/phase_g_bench")
    rep_dir.mkdir(parents=True, exist_ok=True)
    full_sum = json.loads((rep_dir / "full_benchmark_summary.json").read_text())
    (rep_dir / "step2_diag_summary.json").write_text(json.dumps({"pk_oracle": pk_summary, "pk_attrib": pk_attrib, "val_oracle": val_summary}, indent=2))

    # Plot 2x2 summary figure
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10.0), dpi=200)

    # Top-left: Combined193 MUSIQ vs Y-PSNR
    ax = axes[0, 0]
    c193 = full_sum["Combined193"]
    plot_pts = [
        ("pisa_global_1.0", "o", "#1f77b4", "PiSA-SR 1.0"),
        ("nogeo_b05", "s", "#7f8c8d", "NoGeo b0.5/1.0"),
        ("nogeo_b10", "s", "#7f8c8d", None),
        ("struct_v3_b05", "^", "#ff7f0e", "StructDiff-v3 b0.5/1.0"),
        ("struct_v3_b10", "^", "#ff7f0e", None),
        ("struct_v4_b05", "*", "#d62728", "StructDiff-v4 b0.5/1.0"),
        ("struct_v4_b10", "*", "#d62728", None),
    ]
    for arm, mk, col, lbl in plot_pts:
        if arm not in c193:
            continue
        ax.scatter([c193[arm]["y_psnr"]], [c193[arm]["musiq"]], marker=mk, s=140 if mk == "*" else 80, color=col, edgecolors="k", lw=0.7, label=lbl, zorder=5)
        ax.annotate(arm.replace("struct_", "").replace("_global_", " "), (c193[arm]["y_psnr"], c193[arm]["musiq"]), xytext=(4, 4), textcoords="offset points", fontsize=7.5)
    for seq, ls, col in ((["nogeo_b05", "nogeo_b10"], "--", "#7f8c8d"), (["struct_v3_b05", "struct_v3_b10"], ":", "#ff7f0e"), (["struct_v4_b05", "struct_v4_b10"], "-", "#d62728")):
        ax.plot([c193[a]["y_psnr"] for a in seq], [c193[a]["musiq"] for a in seq], ls=ls, color=col, lw=1.8, zorder=4)
    ax.set_title("Combined-193 (DRealSR93 + Urban100): MUSIQ vs Y-PSNR", fontweight="bold")
    ax.set_xlabel("Y-PSNR (dB) ↑")
    ax.set_ylabel("MUSIQ ↑")
    ax.grid(True, ls="--", alpha=0.35)
    ax.legend(fontsize=7.5, loc="best")

    # Top-right: Full-set NTIRE-P5 grouped bar (DRealSR93, Urban100, Combined193, Val24)
    ax = axes[0, 1]
    b_names = ["DRealSR93", "Urban100", "Combined193", "Val24"]
    bar_arms = [("pisa_global_1.0", "#1f77b4", "PiSA-SR 1.0"), ("nogeo_b05", "#7f8c8d", "NoGeo b0.5"), ("struct_v3_b05", "#ff7f0e", "v3 b0.5"), ("struct_v4_b05", "#d62728", "v4 b0.5")]
    xs = np.arange(len(b_names))
    w = 0.19
    for idx, (arm, col, lbl) in enumerate(bar_arms):
        vals = [full_sum[b][arm]["ntire_p5"] for b in b_names]
        ax.bar(xs + (idx - 1.5) * w, vals, width=w, color=col, edgecolor="k", lw=0.5, label=lbl)
    ax.set_xticks(xs)
    ax.set_xticklabels(b_names, fontweight="bold")
    ax.set_ylim(2.95, max(full_sum[b][a]["ntire_p5"] for b in b_names for a, _, _ in bar_arms) + 0.06)
    ax.set_ylabel("NTIRE-P5 ↑")
    ax.set_title("Held-Out Full Benchmarks: Perceptual-5 Comparison", fontweight="bold")
    ax.grid(True, axis="y", ls="--", alpha=0.35)
    ax.legend(fontsize=7.5, loc="best")

    # Bottom-left: Oracle Error Gate Upper Bound (PK16 DRealSR8 & Val24: Y-PSNR vs NIQE)
    ax = axes[1, 0]
    o_pts = [
        ("pisa_global_1.0", "o", "#1f77b4", "PiSA-SR 1.0"),
        ("struct_v3_g10_b10", "^", "#ff7f0e", "v3 Ungated b1.0"),
        ("gs_me25d3_b10", "s", "#8c564b", "Heuristic Gate me25d3"),
        ("oracle_ori_lat", "D", "#2ca02c", "Oracle Ori>12° (lat)"),
        ("oracle_top30_lat", "P", "#9467bd", "Oracle Top30 Err (lat)"),
        ("oracle_soft_lat", "*", "#d62728", "Oracle Soft (lat)"),
        ("oracle_soft_dual", "*", "#17becf", "Oracle Soft (dual_attn)"),
    ]
    pk_dr = pk_summary["PK16 DRealSR8"]
    for arm, mk, col, lbl in o_pts:
        if arm not in pk_dr:
            continue
        ax.scatter([pk_dr[arm]["y_psnr"]], [pk_dr[arm]["niqe"]], marker=mk, s=140 if mk == "*" else 80, color=col, edgecolors="k", lw=0.7, label=lbl, zorder=5)
    ax.invert_yaxis()
    ax.set_title("Step-2 Diagnostic (PK16 DRealSR8): Oracle Gate NIQE ↓ vs PSNR ↑", fontweight="bold")
    ax.set_xlabel("Y-PSNR (dB) ↑")
    ax.set_ylabel("NIQE ↓ (Higher on plot = Better)")
    ax.grid(True, ls="--", alpha=0.35)
    ax.legend(fontsize=7.0, loc="best")

    # Bottom-right: SFT vs Attn2 Component Attribution on PK16 All-16
    ax = axes[1, 1]
    base_pisa = pk_attrib["pisa_global_1.0"]
    attr_items = [
        ("v3 Full", "struct_v3_g10_b10"),
        ("v3 SFT-Only", "v3_sft_only_b10"),
        ("v3 Attn-Only", "v3_attn_only_b10"),
        ("v4 Full", "struct_v4_g10_b05"),
        ("v4 SFT-Only", "v4_sft_only_b05"),
        ("v4 Attn-Only", "v4_attn_only_b05"),
    ]
    labels = [x[0] for x in attr_items]
    dpsnr = [pk_attrib[k]["y_psnr"] - base_pisa["y_psnr"] for _, k in attr_items]
    dp5 = [(pk_attrib[k]["ntire_p5"] - base_pisa["ntire_p5"]) * 10.0 for _, k in attr_items]
    xa = np.arange(len(labels))
    ax.bar(xa - 0.18, dpsnr, width=0.35, color="#3498db", edgecolor="k", lw=0.5, label="ΔY-PSNR (dB)")
    ax.bar(xa + 0.18, dp5, width=0.35, color="#e74c3c", edgecolor="k", lw=0.5, label="ΔNTIRE-P5 × 10")
    ax.axhline(0.0, color="k", lw=0.8)
    ax.set_xticks(xa)
    ax.set_xticklabels(labels, rotation=20, fontsize=8.5, fontweight="bold")
    ax.set_title("Component Attribution vs PiSA-SR 1.0 (PK16 All-16)", fontweight="bold")
    ax.grid(True, axis="y", ls="--", alpha=0.35)
    ax.legend(fontsize=7.5, loc="best")

    plt.tight_layout()
    fig_path = rep_dir / "step1_step2_diagnostics.png"
    plt.savefig(fig_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("Saved", fig_path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", required=True, choices=["infer", "report"])
    args = p.parse_args()
    if args.mode == "infer":
        run_infer()
    else:
        run_report()


if __name__ == "__main__":
    main()
