import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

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


BENCHMARKS = [
    ("DRealSR93", "data/DRealSR_Crop512/HR", "data/DRealSR_Crop512/LR_x4"),
    ("Urban100", "data/Urban100_RealDeg_Crop512/HR", "data/Urban100_RealDeg_Crop512/LR_x4"),
    ("Val24", "data/DIV2K_Val24_Crop512/HR", "data/DIV2K_Val24_Crop512/LR_x4"),
]


def load_up_512(lr_path: Path, device: torch.device) -> torch.Tensor:
    with Image.open(lr_path) as im:
        up_pil = im.convert("RGB").resize((512, 512), resample=Image.Resampling.LANCZOS)
    return torch.from_numpy((np.array(up_pil, dtype=np.float32) / 255.0).transpose(2, 0, 1).copy())[None].to(device)


def run_infer_full():
    from ggsr.models.pisa_geo_rectifier import PiSAGeoRectifiedSR
    from ggsr.models.struct_diff_v3 import StructDiffV3

    device = torch.device("cuda")
    out_root = Path("runs/phase_g_bench")
    gate_cfg = json.loads(Path("runs/phase_f_stage2/gate_cfg_selected.json").read_text())["cfg"]
    sd_v3 = torch.load("runs/phase_f_stage2/struct_diff_v3/last.pth", map_location="cpu", weights_only=True)["ema"]
    sd_v4 = torch.load("runs/phase_f_stage2/struct_diff_v4/last.pth", map_location="cpu", weights_only=True)["ema"]

    # Loops 1 & 2: PiSA-SR Global 1.0 + StructDiff-v3 + StructDiff-v4 sharing extract_base
    model = StructDiffV3(
        prior_ckpt="runs/phase_f_stage1/struct_prior_v2/last.pth",
        base_dtype=torch.bfloat16,
        attn_rank=96,
    ).to(device).eval()

    for bname, hr_dir, lr_dir in BENCHMARKS:
        pairs = pair_files(hr_dir, lr_dir)
        bases, ups = {}, {}
        with torch.no_grad():
            for key, _, lr_path in pairs:
                x_up = load_up_512(lr_path, device)
                base = model.extract_base(x_up)
                save_png(base["img_sem_base"], out_root / bname / "outputs" / "pisa_global_1.0" / f"{key}.png")
                bases[key] = {k: v.cpu() for k, v in base.items()}
                ups[key] = x_up.cpu()

            # v3 arms
            model.load_trainable_state_dict(sd_v3)
            model.to(device).eval()
            for arm, b_val in (("struct_v3_b05", 0.50), ("struct_v3_b10", 1.00)):
                for key, _, _ in pairs:
                    bg = {k: v.to(device) for k, v in bases[key].items()}
                    out = model.forward_from_base(bg, ups[key].to(device), gamma=1.0, beta=b_val, use_ckpt=False, gate_mode="none")
                    save_png(out["sr"], out_root / bname / "outputs" / arm / f"{key}.png")
                print(f"[{bname}] inferred {arm} ({len(pairs)} imgs)", flush=True)

            # v4 arms with selected me25d3 gate + dual_attn
            model.load_trainable_state_dict(sd_v4)
            model.to(device).eval()
            for arm, b_val in (("struct_v4_b05", 0.50), ("struct_v4_b10", 1.00)):
                for key, _, _ in pairs:
                    bg = {k: v.to(device) for k, v in bases[key].items()}
                    bg["g_pix"], bg["g_lat"] = model.compute_gate(bg, gate_cfg)
                    out = model.forward_from_base(bg, ups[key].to(device), gamma=1.0, beta=b_val, use_ckpt=False, gate_mode="dual_attn")
                    save_png(out["sr"], out_root / bname / "outputs" / arm / f"{key}.png")
                print(f"[{bname}] inferred {arm} ({len(pairs)} imgs)", flush=True)

    del model, bases, ups
    torch.cuda.empty_cache()

    # Loop 3: NoGeo baseline
    nogeo = PiSAGeoRectifiedSR(base_dtype=torch.bfloat16).to(device).eval()
    sd_ng = torch.load("runs/phase_d_rect/pisa_rect_v2_nogeo/last.pth", map_location="cpu", weights_only=True)
    nogeo.rectifier.load_state_dict(sd_ng["rectifier"], strict=True)
    nogeo.to(device).eval()

    for bname, hr_dir, lr_dir in BENCHMARKS:
        pairs = pair_files(hr_dir, lr_dir)
        with torch.no_grad():
            for key, _, lr_path in pairs:
                x_up = load_up_512(lr_path, device)
                base = nogeo.extract_pisa_base(x_up)
                base["geo_ev"] = torch.zeros_like(base["geo_ev"])
                for arm, b_val in (("nogeo_b05", 0.50), ("nogeo_b10", 1.00)):
                    out = nogeo.forward_from_base(base, x_up, gamma=1.0, beta=b_val, use_ckpt=False)
                    save_png(out["sr"], out_root / bname / "outputs" / arm / f"{key}.png")
        print(f"[{bname}] inferred nogeo_b05 & nogeo_b10 ({len(pairs)} imgs)", flush=True)


def run_report_full():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_root = Path("runs/phase_g_bench")
    ms_geo = MultiScaleGeoLoss().to(device)
    arms = [
        "pisa_global_1.0",
        "nogeo_b05",
        "nogeo_b10",
        "struct_v3_b05",
        "struct_v3_b10",
        "struct_v4_b05",
        "struct_v4_b10",
    ]
    metrics = [
        "y_psnr", "geo25_psnr", "lpips", "dists",
        "musiq", "clipiqa", "niqe", "orientation_mae", "ntire_p5",
    ]

    per_bench_rows = {}
    for bname, hr_dir, lr_dir in BENCHMARKS:
        pairs = pair_files(hr_dir, lr_dir)
        masks, hr_y_map = {}, {}
        for key, hr_path, _ in pairs:
            hr = load_rgb(hr_path).to(device)
            m_hr, _, _ = ms_geo.extract_hr_geometry_field(hr)
            masks[key] = (m_hr >= torch.quantile(m_hr, 0.75)).cpu()
            hr_y_map[key] = rgb_to_y(hr).cpu()

        per_bench_rows[bname] = {}
        for arm in arms:
            pi = load_pi(out_root / bname / "eval" / arm)
            if not pi:
                print(f"[WARN] Missing {bname}/{arm}")
                continue
            rows = []
            for key, _, _ in pairs:
                sr = load_rgb(out_root / bname / "outputs" / arm / f"{key}.png")
                row = dict(pi[key])
                row["geo25_psnr"] = masked_psnr(rgb_to_y(sr), hr_y_map[key], masks[key])
                row["ntire_p5"] = compute_ntire_p5(row)
                row["_id"] = f"{bname}/{key}"
                rows.append(row)
            per_bench_rows[bname][arm] = rows

    # Add Combined-193 (DRealSR93 + Urban100)
    per_bench_rows["Combined193"] = {
        arm: per_bench_rows["DRealSR93"][arm] + per_bench_rows["Urban100"][arm]
        for arm in arms
        if arm in per_bench_rows["DRealSR93"] and arm in per_bench_rows["Urban100"]
    }

    summary = {}
    for sname in ("DRealSR93", "Urban100", "Combined193", "Val24"):
        n_imgs = len(next(iter(per_bench_rows[sname].values())))
        summary[sname] = {}
        print(f"=== {sname} (N={n_imgs}, Held-Out Full Benchmark) ===")
        hdr = f"{'Arm':<18} | {'PSNR':>6} | {'Geo25':>6} | {'LPIPS':>6} | {'DISTS':>6} | {'MUSIQ':>5} | {'CLIP':>5} | {'NIQE':>5} | {'Ori°':>5} | {'P5':>5}"
        print(hdr)
        print("-" * len(hdr))
        for arm in arms:
            rows = per_bench_rows[sname].get(arm)
            if not rows:
                continue
            d = {m: float(np.nanmean([r.get(m, np.nan) for r in rows])) for m in metrics}
            summary[sname][arm] = d
            print(
                f"{arm:<18} | {d['y_psnr']:6.3f} | {d['geo25_psnr']:6.3f} | {d['lpips']:6.4f} | "
                f"{d['dists']:6.4f} | {d['musiq']:5.2f} | {d['clipiqa']:5.3f} | {d['niqe']:5.3f} | "
                f"{d['orientation_mae']:5.2f} | {d['ntire_p5']:5.3f}"
            )
        print()

    print("=== Paired Mean Deltas ± SEM & Win Rates (Held-Out Combined193 & Subsets) ===")
    comparisons = [
        ("struct_v3_b05", "pisa_global_1.0"),
        ("struct_v3_b10", "pisa_global_1.0"),
        ("struct_v4_b05", "pisa_global_1.0"),
        ("struct_v4_b10", "pisa_global_1.0"),
        ("struct_v3_b05", "nogeo_b05"),
        ("struct_v4_b05", "nogeo_b05"),
        ("struct_v3_b10", "nogeo_b10"),
        ("struct_v4_b10", "nogeo_b10"),
    ]
    for sname in ("DRealSR93", "Urban100", "Combined193", "Val24"):
        print(f"-- {sname} --")
        for a, b in comparisons:
            ra = {r["_id"]: r for r in per_bench_rows[sname][a]}
            rb = {r["_id"]: r for r in per_bench_rows[sname][b]}
            keys = sorted(ra.keys())
            dp5 = np.array([ra[k]["ntire_p5"] - rb[k]["ntire_p5"] for k in keys])
            dps = np.array([ra[k]["y_psnr"] - rb[k]["y_psnr"] for k in keys])
            dori = np.array([ra[k].get("orientation_mae", np.nan) - rb[k].get("orientation_mae", np.nan) for k in keys])
            dniq = np.array([ra[k]["niqe"] - rb[k]["niqe"] for k in keys])
            n = len(keys)
            print(
                f"  {a:<13} vs {b:<15}: "
                f"dPSNR={dps.mean():+.3f}±{dps.std(ddof=1)/np.sqrt(n):.3f} (win {(dps>0).mean()*100:4.1f}%) | "
                f"dP5={dp5.mean():+.3f}±{dp5.std(ddof=1)/np.sqrt(n):.3f} (win {(dp5>0).mean()*100:4.1f}%) | "
                f"dNIQE={dniq.mean():+.3f} | dOri={np.nanmean(dori):+.2f}°"
            )

    rep_dir = Path("reports/phase_g_bench")
    rep_dir.mkdir(parents=True, exist_ok=True)
    (rep_dir / "full_benchmark_summary.json").write_text(json.dumps(summary, indent=2))
    print("Saved", rep_dir / "full_benchmark_summary.json")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", required=True, choices=["infer_full", "report_full"])
    args = p.parse_args()
    if args.mode == "infer_full":
        run_infer_full()
    else:
        run_report_full()


if __name__ == "__main__":
    main()
