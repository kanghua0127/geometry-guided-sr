import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyiqa
import torch
from PIL import Image

from eval_struct_diff_v3_pk16 import best_patch, compute_ntire_p5, fmt_sub, load_rgb
from ggsr.metrics.image_quality import quality
from ggsr.metrics.structure_quality import orientation_mae


SCENES = [
    "urban_img_092",
    "urban_img_061",
    "urban_img_044",
    "drealsr_Canon_40",
    "drealsr_P1140122",
]

ARMS = [
    ("PiSA-SR 1.0", "pisa_global_1.0", Path("runs/phase_d_pk/outputs/pisa_global_1.0")),
    ("StructDiff-v6 b0.5", "struct_v6_b05", Path("runs/phase_g_bench/PK16/outputs/struct_v6_b05")),
    ("PiSA + VLM Prompt", "pisa_vlm_prompt", Path("runs/phase_h_poc/outputs/pisa_vlm_prompt")),
    ("QwenEdit (from LR)", "qwenedit_from_lr", Path("runs/phase_h_poc/outputs/qwenedit_from_lr")),
    ("QwenEdit (from PiSA)", "qwenedit_from_pisa", Path("runs/phase_h_poc/outputs/qwenedit_from_pisa")),
    ("QwenEdit Gated Fusion", "qwenedit_gated_fusion", Path("runs/phase_h_poc/outputs/qwenedit_gated_fusion")),
]


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lpips_m = pyiqa.create_metric("lpips", device=device)
    dists_m = pyiqa.create_metric("dists", device=device)
    clip_m = pyiqa.create_metric("clipiqa", device=device)
    musiq_m = pyiqa.create_metric("musiq", device=device)
    niqe_m = pyiqa.create_metric("niqe", device=device)

    results = {}
    for _, arm, out_dir in ARMS:
        results[arm] = {}
        for key in SCENES:
            hr = load_rgb(Path("data/PK16/HR") / f"{key}.png").to(device)
            sr = load_rgb(out_dir / f"{key}.png").to(device)
            q_dict = quality(sr[0], hr[0])
            sr_np = sr[0].detach().cpu().numpy().transpose(1, 2, 0)
            hr_np = hr[0].detach().cpu().numpy().transpose(1, 2, 0)
            ori_mae = float(orientation_mae(sr_np, hr_np))
            row = {
                "y_psnr": float(q_dict["y_psnr"]),
                "orientation_mae": ori_mae,
                "lpips": float(lpips_m(sr, hr).item()),
                "dists": float(dists_m(sr, hr).item()),
                "clipiqa": float(clip_m(sr).item()),
                "musiq": float(musiq_m(sr).item()),
                "niqe": float(niqe_m(sr).item()),
            }
            row["ntire_p5"] = compute_ntire_p5(row)
            results[arm][key] = row

    print("=== 5 Hard Scenes Average ===")
    hdr = f"{'Arm':<23} | {'PSNR':>6} | {'LPIPS':>6} | {'DISTS':>6} | {'MUSIQ':>5} | {'CLIP':>5} | {'NIQE':>5} | {'Ori°':>5} | {'P5':>5}"
    print(hdr)
    print("-" * len(hdr))
    summary = {}
    for label, arm, _ in ARMS:
        rows = list(results[arm].values())
        avg = {m: float(np.nanmean([r[m] for r in rows])) for m in rows[0].keys()}
        summary[arm] = avg
        print(
            f"{label:<23} | {avg['y_psnr']:6.3f} | {avg['lpips']:6.4f} | {avg['dists']:6.4f} | "
            f"{avg['musiq']:5.2f} | {avg['clipiqa']:5.3f} | {avg['niqe']:5.3f} | "
            f"{avg['orientation_mae']:5.2f} | {avg['ntire_p5']:5.3f}"
        )

    rep_dir = Path("reports/phase_h_poc")
    rep_dir.mkdir(parents=True, exist_ok=True)
    (rep_dir / "visual_ceiling_poc.json").write_text(json.dumps({"summary": summary, "per_scene": results}, indent=2))
    print("Saved", rep_dir / "visual_ceiling_poc.json")

    cols_zoom = [
        ("Ground Truth\n(HR)", "hr", None, None),
        ("Degraded\nLR (×4)", "lr", None, None),
        ("PiSA-SR 1.0\n(CVPR'25)", "pisa_global_1.0", Path("runs/phase_d_pk/outputs/pisa_global_1.0"), results["pisa_global_1.0"]),
        ("StructDiff-v6\n(b0.5, Ours)", "struct_v6_b05", Path("runs/phase_g_bench/PK16/outputs/struct_v6_b05"), results["struct_v6_b05"]),
        ("PiSA +\nVLM Prompt", "pisa_vlm_prompt", Path("runs/phase_h_poc/outputs/pisa_vlm_prompt"), results["pisa_vlm_prompt"]),
        ("QwenEdit-2511\n(from LR)", "qwenedit_from_lr", Path("runs/phase_h_poc/outputs/qwenedit_from_lr"), results["qwenedit_from_lr"]),
        ("QwenEdit-2511\n(from PiSA)", "qwenedit_from_pisa", Path("runs/phase_h_poc/outputs/qwenedit_from_pisa"), results["qwenedit_from_pisa"]),
    ]
    fig, axes = plt.subplots(len(SCENES), len(cols_zoom), figsize=(21.5, 14.8), dpi=200)
    for r_idx, key in enumerate(SCENES):
        hr = np.array(Image.open(Path("data/PK16/HR") / f"{key}.png").convert("RGB"))
        x0, y0 = best_patch(hr, patch=256)
        for c_idx, (title, tag, src_dir, res_dict) in enumerate(cols_zoom):
            ax = axes[r_idx, c_idx]
            if tag == "hr":
                arr = hr
            elif tag == "lr":
                arr = np.array(Image.open(Path("data/PK16/LR_x4") / f"{key}x4.png").convert("RGB").resize((512, 512), resample=Image.Resampling.NEAREST))
            else:
                arr = np.array(Image.open(src_dir / f"{key}.png").convert("RGB"))
            ax.imshow(arr[y0 : y0 + 256, x0 : x0 + 256])
            ax.set_xticks([])
            ax.set_yticks([])
            if r_idx == 0:
                ax.set_title(title, fontsize=9.2, fontweight="bold", pad=6)
            if c_idx == 0:
                ax.set_ylabel(key, fontsize=8.8, fontweight="bold")
            if res_dict is not None:
                ax.set_xlabel(fmt_sub(res_dict[key]), fontsize=6.4, labelpad=3)
    plt.tight_layout()
    out_zoom = rep_dir / "visual_ceiling_poc_pk5.png"
    plt.savefig(out_zoom, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out_zoom)

    cols_full = [
        ("Ground Truth\n(HR 512)", "hr", None, None),
        ("PiSA-SR 1.0", "pisa_global_1.0", Path("runs/phase_d_pk/outputs/pisa_global_1.0"), results["pisa_global_1.0"]),
        ("QwenEdit-2511\n(from LR)", "qwenedit_from_lr", Path("runs/phase_h_poc/outputs/qwenedit_from_lr"), results["qwenedit_from_lr"]),
        ("QwenEdit-2511\n(from PiSA)", "qwenedit_from_pisa", Path("runs/phase_h_poc/outputs/qwenedit_from_pisa"), results["qwenedit_from_pisa"]),
        ("QwenEdit\nGated Fusion", "qwenedit_gated_fusion", Path("runs/phase_h_poc/outputs/qwenedit_gated_fusion"), results["qwenedit_gated_fusion"]),
    ]
    fig, axes = plt.subplots(len(SCENES), len(cols_full), figsize=(16.5, 14.8), dpi=180)
    for r_idx, key in enumerate(SCENES):
        hr = np.array(Image.open(Path("data/PK16/HR") / f"{key}.png").convert("RGB"))
        for c_idx, (title, tag, src_dir, res_dict) in enumerate(cols_full):
            ax = axes[r_idx, c_idx]
            arr = hr if tag == "hr" else np.array(Image.open(src_dir / f"{key}.png").convert("RGB"))
            ax.imshow(arr)
            ax.set_xticks([])
            ax.set_yticks([])
            if r_idx == 0:
                ax.set_title(title, fontsize=9.2, fontweight="bold", pad=6)
            if c_idx == 0:
                ax.set_ylabel(key, fontsize=8.8, fontweight="bold")
            if res_dict is not None:
                ax.set_xlabel(fmt_sub(res_dict[key]), fontsize=6.4, labelpad=3)
    plt.tight_layout()
    out_full = rep_dir / "visual_ceiling_poc_full512.png"
    plt.savefig(out_full, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out_full)


if __name__ == "__main__":
    main()
