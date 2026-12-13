import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from eval_struct_diff_v3_pk16 import best_patch, load_rgb, ori_sketch_rgb_u8
from ggsr.losses.decoupled_gan_loss import MultiScaleGeoLoss
from ggsr.models.struct_prior_net import extract_hr_struct_targets
from ggsr.models.tangent_flow_sr import TangentFlowSR, propagate_coherent_tensor


SCENES = [
    "urban_img_092",
    "urban_img_061",
    "urban_img_044",
    "urban_img_011",
    "drealsr_Canon_40",
]


def geo25_ori_err(c2_a, s2_a, c2_b, s2_b, m_gt):
    mask = m_gt >= torch.quantile(m_gt, 0.75)
    cos_2d = (c2_a * c2_b + s2_a * s2_b).clamp(-1.0, 1.0)
    ang_deg = 0.5 * torch.acos(cos_2d) * (180.0 / np.pi)
    return float(ang_deg[mask].mean().item())


def main():
    device = torch.device("cuda")
    gate_cfg = json.loads(Path("runs/phase_f_stage2/gate_cfg_selected.json").read_text())["cfg"]
    model = TangentFlowSR(
        prior_ckpt="runs/phase_f_stage1/struct_prior_v2/last.pth",
        base_dtype=torch.bfloat16,
    ).to(device).eval()

    ms_geo = MultiScaleGeoLoss().to(device)
    rows_stats = []

    fig, axes = plt.subplots(len(SCENES), 6, figsize=(18.5, 14.5), dpi=180)
    titles = [
        "Ground Truth\n(HR)",
        "PiSA-SR 1.0\n(Broken/Warped)",
        "GT HR\nTangent Sketch",
        "PiSA-SR\nOri Error Map",
        "Coherent Tangent\n(Stage-1 + 3-it Flow)",
        "Risk Gate r(p)\n(Zero-Bg Lock)",
    ]

    with torch.no_grad():
        for r_idx, key in enumerate(SCENES):
            hr = load_rgb(Path("data/PK16/HR") / f"{key}.png").to(device)
            lr_pil = Image.open(Path("data/PK16/LR_x4") / f"{key}x4.png").convert("RGB").resize((512, 512), resample=Image.Resampling.LANCZOS)
            x_up = torch.from_numpy((np.array(lr_pil, dtype=np.float32) / 255.0).transpose(2, 0, 1).copy())[None].to(device)
            base = model.extract_base(x_up, gate_cfg=gate_cfg)

            # Raw prior vs propagated coherent tangent vs PiSA-SR
            st_hr = extract_hr_struct_targets(ms_geo, hr)
            st_pisa = extract_hr_struct_targets(ms_geo, base["img_sem_base"])
            prior_raw = model.prior_net(x_up, base["img_pix"], base["img_sem_base"])
            m_coh, c2_coh, s2_coh, _ = propagate_coherent_tensor(prior_raw["m"], prior_raw["c2"], prior_raw["s2"], iters=3, offsets=(2.0, 4.0))

            ori_pisa = geo25_ori_err(st_pisa["c2"], st_pisa["s2"], st_hr["c2"], st_hr["s2"], st_hr["m"])
            ori_raw = geo25_ori_err(prior_raw["c2"], prior_raw["s2"], st_hr["c2"], st_hr["s2"], st_hr["m"])
            ori_coh = geo25_ori_err(c2_coh, s2_coh, st_hr["c2"], st_hr["s2"], st_hr["m"])
            rows_stats.append((key, ori_pisa, ori_raw, ori_coh))
            print(f"  {key:<18} | Geo25 Ori°: PiSA={ori_pisa:5.2f}° | Stage1-Raw={ori_raw:5.2f}° | Stage1-CohFlow={ori_coh:5.2f}°", flush=True)

            hr_u8 = (hr[0].cpu().numpy().transpose(1, 2, 0) * 255.0).round().astype(np.uint8)
            x0, y0 = best_patch(hr_u8, patch=256)

            pisa_u8 = (base["img_sem_base"][0].cpu().numpy().transpose(1, 2, 0) * 255.0).round().astype(np.uint8)
            sk_hr = ori_sketch_rgb_u8(st_hr["c2"], st_hr["s2"], st_hr["edge"])
            sk_coh = ori_sketch_rgb_u8(c2_coh, s2_coh, m_coh)

            err_deg = 0.5 * torch.acos((st_pisa["c2"] * st_hr["c2"] + st_pisa["s2"] * st_hr["s2"]).clamp(-1, 1)) * (180.0 / np.pi)
            err_vis = (err_deg * st_hr["m"] / 45.0).clamp(0.0, 1.0)[0, 0].cpu().numpy()
            gate_vis = base["g_pix"][0, 0].cpu().numpy()

            panels = [
                (hr_u8, None, None),
                (pisa_u8, None, f"Geo25 Ori: {ori_pisa:.1f}°"),
                (sk_hr, None, None),
                (err_vis, "inferno", "Bright = PiSA Wrong Angle"),
                (sk_coh, None, f"Geo25 Ori: {ori_coh:.1f}°"),
                (gate_vis, "viridis", f"Active Area: {gate_vis.mean()*100:.1f}%"),
            ]
            for c_idx, (arr, cmap, sub) in enumerate(panels):
                ax = axes[r_idx, c_idx]
                crop = arr[y0 : y0 + 256, x0 : x0 + 256]
                ax.imshow(crop, cmap=cmap, vmin=0.0 if cmap else None, vmax=1.0 if cmap else None)
                ax.set_xticks([])
                ax.set_yticks([])
                if r_idx == 0:
                    ax.set_title(titles[c_idx], fontsize=9.0, fontweight="bold")
                if c_idx == 0:
                    ax.set_ylabel(key, fontsize=8.8, fontweight="bold")
                if sub:
                    ax.set_xlabel(sub, fontsize=7.5)

    avg_p = np.mean([r[1] for r in rows_stats])
    avg_r = np.mean([r[2] for r in rows_stats])
    avg_c = np.mean([r[3] for r in rows_stats])
    print(f"AVERAGE (5 scenes) | PiSA={avg_p:.2f}° | Stage1-Raw={avg_r:.2f}° | Stage1-CohFlow={avg_c:.2f}°", flush=True)

    rep_dir = Path("reports/phase_i_tangent")
    rep_dir.mkdir(parents=True, exist_ok=True)
    out_png = rep_dir / "diag_tangent_coherence.png"
    plt.tight_layout()
    plt.savefig(out_png, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out_png, flush=True)


if __name__ == "__main__":
    main()
