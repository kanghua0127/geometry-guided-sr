import csv
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from ggsr.data.paired_sr import pair_files
from ggsr.losses.decoupled_gan_loss import MultiScaleGeoLoss


def load_rgb(path: Path) -> torch.Tensor:
    arr = np.array(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr.transpose(2, 0, 1).copy())[None]


def rgb_to_y(img: torch.Tensor) -> torch.Tensor:
    # BT.601 Y channel in [0, 255] matching ggsr.metrics.image_quality
    r, g, b = img[:, 0:1], img[:, 1:2], img[:, 2:3]
    return (16.0 + (65.481 * r + 128.553 * g + 24.966 * b))


def masked_psnr(sr_y: torch.Tensor, hr_y: torch.Tensor, mask: torch.Tensor) -> float:
    diff2 = ((sr_y - hr_y) ** 2)[mask]
    mse = float(diff2.mean().item())
    if mse <= 1e-12:
        return 99.0
    return float(10.0 * np.log10((255.0 ** 2) / mse))


def hf_energy(y_01: torch.Tensor) -> torch.Tensor:
    gx = torch.abs(y_01[:, :, :, 1:] - y_01[:, :, :, :-1])
    gy = torch.abs(y_01[:, :, 1:, :] - y_01[:, :, :-1, :])
    return F_pad(gx, gy)


def F_pad(gx: torch.Tensor, gy: torch.Tensor) -> torch.Tensor:
    px = torch.nn.functional.pad(gx, (0, 1, 0, 0))
    py = torch.nn.functional.pad(gy, (0, 0, 0, 1))
    return px + py


def load_per_image(eval_dir: Path):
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


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pk_root = Path("runs/phase_d_pk")
    pairs = pair_files("data/PK16/HR", "data/PK16/LR_x4")
    ms_geo = MultiScaleGeoLoss().to(device)

    # Precompute HR structure-tensor masks: Geo25 (top 25% M_HR) & Tex50 (bottom 50% M_HR)
    masks = {}
    hr_y_map = {}
    hr_hf_map = {}
    for key, hr_path, _ in pairs:
        hr = load_rgb(hr_path).to(device)
        m_hr, _, _ = ms_geo.extract_hr_geometry_field(hr)
        q75 = torch.quantile(m_hr, 0.75)
        q50 = torch.quantile(m_hr, 0.50)
        geo25 = m_hr >= q75
        tex50 = m_hr <= q50
        y_hr = rgb_to_y(hr)
        hf_hr = hf_energy(y_hr / 255.0)
        masks[key] = (geo25.cpu(), tex50.cpu())
        hr_y_map[key] = y_hr.cpu()
        hr_hf_map[key] = hf_hr.cpu()

    arms = [
        "bicubic",
        "diff_anchor",
        "t2i_lr_raw",
        "t2i_anc_raw",
        "mode_a_t2i_lat",
        "mode_a_t2i_pix",
        "pisa_pix",
        "pisa_global_0.5",
        "pisa_global_1.0",
        "mode_b_spatial_b0.85",
        "mode_b_spatial_b1.00",
        "mode_b_boost_1.3",
    ]

    subsets = {
        "All-16": lambda k: True,
        "Urban8": lambda k: k.startswith("urban_"),
        "DRealSR8": lambda k: k.startswith("drealsr_"),
    }

    all_summary = {}
    for arm in arms:
        pi = load_per_image(pk_root / "eval" / arm)
        if not pi:
            print(f"[WARN] Missing eval for {arm}")
            continue
        sr_dir = pk_root / "outputs" / arm
        per_key = {}
        for key, _, _ in pairs:
            sr_p = sr_dir / f"{key}.png"
            sr = load_rgb(sr_p)
            y_sr = rgb_to_y(sr)
            y_hr = hr_y_map[key]
            geo25, tex50 = masks[key]
            hf_sr = hf_energy(y_sr / 255.0)
            hf_hr = hr_hf_map[key]
            hf_ratio = float(hf_sr[tex50].mean().item() / (hf_hr[tex50].mean().item() + 1e-8))
            row = dict(pi[key])
            row["geo25_psnr"] = masked_psnr(y_sr, y_hr, geo25)
            row["tex50_psnr"] = masked_psnr(y_sr, y_hr, tex50)
            row["tex50_hf_ratio"] = hf_ratio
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

    out_json = pk_root / "pk16_summary_all.json"
    out_json.write_text(json.dumps(all_summary, indent=2))
    print(f"Saved regional & full summary to {out_json}\n")

    for sname in ("All-16", "Urban8", "DRealSR8"):
        print(f"=== {sname} ===")
        hdr = (
            f"{'Arm':<22} | {'PSNR':>6} | {'Geo25':>6} | {'Tex50':>6} | {'HF_R':>5} | "
            f"{'LPIPS':>6} | {'MUSIQ':>5} | {'CLIP':>5} | {'NIQE':>5} | {'Ori°':>5} | {'P5':>5}"
        )
        print(hdr)
        print("-" * len(hdr))
        for arm in arms:
            if arm not in all_summary:
                continue
            d = all_summary[arm][sname]
            print(
                f"{arm:<22} | {d['y_psnr']:6.3f} | {d['geo25_psnr']:6.3f} | {d['tex50_psnr']:6.3f} | "
                f"{d['tex50_hf_ratio']:5.3f} | {d['lpips']:6.4f} | {d['musiq']:5.2f} | "
                f"{d['clipiqa']:5.3f} | {d['niqe']:5.3f} | {d['orientation_mae']:5.2f} | {d['ntire_p5']:5.3f}"
            )
        print()


if __name__ == "__main__":
    main()
