import csv
import json
from pathlib import Path
import numpy as np

DATASETS = ["Set5", "Set14", "B100", "Urban100", "Manga109"]
ARMS = [
    ("pft", "PFT-SR (CVPR'25, Bicubic)"),
    ("sinsr", "SinSR (CVPR'24, 1-step)"),
    ("pisa_global_1.0", "PiSA-SR (CVPR'25, 1-step)"),
    ("struct_v4_b05", "StructDiff-v4 (Ours, 23.6M)"),
    ("tf_b05", "TangentFlow-v1 (Ours, 1.09M)"),
]
METRICS = [
    ("y_psnr", "Y-PSNR", True, ".2f"),
    ("y_ssim", "Y-SSIM", True, ".4f"),
    ("lpips", "LPIPS", False, ".4f"),
    ("dists", "DISTS", False, ".4f"),
    ("musiq", "MUSIQ", True, ".2f"),
    ("clipiqa", "CLIPIQA", True, ".3f"),
    ("niqe", "NIQE", False, ".3f"),
    ("orientation_mae", "Ori°", False, ".2f"),
    ("ntire_perceptual_5", "P5", True, ".3f"),
]


def load_eval(ds: str, arm: str) -> dict[str, float]:
    p = Path("runs/phase_j_classic5") / ds / "eval" / arm / "per_image.csv"
    rows = []
    with p.open() as f:
        for r in csv.DictReader(f):
            rows.append({k: (float(v) if v != "" else np.nan) for k, v in r.items() if k != "id"})
    out = {"count": len(rows)}
    for m, _, _, _ in METRICS:
        vals = [r.get(m, np.nan) for r in rows]
        out[m] = float(np.nanmean(vals))
    return out


def main():
    summary = {}
    for ds in DATASETS:
        summary[ds] = {}
        for arm, _ in ARMS:
            summary[ds][arm] = load_eval(ds, arm)

    # Unweighted 5-dataset macro average
    summary["Avg5"] = {}
    for arm, _ in ARMS:
        summary["Avg5"][arm] = {
            m: float(np.mean([summary[ds][arm][m] for ds in DATASETS]))
            for m, _, _, _ in METRICS
        }

    out_path = Path("reports/phase_j_classic5/classic5_summary.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2))

    for ds in DATASETS + ["Avg5"]:
        print(f"\n=== {ds} ===")
        hdr = f"{'Method':30s} | " + " | ".join(f"{lbl:>7s}" for _, lbl, _, _ in METRICS)
        print(hdr)
        print("-" * len(hdr))
        for arm, name in ARMS:
            vals = summary[ds][arm]
            row = f"{name:30s} | " + " | ".join(f"{vals[m]:>7{fmt}}" for m, _, _, fmt in METRICS)
            print(row)

    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
