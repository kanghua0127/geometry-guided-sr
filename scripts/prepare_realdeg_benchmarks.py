import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from ggsr.data.real_degradation import degrade_hr_to_lr


def build_benchmark(hr_dir: Path, out_root: Path, seed: int = 2026, scale: int = 4):
    hr_out = out_root / "HR"
    lr_out = out_root / "LR_x4"
    hr_out.mkdir(parents=True, exist_ok=True)
    lr_out.mkdir(parents=True, exist_ok=True)

    files = sorted(hr_dir.glob("*.png"))
    if not files:
        raise FileNotFoundError(f"No PNGs in {hr_dir}")

    rng = np.random.default_rng(seed)
    psnrs = []
    for p in files:
        with Image.open(p) as im:
            hr = np.array(im.convert("RGB"), dtype=np.uint8)
        h, w, _ = hr.shape
        ha, wa = (h // scale) * scale, (w // scale) * scale
        hr = hr[:ha, :wa]
        lr = degrade_hr_to_lr(hr, rng=rng, scale=scale)
        assert lr.shape[0] * scale == hr.shape[0] and lr.shape[1] * scale == hr.shape[1]

        Image.fromarray(hr).save(hr_out / f"{p.stem}.png")
        Image.fromarray(lr).save(lr_out / f"{p.stem}x4.png")

        # Quick bicubic check
        bic = np.array(
            Image.fromarray(lr).resize((wa, ha), resample=Image.Resampling.BICUBIC), dtype=np.float32
        ) / 255.0
        hr_f = hr.astype(np.float32) / 255.0
        mse = float(np.mean((bic - hr_f) ** 2))
        psnrs.append(10.0 * np.log10(1.0 / max(mse, 1e-12)))

    meta = {"count": len(files), "seed": seed, "bicubic_rgb_psnr": float(np.mean(psnrs))}
    (out_root / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[{out_root}] prepared {len(files)} exact x{scale} pairs | bicubic RGB-PSNR = {meta['bicubic_rgb_psnr']:.3f} dB")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=2026)
    args = p.parse_args()
    build_benchmark(Path("data/Urban100/HR"), Path("data/Urban100_RealDeg"), seed=args.seed)
    build_benchmark(Path("data/DIV2K_full/DIV2K_valid_HR"), Path("data/DIV2K_RealDeg"), seed=args.seed + 100)


if __name__ == "__main__":
    main()
