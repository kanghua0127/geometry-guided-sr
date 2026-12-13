from pathlib import Path

from PIL import Image

from ggsr.data.paired_sr import pair_files


def make_crop512(src_hr: str, src_lr: str, dst_hr: str, dst_lr: str, limit: int | None = None):
    pairs = pair_files(src_hr, src_lr)
    if limit is not None:
        pairs = pairs[:limit]

    d_hr, d_lr = Path(dst_hr), Path(dst_lr)
    d_hr.mkdir(parents=True, exist_ok=True)
    d_lr.mkdir(parents=True, exist_ok=True)

    existing_hr = sorted(d_hr.glob("*.png"))
    existing_lr = sorted(d_lr.glob("*.png"))
    if len(existing_hr) == len(pairs) and len(existing_lr) == len(pairs):
        for _, hp, lp in pairs[:3]:
            key = hp.stem
            assert Image.open(d_hr / f"{key}.png").size == (512, 512)
            assert Image.open(d_lr / f"{key}x4.png").size == (128, 128)
        print(f"[Skip] {dst_hr} already has {len(pairs)} exact 512/128 pairs.")
        return

    for key, hr_p, lr_p in pairs:
        with Image.open(hr_p) as ih, Image.open(lr_p) as il:
            hr_im = ih.convert("RGB")
            lr_im = il.convert("RGB")
            hw, hh = hr_im.size
            lw, lh = lr_im.size
            assert (hw, hh) == (lw * 4, lh * 4), f"Size mismatch on {key}: HR={(hw, hh)} LR={(lw, lh)}"
            assert lw >= 128 and lh >= 128, f"Image too small for 512 crop: {key} LR={(lw, lh)}"
            lx0 = (lw - 128) // 2
            ly0 = (lh - 128) // 2
            hx0 = lx0 * 4
            hy0 = ly0 * 4
            lr_c = lr_im.crop((lx0, ly0, lx0 + 128, ly0 + 128))
            hr_c = hr_im.crop((hx0, hy0, hx0 + 512, hy0 + 512))
            lr_c.save(d_lr / f"{key}x4.png")
            hr_c.save(d_hr / f"{key}.png")
    print(f"[Created] {dst_hr}: {len(pairs)} centered 512x512 / 128x128 pairs.")


def main():
    make_crop512(
        "data/Urban100_RealDeg/HR",
        "data/Urban100_RealDeg/LR_x4",
        "data/Urban100_RealDeg_Crop512/HR",
        "data/Urban100_RealDeg_Crop512/LR_x4",
    )
    make_crop512(
        "data/DIV2K_RealDeg/HR",
        "data/DIV2K_RealDeg/LR_x4",
        "data/DIV2K_Val24_Crop512/HR",
        "data/DIV2K_Val24_Crop512/LR_x4",
        limit=24,
    )
    d_pairs = pair_files("data/DRealSR_Crop512/HR", "data/DRealSR_Crop512/LR_x4")
    assert len(d_pairs) == 93, f"Expected 93 DRealSR pairs, got {len(d_pairs)}"
    for key, hp, lp in d_pairs[:3]:
        assert Image.open(hp).size == (512, 512) and Image.open(lp).size == (128, 128), key
    print(f"[Verified] data/DRealSR_Crop512/HR has {len(d_pairs)} valid 512/128 pairs.")


if __name__ == "__main__":
    main()
