import json
from pathlib import Path

import numpy as np
from PIL import Image


def best_512_crop(hr_arr: np.ndarray):
    """Pick the highest-edge-density 512x512 crop aligned to 4px HR (128x128 LR)."""
    h, w, _ = hr_arr.shape
    if h == 512 and w == 512:
        return 0, 0
    gray = hr_arr.mean(-1)
    gx = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
    gy = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))
    grad = gx + gy
    best_sc, best_xy = -1.0, (0, 0)
    for y in range(0, max(1, h - 512 + 1), 32):
        for x in range(0, max(1, w - 512 + 1), 32):
            sc = float(grad[y : y + 512, x : x + 512].mean())
            if sc > best_sc:
                best_sc, best_xy = sc, (x, y)
    return best_xy


def main():
    out_hr = Path("data/PK16/HR")
    out_lr = Path("data/PK16/LR_x4")
    out_hr.mkdir(parents=True, exist_ok=True)
    out_lr.mkdir(parents=True, exist_ok=True)

    urban_ids = ["img_004", "img_011", "img_012", "img_044", "img_061", "img_074", "img_091", "img_092"]
    records = []

    for k in urban_ids:
        hp = Path("data/Urban100_RealDeg/HR") / f"{k}.png"
        lp = Path("data/Urban100_RealDeg/LR_x4") / f"{k}x4.png"
        hr_arr = np.array(Image.open(hp).convert("RGB"), dtype=np.uint8)
        lr_arr = np.array(Image.open(lp).convert("RGB"), dtype=np.uint8)
        hx, hy = best_512_crop(hr_arr)
        lx, ly = hx // 4, hy // 4
        hr_c = Image.fromarray(hr_arr[hy : hy + 512, hx : hx + 512])
        lr_c = Image.fromarray(lr_arr[ly : ly + 128, lx : lx + 128])
        assert hr_c.size == (512, 512) and lr_c.size == (128, 128)
        cid = f"urban_{k}"
        hr_c.save(out_hr / f"{cid}.png")
        lr_c.save(out_lr / f"{cid}x4.png")
        records.append({"id": cid, "domain": "Urban100_RealDeg", "source": k, "hr_xy": [hx, hy]})

    # 8 DRealSR_Crop512 scenes: prioritize P1140122, Canon_10, Canon_40 + top gradient others
    d_hr_dir = Path("data/DRealSR_Crop512/HR")
    d_lr_dir = Path("data/DRealSR_Crop512/LR_x4")
    seed_ids = ["P1140122", "Canon_10", "Canon_40"]
    scored = []
    for p in sorted(d_hr_dir.glob("*.png")):
        if p.stem in seed_ids:
            continue
        arr = np.array(Image.open(p).convert("RGB"), dtype=np.float32) / 255.0
        g = np.abs(np.diff(arr.mean(-1), axis=1)).mean() + np.abs(np.diff(arr.mean(-1), axis=0)).mean()
        scored.append((float(g), p.stem))
    scored.sort(reverse=True)
    # Pick diverse cameras (avoid 5 from same prefix if possible)
    chosen_d = list(seed_ids)
    for _, stem in scored:
        if len(chosen_d) >= 8:
            break
        chosen_d.append(stem)

    for k in chosen_d:
        hp = d_hr_dir / f"{k}.png"
        lp = d_lr_dir / f"{k}x4.png"
        hr_c = Image.open(hp).convert("RGB")
        lr_c = Image.open(lp).convert("RGB")
        assert hr_c.size == (512, 512) and lr_c.size == (128, 128)
        cid = f"drealsr_{k}"
        hr_c.save(out_hr / f"{cid}.png")
        lr_c.save(out_lr / f"{cid}x4.png")
        records.append({"id": cid, "domain": "DRealSR_Crop512", "source": k, "hr_xy": [0, 0]})

    Path("runs/phase_d_pk").mkdir(parents=True, exist_ok=True)
    Path("runs/phase_d_pk/pk16_manifest.json").write_text(json.dumps(records, indent=2))
    print(f"Prepared PK16 ({len(records)} pairs): {[r['id'] for r in records]}")


if __name__ == "__main__":
    main()
