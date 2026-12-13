import random
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


def _gaussian_kernel_2d(ksize: int, sigma_x: float, sigma_y: float, theta: float) -> np.ndarray:
    half = (ksize - 1) / 2.0
    ax = np.arange(-half, half + 1.0, dtype=np.float32)
    xx, yy = np.meshgrid(ax, ax)
    c, s = float(np.cos(theta)), float(np.sin(theta))
    xr = c * xx + s * yy
    yr = -s * xx + c * yy
    kernel = np.exp(-0.5 * ((xr / max(sigma_x, 1e-3)) ** 2 + (yr / max(sigma_y, 1e-3)) ** 2))
    kernel = kernel / np.maximum(kernel.sum(), 1e-12)
    return kernel.astype(np.float32)


def _jpeg_roundtrip(img_float: np.ndarray, quality: int) -> np.ndarray:
    u8_bgr = np.clip(np.round(img_float * 255.0), 0, 255).astype(np.uint8)[:, :, ::-1]
    ok, enc = cv2.imencode(".jpg", u8_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        return img_float
    dec_bgr = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    if dec_bgr is None:
        return img_float
    return dec_bgr[:, :, ::-1].astype(np.float32) / 255.0


def degrade_hr_to_lr(hr_rgb_u8: np.ndarray, rng: np.random.Generator, scale: int = 4) -> np.ndarray:
    """Apply Real-ESRGAN style 2nd-order blind degradation to a uint8 RGB HR image."""
    h, w, _ = hr_rgb_u8.shape
    h_aligned = (h // scale) * scale
    w_aligned = (w // scale) * scale
    if h_aligned != h or w_aligned != w:
        hr_rgb_u8 = hr_rgb_u8[:h_aligned, :w_aligned]
        h, w = h_aligned, w_aligned
    target_h, target_w = h // scale, w // scale
    img = hr_rgb_u8.astype(np.float32) / 255.0

    interps = (cv2.INTER_CUBIC, cv2.INTER_LINEAR, cv2.INTER_AREA)

    # 1st-order degradation
    k1 = int(rng.choice([7, 9, 11, 13]))
    iso1 = bool(rng.random() < 0.55)
    sx1 = float(rng.uniform(0.2, 2.2))
    sy1 = sx1 if iso1 else float(rng.uniform(0.2, 2.2))
    th1 = 0.0 if iso1 else float(rng.uniform(0.0, np.pi))
    ker1 = _gaussian_kernel_2d(k1, sx1, sy1, th1)
    img = cv2.filter2D(img, -1, ker1, borderType=cv2.BORDER_REFLECT_101)

    s1 = float(rng.uniform(0.20, 0.45))
    h1 = max(16, int(round(h * s1)))
    w1 = max(16, int(round(w * s1)))
    interp1 = int(rng.choice(interps))
    img = np.clip(cv2.resize(img, (w1, h1), interpolation=interp1), 0.0, 1.0)

    if rng.random() < 0.85:
        if rng.random() < 0.65:
            sigma_n = float(rng.uniform(1.0, 16.0)) / 255.0
            img = img + rng.normal(0.0, sigma_n, size=img.shape).astype(np.float32)
        else:
            vals = float(rng.uniform(25.0, 65.0))
            noisy = rng.poisson(np.clip(img, 0.0, 1.0) * vals).astype(np.float32) / vals
            img = noisy
        img = np.clip(img, 0.0, 1.0)

    img = _jpeg_roundtrip(img, int(rng.integers(45, 96)))

    # 2nd-order degradation
    if rng.random() < 0.5:
        k2 = int(rng.choice([5, 7, 9]))
        iso2 = bool(rng.random() < 0.6)
        sx2 = float(rng.uniform(0.2, 1.2))
        sy2 = sx2 if iso2 else float(rng.uniform(0.2, 1.2))
        th2 = 0.0 if iso2 else float(rng.uniform(0.0, np.pi))
        ker2 = _gaussian_kernel_2d(k2, sx2, sy2, th2)
        img = cv2.filter2D(img, -1, ker2, borderType=cv2.BORDER_REFLECT_101)

        interp2 = int(rng.choice(interps))
        img = np.clip(cv2.resize(img, (target_w, target_h), interpolation=interp2), 0.0, 1.0)

        if rng.random() < 0.70:
            sigma_n2 = float(rng.uniform(1.0, 8.0)) / 255.0
            img = np.clip(img + rng.normal(0.0, sigma_n2, size=img.shape).astype(np.float32), 0.0, 1.0)

        img = _jpeg_roundtrip(img, int(rng.integers(55, 96)))
    else:
        interp2 = int(rng.choice(interps))
        img = np.clip(cv2.resize(img, (target_w, target_h), interpolation=interp2), 0.0, 1.0)
        img = _jpeg_roundtrip(img, int(rng.integers(60, 96)))

    return np.clip(np.round(img * 255.0), 0, 255).astype(np.uint8)


class RealDegradSRDataset(Dataset):
    """On-the-fly Real-ESRGAN degraded HR/LR paired dataset."""

    def __init__(self, hr_dir: str | Path, patch_hr: int = 384, scale: int = 4, augment: bool = True):
        self.hr_files = sorted(Path(hr_dir).glob("*.png"))
        if not self.hr_files:
            raise FileNotFoundError(f"No PNGs found in {hr_dir}")
        self.patch_hr = int(patch_hr)
        self.scale = int(scale)
        self.augment = augment

    def __len__(self) -> int:
        return len(self.hr_files)

    def __getitem__(self, idx: int):
        path = self.hr_files[idx]
        with Image.open(path) as im:
            rgb = np.array(im.convert("RGB"), dtype=np.uint8)

        h, w, _ = rgb.shape
        p = self.patch_hr
        if h < p or w < p:
            rgb = cv2.resize(rgb, (max(w, p), max(h, p)), interpolation=cv2.INTER_CUBIC)
            h, w, _ = rgb.shape

        y = random.randrange(h - p + 1)
        x = random.randrange(w - p + 1)
        hr_patch = rgb[y : y + p, x : x + p]

        if self.augment:
            if random.random() < 0.5:
                hr_patch = np.ascontiguousarray(hr_patch[:, ::-1])
            if random.random() < 0.5:
                hr_patch = np.ascontiguousarray(hr_patch[::-1, :])
            k_rot = random.randrange(4)
            if k_rot:
                hr_patch = np.ascontiguousarray(np.rot90(hr_patch, k_rot))

        rng = np.random.default_rng(int(np.random.randint(0, 2**31 - 1)))
        lr_patch = degrade_hr_to_lr(hr_patch, rng=rng, scale=self.scale)

        hr_t = torch.from_numpy(hr_patch.astype(np.float32).transpose(2, 0, 1).copy()) / 255.0
        lr_t = torch.from_numpy(lr_patch.astype(np.float32).transpose(2, 0, 1).copy()) / 255.0
        return {"id": path.stem, "lr": lr_t, "hr": hr_t}
