import argparse
import json
import math
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from ggsr.data.real_degradation import _gaussian_kernel_2d, degrade_hr_to_lr
from ggsr.losses.decoupled_gan_loss import CachedSpatialLPIPS
from ggsr.models.pisa_geo_rectifier import PiSAGeoRectifiedSR


def mild_dslr_degrade(hr_rgb_u8: np.ndarray, rng: np.random.Generator, scale: int = 4) -> np.ndarray:
    """1st-order camera blur + clean downsample + mild sensor noise (models DRealSR cleanly)."""
    h, w, _ = hr_rgb_u8.shape
    th, tw = h // scale, w // scale
    img = hr_rgb_u8.astype(np.float32) / 255.0
    k = int(rng.choice([5, 7, 9]))
    iso = bool(rng.random() < 0.6)
    sx = float(rng.uniform(0.3, 1.5))
    sy = sx if iso else float(rng.uniform(0.3, 1.5))
    th_ang = 0.0 if iso else float(rng.uniform(0.0, np.pi))
    ker = _gaussian_kernel_2d(k, sx, sy, th_ang)
    img = cv2.filter2D(img, -1, ker, borderType=cv2.BORDER_REFLECT_101)
    interp = int(rng.choice((cv2.INTER_CUBIC, cv2.INTER_AREA)))
    img = np.clip(cv2.resize(img, (tw, th), interpolation=interp), 0.0, 1.0)
    sigma_n = float(rng.uniform(0.0, 4.0)) / 255.0
    if sigma_n > 0.0:
        img = np.clip(img + rng.normal(0.0, sigma_n, size=img.shape).astype(np.float32), 0.0, 1.0)
    return np.clip(np.round(img * 255.0), 0, 255).astype(np.uint8)


class MixedPiSADataset(Dataset):
    """HR crops -> 70% Real-ESRGAN 2nd-order + 30% mild 1st-order blur -> Lanczos x4 LR."""

    def __init__(self, hr_dir: str | Path, patch_hr: int = 384, scale: int = 4):
        assert patch_hr % 64 == 0, f"patch_hr must be multiple of 64, got {patch_hr}"
        self.hr_files = sorted(Path(hr_dir).glob("*.png"))
        if not self.hr_files:
            raise FileNotFoundError(f"No PNGs in {hr_dir}")
        self.patch_hr = int(patch_hr)
        self.scale = int(scale)

    def __len__(self) -> int:
        return len(self.hr_files) * 4

    def __getitem__(self, idx: int):
        path = self.hr_files[idx % len(self.hr_files)]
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

        if random.random() < 0.5:
            hr_patch = np.ascontiguousarray(hr_patch[:, ::-1])
        if random.random() < 0.5:
            hr_patch = np.ascontiguousarray(hr_patch[::-1, :])
        k_rot = random.randrange(4)
        if k_rot:
            hr_patch = np.ascontiguousarray(np.rot90(hr_patch, k_rot))

        rng = np.random.default_rng(int(np.random.randint(0, 2**31 - 1)))
        if rng.random() < 0.70:
            lr_u8 = degrade_hr_to_lr(hr_patch, rng=rng, scale=self.scale)
        else:
            lr_u8 = mild_dslr_degrade(hr_patch, rng=rng, scale=self.scale)

        up_pil = Image.fromarray(lr_u8).resize((p, p), resample=Image.Resampling.LANCZOS)
        hr_t = torch.from_numpy(hr_patch.astype(np.float32).transpose(2, 0, 1).copy()) / 255.0
        up_t = torch.from_numpy(np.array(up_pil, dtype=np.float32).transpose(2, 0, 1).copy()) / 255.0
        return {"hr": hr_t, "x_up": up_t}


def high_pass(x: torch.Tensor) -> torch.Tensor:
    blur = F.avg_pool2d(F.pad(x, (2, 2, 2, 2), mode="reflect"), 5, stride=1)
    return x - blur


def multi_scale_ori_only_loss(ms_geo, sr: torch.Tensor, hr: torch.Tensor) -> torch.Tensor:
    """Contrast-invariant multi-scale orientation alignment loss (zero edge-magnitude L1 blur)."""
    y_sr = (sr.float() * ms_geo.luma).sum(1, keepdim=True)
    with torch.no_grad():
        y_hr = (hr.float() * ms_geo.luma).sum(1, keepdim=True)

    weights = (0.5, 0.3, 0.2)
    loss = y_sr.new_zeros(())
    cur_sr, cur_hr = y_sr, y_hr
    for s_idx, w in enumerate(weights):
        if s_idx > 0:
            cur_sr = F.avg_pool2d(cur_sr, 2)
            cur_hr = F.avg_pool2d(cur_hr, 2)
        _, cos2_sr, sin2_sr, _ = ms_geo._stats_from_luma(cur_sr)
        with torch.no_grad():
            _, cos2_hr, sin2_hr, conf_hr = ms_geo._stats_from_luma(cur_hr)
        dis = (0.5 * (1.0 - (cos2_sr * cos2_hr + sin2_sr * sin2_hr))).clamp(0.0, 1.0)
        l_ori = (conf_hr * dis).sum() / (conf_hr.sum() + 1e-6)
        loss = loss + w * l_ori
    return loss


def sample_scalar_gamma() -> float:
    u = random.random()
    if u < 0.60:
        return 1.0
    if u < 0.80:
        return 0.75
    return random.uniform(0.40, 0.95)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--hr-dir", default="data/DIV2K_full/DIV2K_train_HR")
    p.add_argument("--patch-hr", type=int, default=384)
    p.add_argument("--steps", type=int, default=800)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--w-fid", type=float, default=1.0)
    p.add_argument("--bg-l1", type=float, default=0.10)
    p.add_argument("--w-geo", type=float, default=0.50)
    p.add_argument("--w-lpips", type=float, default=0.30)
    p.add_argument("--w-tex-pres", type=float, default=0.25)
    p.add_argument("--no-geo", action="store_true")
    p.add_argument("--ori-only", action="store_true")
    p.add_argument("--seed", type=int, default=2026)
    args = p.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda")
    out_dir = Path("runs/phase_d_rect") / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(vars(args), indent=2))

    model = PiSAGeoRectifiedSR(
        sd21_dir="checkpoints/sd21-base",
        pisa_dir="checkpoints/pisa-sr",
        base_dtype=torch.bfloat16,
    ).to(device)
    lpips_fn = CachedSpatialLPIPS().to(device)

    ds = MixedPiSADataset(args.hr_dir, patch_hr=args.patch_hr, scale=4)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
    it = iter(dl)

    gate_scale_params = [p for n, p in model.rectifier.named_parameters() if n == "gate_scale"]
    other_params = [p for n, p in model.rectifier.named_parameters() if n != "gate_scale"]
    opt = torch.optim.AdamW(
        [
            {"params": other_params, "lr": args.lr},
            {"params": gate_scale_params, "lr": args.lr * 10.0},
        ],
        weight_decay=1e-4,
    )

    warmup = min(50, max(10, args.steps // 16))

    def lr_lambda(step_idx: int) -> float:
        if step_idx < warmup:
            return float(step_idx + 1) / float(warmup)
        prog = float(step_idx - warmup) / max(1, args.steps - warmup)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    t0 = time.perf_counter()
    log_stats = {"loss": [], "fid": [], "geo": [], "lpips": [], "tex": [], "dl1": [], "g_mean": [], "dz": []}
    model.train()

    for step in range(1, args.steps + 1):
        opt.zero_grad(set_to_none=True)
        step_loss_val = 0.0
        for _ in range(args.grad_accum):
            try:
                batch = next(it)
            except StopIteration:
                it = iter(dl)
                batch = next(it)

            hr = batch["hr"].to(device, non_blocking=True)
            x_up = batch["x_up"].to(device, non_blocking=True)
            gamma = sample_scalar_gamma()

            with torch.no_grad():
                base = model.extract_pisa_base(x_up)
                if args.no_geo:
                    base["geo_ev"] = torch.zeros_like(base["geo_ev"])
                if gamma == 1.0:
                    x_pisa_ref = base["img_sem"]
                else:
                    z_pisa_ref = base["z_pix"] + gamma * (base["z_sem"] - base["z_pix"])
                    x_pisa_ref = model._decode_no_grad(z_pisa_ref, x_up)
                m_hr, _, _ = model.ms_geo.extract_hr_geometry_field(hr)
                m_lat = F.adaptive_avg_pool2d(m_hr, base["z_pix"].shape[-2:])

            out = model.forward_from_base(base, x_up, gamma=gamma, beta=1.0, use_ckpt=True)
            x_out = out["sr"]
            z_out = out["z_out"]
            z_pisa = out["z_pisa"]
            delta_z = out["delta_z"]

            l_lp = lpips_fn(x_out, hr)
            if args.no_geo:
                l_fid = 0.65 * (x_out - hr).abs().mean()
                l_geo = x_out.new_zeros(())
                l_tex = 0.65 * (
                    (z_out - z_pisa).pow(2).mean()
                    + 4.0 * (high_pass(x_out) - high_pass(x_pisa_ref)).pow(2).mean()
                )
            elif args.ori_only:
                l_fid = 0.65 * (x_out - hr).abs().mean()
                l_geo = multi_scale_ori_only_loss(model.ms_geo, x_out, hr)
                l_tex = 0.65 * (
                    (z_out - z_pisa).pow(2).mean()
                    + 4.0 * (high_pass(x_out) - high_pass(x_pisa_ref)).pow(2).mean()
                )
            else:
                l_fid = ((args.bg_l1 + (2.0 - args.bg_l1) * m_hr) * (x_out - hr).abs()).mean()
                l_geo, _, _ = model.ms_geo(x_out, hr)
                # Smooth L2 texture preservation & regularization (eliminates L1 V-cusp dead-zone at delta_z=0)
                l_tex = ((1.0 - m_lat) * (z_out - z_pisa).pow(2)).mean() + 4.0 * (
                    (1.0 - m_hr) * (high_pass(x_out) - high_pass(x_pisa_ref)).pow(2)
                ).mean()
            l_reg = 0.005 * delta_z.pow(2).mean()

            loss = (
                args.w_fid * l_fid
                + args.w_geo * l_geo
                + args.w_lpips * l_lp
                + args.w_tex_pres * l_tex
                + l_reg
            ) / float(args.grad_accum)
            loss.backward()

            step_loss_val += float(loss.detach().item())
            with torch.no_grad():
                dl1 = float(((x_pisa_ref - hr).abs().mean() - (x_out - hr).abs().mean()).item())
            log_stats["fid"].append(float(l_fid.detach().item()))
            log_stats["geo"].append(float(l_geo.detach().item()))
            log_stats["lpips"].append(float(l_lp.detach().item()))
            log_stats["tex"].append(float(l_tex.detach().item()))
            log_stats["dl1"].append(dl1)
            log_stats["g_mean"].append(float(out["g"].detach().abs().mean().item()))
            log_stats["dz"].append(float(delta_z.detach().abs().mean().item()))

        log_stats["loss"].append(step_loss_val)
        torch.nn.utils.clip_grad_norm_(model.rectifier.parameters(), 1.0)
        opt.step()
        sched.step()

        if step % 50 == 0 or step == 1:
            elapsed = time.perf_counter() - t0
            print(
                f"[{args.name} | step {step:4d}/{args.steps}] "
                f"loss={np.mean(log_stats['loss'][-50:]):.4f} "
                f"fid={np.mean(log_stats['fid'][-100:]):.4f} "
                f"geo={np.mean(log_stats['geo'][-100:]):.4f} "
                f"lp={np.mean(log_stats['lpips'][-100:]):.4f} "
                f"tex={np.mean(log_stats['tex'][-100:]):.5f} "
                f"dL1={np.mean(log_stats['dl1'][-100:]):+.5f} "
                f"|g|={np.mean(log_stats['g_mean'][-100:]):.4f} "
                f"|dz|={np.mean(log_stats['dz'][-100:]):.4f} "
                f"gs={float(model.rectifier.gate_scale.item()):+.4f} "
                f"lr={sched.get_last_lr()[0]:.2e} ({elapsed:.1f}s)",
                flush=True,
            )

        if step % 400 == 0 or step == args.steps:
            ckpt = {
                "step": step,
                "args": vars(args),
                "rectifier": model.rectifier.state_dict(),
            }
            torch.save(ckpt, out_dir / "last.pth")
            if step == args.steps:
                torch.save(ckpt, out_dir / f"step_{step}.pth")

    print(f"[{args.name}] Finished {args.steps} steps in {(time.perf_counter() - t0)/60.0:.2f} min -> {out_dir / 'last.pth'}", flush=True)


if __name__ == "__main__":
    main()
