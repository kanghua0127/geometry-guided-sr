import argparse
import json
import math
import random
import time
from pathlib import Path

import cv2
cv2.setNumThreads(0)
try:
    cv2.ocl.setUseOpenCL(False)
except Exception:
    pass

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from ggsr.data.real_degradation import degrade_hr_to_lr
from ggsr.losses.decoupled_gan_loss import CachedSpatialLPIPS
from ggsr.models.struct_diff_v3 import StructDiffV3, extract_differentiable_signed_grad
from ggsr.models.struct_prior_net import extract_hr_struct_targets
from train_pisa_geo_rectifier import (
    high_pass,
    mild_dslr_degrade,
    multi_scale_ori_only_loss,
    sample_scalar_gamma,
)


def _worker_init(worker_id: int):
    cv2.setNumThreads(0)
    try:
        cv2.ocl.setUseOpenCL(False)
    except Exception:
        pass
    seed = torch.initial_seed() % (2**31 - 1)
    random.seed(seed + worker_id)
    np.random.seed(seed + worker_id)


def _fast_grad_energy(rgb_u8: np.ndarray) -> float:
    g = rgb_u8.astype(np.float32).mean(axis=2)
    dx = np.abs(g[:, 1:] - g[:, :-1]).mean()
    dy = np.abs(g[1:, :] - g[:-1, :]).mean()
    return float(dx + dy)


class RealStructureMinedDataset(Dataset):
    """100% photographic HR patches (65% hard-structure crop mining + 35% uniform random crops)."""

    def __init__(self, hr_dir: str | Path, patch_hr: int = 256, scale: int = 4):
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

        if random.random() < 0.65:
            best_patch, best_e = None, -1.0
            for _ in range(4):
                y = random.randrange(h - p + 1)
                x = random.randrange(w - p + 1)
                cand = rgb[y : y + p, x : x + p]
                e = _fast_grad_energy(cand)
                if e > best_e:
                    best_e = e
                    best_patch = cand
            hr_patch = best_patch
        else:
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


def _clone_nested_sd(sd: dict) -> dict:
    return {grp: {k: v.clone() for k, v in sub.items()} for grp, sub in sd.items()}


def _update_nested_ema(ema_sd: dict, cur_sd: dict, decay: float):
    for grp, sub in ema_sd.items():
        cur_sub = cur_sd[grp]
        for k, v in sub.items():
            if v.is_floating_point():
                v.mul_(decay).add_(cur_sub[k], alpha=1.0 - decay)
            else:
                v.copy_(cur_sub[k])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="struct_diff_v3")
    p.add_argument("--hr-dir", default="data/DIV2K_full/DIV2K_train_HR")
    p.add_argument("--prior-ckpt", default="runs/phase_f_stage1/struct_prior_v2/last.pth")
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--phase1-steps", type=int, default=3200)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--ema-decay", type=float, default=0.997)
    p.add_argument("--w-fid", type=float, default=0.65)
    p.add_argument("--w-lpips", type=float, default=0.40)
    p.add_argument("--w-geo", type=float, default=0.25)
    p.add_argument("--w-tex", type=float, default=0.30)
    p.add_argument("--attn-rank", type=int, default=96)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--resume", default="")
    args = p.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda")
    out_dir = Path("runs/phase_f_stage2") / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(vars(args), indent=2))

    model = StructDiffV3(
        prior_ckpt=args.prior_ckpt,
        base_dtype=torch.bfloat16,
        attn_rank=args.attn_rank,
    ).to(device)
    lpips_fn = CachedSpatialLPIPS().to(device)

    ds_256 = RealStructureMinedDataset(args.hr_dir, patch_hr=256, scale=4)
    ds_384 = RealStructureMinedDataset(args.hr_dir, patch_hr=384, scale=4)
    dl_256 = DataLoader(
        ds_256,
        batch_size=4,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        drop_last=True,
        worker_init_fn=_worker_init,
    )
    dl_384 = DataLoader(
        ds_384,
        batch_size=2,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        drop_last=True,
        worker_init_fn=_worker_init,
    )
    it_256 = None
    it_384 = None

    opt = torch.optim.AdamW(model.trainable_parameters(), lr=args.lr, weight_decay=1e-4)
    warmup = 150

    def lr_lambda(step_idx: int) -> float:
        if step_idx < warmup:
            return float(step_idx + 1) / float(warmup)
        prog = float(step_idx - warmup) / max(1, args.steps - warmup)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    ema_sd = _clone_nested_sd(model.trainable_state_dict())
    start_step = 1

    if args.resume and Path(args.resume).exists():
        ck = torch.load(args.resume, map_location="cpu", weights_only=True)
        model.load_trainable_state_dict(ck["model"])
        ema_sd = _clone_nested_sd(ck["ema"])
        if "opt" in ck:
            opt.load_state_dict(ck["opt"])
        if "sched" in ck:
            sched.load_state_dict(ck["sched"])
        start_step = int(ck.get("step", 0)) + 1
        print(f"[{args.name}] Resumed from {args.resume} at step {start_step}", flush=True)

    t0 = time.perf_counter()
    model.train()
    for step in range(start_step, args.steps + 1):
        in_phase1 = step <= args.phase1_steps
        grad_accum = 1 if in_phase1 else 2
        if in_phase1 and it_256 is None:
            it_256 = iter(dl_256)
        if (not in_phase1) and it_384 is None:
            it_256 = None
            it_384 = iter(dl_384)

        opt.zero_grad(set_to_none=True)
        m_loss = m_fid = m_lp = m_geo = m_tex = m_dl1 = m_dz = 0.0

        for _ in range(grad_accum):
            if in_phase1:
                try:
                    batch = next(it_256)
                except StopIteration:
                    it_256 = iter(dl_256)
                    batch = next(it_256)
            else:
                try:
                    batch = next(it_384)
                except StopIteration:
                    it_384 = iter(dl_384)
                    batch = next(it_384)

            hr = batch["hr"].to(device, non_blocking=True)
            x_up = batch["x_up"].to(device, non_blocking=True)
            gamma = sample_scalar_gamma()

            with torch.no_grad():
                base = model.extract_base(x_up)
                if gamma == 1.0:
                    x_pisa_ref = base["img_sem_base"]
                else:
                    z_pisa_ref = base["z_pix"] + gamma * (base["z_sem_base"] - base["z_pix"])
                    x_pisa_ref = model._decode_no_grad(z_pisa_ref, x_up)
                gt_st = extract_hr_struct_targets(model.ms_geo, hr)
                m_hr = gt_st["m"]
                d_crack = base["d_crack"]

            out = model.forward_from_base(base, x_up, gamma=gamma, beta=1.0, use_ckpt=True)
            x_out = out["sr"]
            z_out = out["z_out"]
            z_pisa = out["z_pisa"]

            w_pix = (0.20 + 1.60 * m_hr + 1.20 * d_crack * (1.0 - m_hr)).clamp(0.20, 2.0)
            l_fid = (w_pix * (x_out - hr).abs()).mean()
            l_lp = lpips_fn(x_out, hr)

            gx_sr, gy_sr = extract_differentiable_signed_grad(model.ms_geo, x_out)
            l_ori = multi_scale_ori_only_loss(model.ms_geo, x_out, hr)
            l_sgrad = ((0.2 + 2.5 * m_hr) * ((gx_sr - gt_st["gx"]).abs() + (gy_sr - gt_st["gy"]).abs())).mean()
            l_geo = l_ori + 0.35 * l_sgrad

            w_bg = ((1.0 - m_hr) * (1.0 - d_crack)).clamp(0.0, 1.0)
            w_bg_lat = F.adaptive_avg_pool2d(w_bg, z_out.shape[-2:])
            l_tex = (w_bg_lat * (z_out - z_pisa).pow(2)).mean() + 3.5 * (
                w_bg * (high_pass(x_out) - high_pass(x_pisa_ref)).pow(2)
            ).mean()

            loss = (
                args.w_fid * l_fid
                + args.w_lpips * l_lp
                + args.w_geo * l_geo
                + args.w_tex * l_tex
            ) / float(grad_accum)
            loss.backward()
            model.clear_ctx()

            with torch.no_grad():
                dl1 = float((x_pisa_ref - hr).abs().mean() - (x_out - hr).abs().mean())
                dz = float((z_out - z_pisa).abs().mean())
                m_loss += float(loss)
                m_fid += float(l_fid) / grad_accum
                m_lp += float(l_lp) / grad_accum
                m_geo += float(l_geo) / grad_accum
                m_tex += float(l_tex) / grad_accum
                m_dl1 += dl1 / grad_accum
                m_dz += dz / grad_accum

        torch.nn.utils.clip_grad_norm_(model.trainable_parameters(), 1.0)
        opt.step()
        sched.step()

        with torch.no_grad():
            _update_nested_ema(ema_sd, model.trainable_state_dict(), args.ema_decay)

        if step == 1 or step % 200 == 0 or step == args.steps:
            with torch.no_grad():
                a_mean = float(torch.stack([m.alpha.detach().abs() for m in model.struct_attn_modules]).mean())
            res_tag = "256x4" if in_phase1 else "384x2x2"
            dt = time.perf_counter() - t0
            print(
                f"[{args.name} | step {step:4d}/{args.steps} ({res_tag})] "
                f"loss={m_loss:.4f} fid={m_fid:.4f} lp={m_lp:.4f} geo={m_geo:.4f} tex={m_tex:.4f} | "
                f"dL1={m_dl1:+.5f} |dz|={m_dz:.4f} |a|={a_mean:.4f} ({dt:.1f}s)",
                flush=True,
            )

        if step % 800 == 0 or step == args.steps:
            torch.save(
                {
                    "model": model.trainable_state_dict(),
                    "ema": ema_sd,
                    "opt": opt.state_dict(),
                    "sched": sched.state_dict(),
                    "step": step,
                },
                out_dir / "last.pth",
            )

    print(f"[{args.name}] Finished {args.steps} steps in {(time.perf_counter() - t0) / 60.0:.2f} min", flush=True)


if __name__ == "__main__":
    main()
