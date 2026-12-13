import argparse
import json
import os
import random
import time
from pathlib import Path

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from ggsr.data.paired_sr import PairedSR, pair_files
from ggsr.losses.decoupled_gan_loss import (
    MultiScaleGeoLoss,
    PatchGANDiscriminator,
    PlainGradientLoss,
    SpatialLPIPSLoss,
    discriminator_loss,
    generator_gan_loss,
)
from ggsr.metrics.image_quality import quality, uint8
from ggsr.metrics.structure_quality import edge_f1, orientation_mae
from ggsr.models.swinir_wrapper import GeometryGuidedSwinIR, backbone as build_swinir_backbone
from ggsr.utils.seed import seed_all


def official_swinir_forward(model, lr):
    h, w = lr.shape[-2:]
    hp = (h // 8 + 1) * 8 - h
    wp = (w // 8 + 1) * 8 - w
    lr_pad = torch.cat([lr, lr.flip(2)], 2)[:, :, : h + hp, :]
    lr_pad = torch.cat([lr_pad, lr_pad.flip(3)], 3)[:, :, :, : w + wp]
    return model(lr_pad)[:, :, : h * 4, : w * 4]


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def load_rgb_tensor(path: Path) -> torch.Tensor:
    arr = np.array(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr.transpose(2, 0, 1).copy())


@torch.no_grad()
def quick_urban_val(model, pairs, device, lpips_eval):
    model.eval()
    rows = []
    for key, hp, lp in pairs:
        lr = load_rgb_tensor(lp)[None].to(device)
        hr = load_rgb_tensor(hp)
        sr = official_swinir_forward(model, lr)[0]
        q = quality(sr, hr)
        sr_u8 = torch.from_numpy((uint8(sr) / 255.0).astype(np.float32).transpose(2, 0, 1))[None].to(device)
        lp_v = float(lpips_eval(sr_u8, hr[None].to(device)).item())
        sr_np = sr_u8[0].cpu().numpy().transpose(1, 2, 0)
        hr_np = hr.numpy().transpose(1, 2, 0)
        om = orientation_mae(sr_np, hr_np)
        rows.append({"y_psnr": q["y_psnr"], "lpips": lp_v, "orientation_mae": om})
    model.train()
    return {k: float(np.mean([r[k] for r in rows if r[k] is not None])) for k in rows[0]}


def main():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--hr-dir", default="data/DIV2K_full/DIV2K_train_HR")
    p.add_argument("--lr-dir", default="data/DIV2K_full/DIV2K_train_LR_bicubic/X4")
    p.add_argument("--urban-hr-dir", default="data/Urban100/HR")
    p.add_argument("--urban-lr-dir", default="data/Urban100/LR_bicubic_X4")
    p.add_argument("--out-dir", default="runs/phase_a/train")
    p.add_argument("--steps", type=int, default=2500)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--patch", type=int, default=48)
    p.add_argument("--lr-g", type=float, default=3e-5)
    p.add_argument("--min-lr-g", type=float, default=2e-6)
    p.add_argument("--lr-d", type=float, default=1e-4)
    p.add_argument("--min-lr-d", type=float, default=1e-5)
    p.add_argument("--d-warmup", type=int, default=200)
    p.add_argument("--lambda-l1", type=float, default=1.0)
    p.add_argument("--lambda-lpips", type=float, default=0.15)
    p.add_argument("--lambda-gan", type=float, default=0.015)
    p.add_argument("--lambda-geo", type=float, default=0.0)
    p.add_argument("--alpha-lpips", type=float, default=0.0)
    p.add_argument("--alpha-gan", type=float, default=0.0)
    p.add_argument("--geo-mode", default="none", choices=["none", "plain_grad", "ms_geo"])
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--log-every", type=int, default=125)
    p.add_argument("--val-every", type=int, default=1250)
    p.add_argument("--bf16", action="store_true")
    args = p.parse_args()

    seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    out = Path(args.out_dir) / args.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(args), indent=2))

    ckpt = "checkpoints/pretrained/001_classicalSR_DIV2K_s48w8_SwinIR-M_x4.pth"
    model = GeometryGuidedSwinIR(build_swinir_backbone(ckpt, tiny=False), kind="none").to(device)
    model.train()
    for param in model.parameters():
        param.requires_grad_(True)

    disc = PatchGANDiscriminator().to(device)
    disc.train()

    import pyiqa

    spatial_lpips = SpatialLPIPSLoss(device=device).to(device)
    lpips_eval = pyiqa.create_metric("lpips", device=device, as_loss=False)
    ms_geo = MultiScaleGeoLoss().to(device)
    plain_grad = PlainGradientLoss().to(device)

    opt_g = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr_g, weight_decay=0.0)
    opt_d = torch.optim.AdamW(disc.parameters(), lr=args.lr_d, betas=(0.9, 0.99), weight_decay=0.0)
    sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=args.steps, eta_min=args.min_lr_g)
    sched_d = torch.optim.lr_scheduler.CosineAnnealingLR(opt_d, T_max=args.steps, eta_min=args.min_lr_d)

    ds = PairedSR(args.hr_dir, args.lr_dir, patch=args.patch, augment=True)
    g = torch.Generator()
    g.manual_seed(args.seed)
    loader = DataLoader(
        ds,
        batch_size=args.batch,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
        worker_init_fn=seed_worker,
        generator=g,
        persistent_workers=(args.num_workers > 0),
    )
    data_iter = iter(loader)

    urban_subset = pair_files(args.urban_hr_dir, args.urban_lr_dir)[:8]
    train_log = out / "train.jsonl"
    if train_log.exists():
        train_log.unlink()

    use_bf16 = args.bf16 and device.type == "cuda"

    for step in range(1, args.steps + 1):
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            batch = next(data_iter)

        lr = batch["lr"].to(device, non_blocking=True)
        hr = batch["hr"].to(device, non_blocking=True)
        t0 = time.perf_counter()

        # 1. Forward G
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            pred = model(lr)
        pred_fp32 = pred.float().clamp(0.0, 1.0)
        hr_fp32 = hr.float()

        # 2. Update D
        for p_d in disc.parameters():
            p_d.requires_grad_(True)
        opt_d.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            pred_real = disc(hr_fp32)
            pred_fake_det = disc(pred_fp32.detach())
        d_loss = discriminator_loss(pred_real.float(), pred_fake_det.float())
        if not torch.isfinite(d_loss):
            raise FloatingPointError(f"Non-finite d_loss at step {step}: {d_loss}")
        d_loss.backward()
        torch.nn.utils.clip_grad_norm_(disc.parameters(), 1.0)
        opt_d.step()
        sched_d.step()

        # 3. Update G
        for p_d in disc.parameters():
            p_d.requires_grad_(False)
        opt_g.zero_grad(set_to_none=True)

        loss_l1 = (pred.float() - hr_fp32).abs().mean()
        loss_g = args.lambda_l1 * loss_l1

        m_geo = None
        geo_val = 0.0
        geo_stats = {}
        if args.geo_mode == "ms_geo":
            g_loss, m_geo, geo_stats = ms_geo(pred_fp32, hr_fp32)
            loss_g = loss_g + args.lambda_geo * g_loss
            geo_val = float(g_loss.detach())
        elif args.geo_mode == "plain_grad":
            g_loss = plain_grad(pred_fp32, hr_fp32)
            loss_g = loss_g + args.lambda_geo * g_loss
            geo_val = float(g_loss.detach())

        lp_val = spatial_lpips(pred_fp32, hr_fp32, m_geo=m_geo, alpha_lpips=args.alpha_lpips)
        loss_g = loss_g + args.lambda_lpips * lp_val

        g_gan_val = 0.0
        if step > args.d_warmup and args.lambda_gan > 0:
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                pred_fake = disc(pred_fp32)
            g_gan = generator_gan_loss(pred_fake.float(), m_geo=m_geo, alpha_gan=args.alpha_gan)
            loss_g = loss_g + args.lambda_gan * g_gan
            g_gan_val = float(g_gan.detach())

        if not torch.isfinite(loss_g):
            raise FloatingPointError(f"Non-finite loss_g at step {step}: {loss_g}")
        loss_g.backward()
        grad_norm_g = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        opt_g.step()
        sched_g.step()

        dt = time.perf_counter() - t0
        row = {
            "step": step,
            "l1": float(loss_l1.detach()),
            "lpips": float(lp_val.detach()),
            "geo": geo_val,
            "g_gan": g_gan_val,
            "d_loss": float(d_loss.detach()),
            "grad_g": grad_norm_g,
            "sec": dt,
            **geo_stats,
        }
        with train_log.open("a") as f:
            f.write(json.dumps(row) + "\n")

        if step % args.log_every == 0 or step == 1:
            print(
                f"[{args.name}] step {step}/{args.steps} l1={row['l1']:.5f} lp={row['lpips']:.4f} "
                f"geo={row['geo']:.4f} g_gan={row['g_gan']:.4f} d={row['d_loss']:.4f} ({dt:.2f}s)",
                flush=True,
            )

        if step % args.val_every == 0 or step == args.steps:
            val_m = quick_urban_val(model, urban_subset, device, lpips_eval)
            print(f"[{args.name} URBAN8@{step}] {val_m}", flush=True)
            torch.save({"step": step, "model": model.state_dict(), "args": vars(args)}, out / "last.pth")


if __name__ == "__main__":
    main()
