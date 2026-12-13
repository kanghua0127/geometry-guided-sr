import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from ggsr.data.paired_sr import pair_files
from ggsr.data.real_degradation import RealDegradSRDataset
from ggsr.losses.decoupled_gan_loss import (
    CachedSpatialLPIPS,
    MultiScaleGeoLoss,
    PatchGANDiscriminator,
    discriminator_loss,
    generator_gan_loss,
)
from ggsr.metrics.image_quality import quality, uint8
from ggsr.models.geo_ctrl_diff import GeoCtrlDiff
from ggsr.utils.seed import seed_all


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def load_rgb_tensor(path: Path) -> torch.Tensor:
    arr = np.array(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr.transpose(2, 0, 1).copy())


@torch.no_grad()
def _fast_ori_mae(sr_u8_t: torch.Tensor, hr_t: torch.Tensor, ms_geo: MultiScaleGeoLoss) -> float:
    y_sr = (sr_u8_t.float() * ms_geo.luma).sum(1, keepdim=True)
    y_hr = (hr_t.float() * ms_geo.luma).sum(1, keepdim=True)
    _, c2s, s2s, _ = ms_geo._stats_from_luma(y_sr)
    _, c2h, s2h, conf = ms_geo._stats_from_luma(y_hr)
    ang_s = 0.5 * torch.atan2(s2s, c2s)
    ang_h = 0.5 * torch.atan2(s2h, c2h)
    diff = (ang_s - ang_h).abs() % torch.pi
    diff = torch.minimum(diff, torch.pi - diff) * (180.0 / torch.pi)
    mask = conf > 0.25
    if not mask.any():
        return 0.0
    return float(diff[mask].mean().item())


@torch.no_grad()
def quick_urban_val(model: GeoCtrlDiff, pairs, device, lpips_metric, ms_geo: MultiScaleGeoLoss, stage: int):
    model.eval()
    gammas = (0.0,) if stage == 1 else (0.0, 1.0)
    out_summary = {}
    for g_val in gammas:
        rows = []
        for _, hp, lp in pairs:
            lr = load_rgb_tensor(lp)[None].to(device)
            hr = load_rgb_tensor(hp)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                sr = model.infer_tiled(lr, gamma=g_val, tile_lr=128, overlap_lr=16)[0].float().clamp(0.0, 1.0)
            q = quality(sr.cpu(), hr)
            sr_u8 = torch.from_numpy((uint8(sr) / 255.0).astype(np.float32).transpose(2, 0, 1))[None].to(device)
            lp_v = float(lpips_metric(sr_u8, hr[None].to(device)).item())
            om = _fast_ori_mae(sr_u8, hr[None].to(device), ms_geo)
            rows.append({"y_psnr": q["y_psnr"], "lpips": lp_v, "orientation_mae": om})
        out_summary[f"g{g_val:.1f}"] = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
    model.train()
    return out_summary


def save_checkpoint(model: GeoCtrlDiff, step: int, args, out_path: Path):
    trainable_keys = {n for n, p in model.named_parameters() if p.requires_grad}
    # Always save both stage-1 and stage-2 added modules cleanly (skip huge frozen SD weights)
    added_sd = {}
    for n, p in model.state_dict().items():
        if any(
            k in n
            for k in (
                "pix_A",
                "pix_B",
                "sem_A",
                "sem_B",
                "skip_convs",
                "geo_predictor",
                "geo_mlps",
                "head_scale",
            )
        ):
            added_sd[n] = p.detach().cpu()
    torch.save(
        {
            "step": step,
            "stage": args.stage,
            "mode": args.mode,
            "beta": args.beta,
            "use_geo_attn": args.use_geo_attn,
            "lora_rank": args.lora_rank,
            "model": added_sd,
            "args": vars(args),
        },
        out_path,
    )


def main():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--stage", type=int, required=True, choices=[1, 2])
    p.add_argument("--mode", default="spatial", choices=["spatial", "global"])
    p.add_argument("--beta", type=float, default=0.75)
    p.add_argument("--use-geo-attn", action="store_true")
    p.add_argument("--resume-anchor", default=None)
    p.add_argument("--sd-dir", default="checkpoints/sd-turbo")
    p.add_argument("--hr-dir", default="data/DIV2K_full/DIV2K_train_HR")
    p.add_argument("--urban-hr-dir", default="data/Urban100_RealDeg/HR")
    p.add_argument("--urban-lr-dir", default="data/Urban100_RealDeg/LR_x4")
    p.add_argument("--out-dir", default="runs/phase_c/train")
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--patch-hr", type=int, default=384)
    p.add_argument("--lora-rank", type=int, default=16)
    p.add_argument("--lr-g", type=float, default=1e-4)
    p.add_argument("--min-lr-g", type=float, default=1e-5)
    p.add_argument("--lr-d", type=float, default=5e-5)
    p.add_argument("--min-lr-d", type=float, default=5e-6)
    p.add_argument("--d-warmup", type=int, default=100)
    p.add_argument("--lambda-l1", type=float, default=1.0)
    p.add_argument("--lambda-lpips", type=float, default=0.05)
    p.add_argument("--lambda-gan", type=float, default=0.0)
    p.add_argument("--lambda-geo", type=float, default=0.15)
    p.add_argument("--lambda-distill", type=float, default=0.25)
    p.add_argument("--alpha-lpips", type=float, default=0.0)
    p.add_argument("--alpha-gan", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--val-every", type=int, default=750)
    p.add_argument("--bf16", action="store_true")
    args = p.parse_args()

    if args.stage == 2 and not args.resume_anchor:
        raise ValueError("--resume-anchor is required for stage 2")

    seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    out = Path(args.out_dir) / args.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(args), indent=2))

    model = GeoCtrlDiff(
        sd_dir=args.sd_dir,
        mode=args.mode,
        beta=args.beta,
        use_geo_attn=args.use_geo_attn,
        lora_rank=args.lora_rank,
        gradient_checkpointing=True,
    )
    if args.resume_anchor:
        missing, unexpected = model.load_stage1_anchor(args.resume_anchor)
        print(f"[{args.name}] loaded anchor {args.resume_anchor} | missing={len(missing)} unexpected={len(unexpected)}", flush=True)

    model.set_training_stage(args.stage)
    model = model.to(device)
    if args.bf16 and device.type == "cuda":
        model.cast_frozen_dtype(torch.bfloat16)
    model.train()

    trainable_g = [p for p in model.parameters() if p.requires_grad]
    print(f"[{args.name}] stage={args.stage} trainable G params: {sum(p.numel() for p in trainable_g):,}", flush=True)

    use_gan = args.stage == 2 and args.lambda_gan > 0.0
    disc = PatchGANDiscriminator().to(device) if use_gan else None
    if disc is not None:
        disc.train()
        opt_d = torch.optim.AdamW(disc.parameters(), lr=args.lr_d, betas=(0.9, 0.99), weight_decay=0.0)
        sched_d = torch.optim.lr_scheduler.CosineAnnealingLR(opt_d, T_max=args.steps, eta_min=args.min_lr_d)
    else:
        opt_d = sched_d = None

    spatial_lpips = CachedSpatialLPIPS().to(device)
    ms_geo = MultiScaleGeoLoss().to(device)

    opt_g = torch.optim.AdamW(trainable_g, lr=args.lr_g, weight_decay=0.0)
    sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=args.steps, eta_min=args.min_lr_g)

    ds = RealDegradSRDataset(args.hr_dir, patch_hr=args.patch_hr, scale=4, augment=True)
    gen = torch.Generator()
    gen.manual_seed(args.seed)
    loader = DataLoader(
        ds,
        batch_size=args.batch,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
        worker_init_fn=seed_worker,
        generator=gen,
        persistent_workers=(args.num_workers > 0),
    )
    data_iter = iter(loader)
    gamma_gen = torch.Generator(device="cpu").manual_seed(args.seed + 77)
    urban_subset = pair_files(args.urban_hr_dir, args.urban_lr_dir)[:8]

    train_log = out / "train.jsonl"
    if train_log.exists():
        train_log.unlink()

    use_bf16 = args.bf16 and device.type == "cuda"

    for step in range(1, args.steps + 1):
        t0 = time.perf_counter()
        acc_l1 = acc_lp = acc_geo = acc_dist = acc_gan = acc_d = 0.0
        cached_preds = []

        opt_g.zero_grad(set_to_none=True)
        if disc is not None:
            for p_d in disc.parameters():
                p_d.requires_grad_(False)

        for _ in range(args.grad_accum):
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(loader)
                batch = next(data_iter)

            lr = batch["lr"].to(device, non_blocking=True)
            hr = batch["hr"].to(device, non_blocking=True)
            b_sz = lr.shape[0]
            if args.stage == 1:
                gamma_vec = torch.zeros(b_sz, device=device)
                sw = torch.ones(b_sz, device=device)
            else:
                half = b_sz // 2
                rand_g = 0.25 + 0.75 * torch.rand(b_sz - half, generator=gamma_gen)
                gamma_vec = torch.cat([torch.ones(half), rand_g], dim=0).to(device)
                sw = gamma_vec

            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                pred, geo_hr = model(lr, gamma=gamma_vec, return_geo=True)
            pred_fp32 = pred.float().clamp(0.0, 1.0)
            hr_fp32 = hr.float()
            geo_fp32 = geo_hr.float()

            if use_gan:
                cached_preds.append((pred_fp32.detach(), hr_fp32))

            loss_l1 = (pred.float() - hr_fp32).abs().mean()
            loss_g = args.lambda_l1 * loss_l1

            m_hr, c2_hr, s2_hr = ms_geo.extract_hr_geometry_field(hr_fp32)
            g_loss, m_geo, _ = ms_geo(pred_fp32, hr_fp32, sample_weights=sw)
            if args.lambda_geo > 0.0:
                loss_g = loss_g + args.lambda_geo * g_loss

            l_dist_m = (geo_fp32[:, 0:1] - m_hr).abs().mean()
            l_dist_ori = (m_hr * ((geo_fp32[:, 1:2] - c2_hr).abs() + (geo_fp32[:, 2:3] - s2_hr).abs())).sum() / (
                m_hr.sum() + 1e-6
            )
            l_dist = l_dist_m + 0.5 * l_dist_ori
            if args.lambda_distill > 0.0:
                loss_g = loss_g + args.lambda_distill * l_dist

            m_for_decouple = m_geo if (args.stage == 2 and args.mode == "spatial") else None
            lp_per = spatial_lpips(
                pred_fp32, hr_fp32, m_geo=m_for_decouple, alpha_lpips=args.alpha_lpips, reduction="none"
            )
            lp_weighted = (sw * lp_per).mean()
            loss_g = loss_g + args.lambda_lpips * lp_weighted

            g_gan_val = 0.0
            if use_gan and step > args.d_warmup:
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    pred_fake = disc(pred_fp32)
                gan_per = generator_gan_loss(
                    pred_fake.float(), m_geo=m_for_decouple, alpha_gan=args.alpha_gan, reduction="none"
                )
                g_gan = (sw * gan_per).mean()
                loss_g = loss_g + args.lambda_gan * g_gan
                g_gan_val = float(g_gan.detach())

            if not torch.isfinite(loss_g):
                raise FloatingPointError(f"Non-finite loss_g at step {step}: {loss_g}")
            (loss_g / args.grad_accum).backward()

            acc_l1 += float(loss_l1.detach()) / args.grad_accum
            acc_lp += float(lp_weighted.detach()) / args.grad_accum
            acc_geo += float(g_loss.detach()) / args.grad_accum
            acc_dist += float(l_dist.detach()) / args.grad_accum
            acc_gan += g_gan_val / args.grad_accum

        grad_norm_g = float(torch.nn.utils.clip_grad_norm_(trainable_g, 1.0))
        opt_g.step()
        sched_g.step()

        if disc is not None:
            for p_d in disc.parameters():
                p_d.requires_grad_(True)
            opt_d.zero_grad(set_to_none=True)
            for p_det, hr_ref in cached_preds:
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    pred_real = disc(hr_ref)
                    pred_fake_det = disc(p_det)
                d_loss = discriminator_loss(pred_real.float(), pred_fake_det.float()) / len(cached_preds)
                if not torch.isfinite(d_loss):
                    raise FloatingPointError(f"Non-finite d_loss at step {step}: {d_loss}")
                d_loss.backward()
                acc_d += float(d_loss.detach())
            torch.nn.utils.clip_grad_norm_(disc.parameters(), 1.0)
            opt_d.step()
            sched_d.step()

        dt = time.perf_counter() - t0
        row = {
            "step": step,
            "l1": acc_l1,
            "lpips": acc_lp,
            "geo": acc_geo,
            "distill": acc_dist,
            "g_gan": acc_gan,
            "d_loss": acc_d,
            "grad_g": grad_norm_g,
            "sec": dt,
        }
        with train_log.open("a") as f:
            f.write(json.dumps(row) + "\n")

        if step % args.log_every == 0 or step == 1:
            print(
                f"[{args.name}] step {step}/{args.steps} l1={acc_l1:.5f} lp={acc_lp:.4f} "
                f"geo={acc_geo:.4f} dist={acc_dist:.4f} g_gan={acc_gan:.4f} d={acc_d:.4f} ({dt:.2f}s)",
                flush=True,
            )

        if step % args.val_every == 0 or step == args.steps:
            val_m = quick_urban_val(model, urban_subset, device, spatial_lpips, ms_geo, args.stage)
            print(f"[{args.name} URBAN8_REAL@{step}] {val_m}", flush=True)
            save_checkpoint(model, step, args, out / "last.pth")


if __name__ == "__main__":
    main()
