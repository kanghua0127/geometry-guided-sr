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
from ggsr.losses.geometry_perceptual import StructureTensorGeoLoss
from ggsr.metrics.image_quality import quality, uint8
from ggsr.metrics.structure_quality import edge_f1, orientation_mae
from ggsr.models.dat_wrapper import DATWrapper
from ggsr.models.swinir_wrapper import GeometryGuidedSwinIR, backbone as build_swinir_backbone
from ggsr.utils.seed import seed_all


VAL_SUBSET_IDS = ["0801", "0802", "0803", "0804", "0808", "0812", "0814", "0820"]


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
def quick_validate(model, backbone_name: str, val_pairs, device: torch.device, lpips_fn, dists_fn):
    model.eval()
    rows = []
    for key, hr_path, lr_path in val_pairs:
        lr_t = load_rgb_tensor(lr_path)[None].to(device)
        hr_t = load_rgb_tensor(hr_path)
        if backbone_name == "swinir":
            sr_t = official_swinir_forward(model, lr_t)[0]
        else:
            sr_t = model(lr_t)[0]
        q = quality(sr_t, hr_t)
        sr_u8 = torch.from_numpy((uint8(sr_t) / 255.0).astype(np.float32).transpose(2, 0, 1))[None].to(device)
        hr_u8 = hr_t[None].to(device)
        lp = float(lpips_fn(sr_u8, hr_u8).item())
        ds = float(dists_fn(sr_u8, hr_u8).item())
        sr_np = sr_u8[0].cpu().numpy().transpose(1, 2, 0)
        hr_np = hr_t.numpy().transpose(1, 2, 0)
        ef1 = edge_f1(sr_np.mean(-1), hr_np.mean(-1))
        omae = orientation_mae(sr_np, hr_np)
        rows.append(
            {
                "id": key,
                "y_psnr": q["y_psnr"],
                "y_ssim": q["y_ssim"],
                "lpips": lp,
                "dists": ds,
                "edge_f1": ef1,
                "orientation_mae": omae,
            }
        )
    model.train()
    agg = {}
    for k in ("y_psnr", "y_ssim", "lpips", "dists", "edge_f1", "orientation_mae"):
        vals = [r[k] for r in rows if r[k] is not None]
        agg[k] = float(np.mean(vals)) if vals else None
    return agg


def main():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--backbone", default="swinir", choices=["swinir", "dat"])
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--hr-dir", default="data/DIV2K_full/DIV2K_train_HR")
    p.add_argument("--lr-dir", default="data/DIV2K_full/DIV2K_train_LR_bicubic/X4")
    p.add_argument("--val-hr-dir", default="data/DIV2K_full/DIV2K_valid_HR")
    p.add_argument("--val-lr-dir", default="data/DIV2K_full/DIV2K_valid_LR_bicubic/X4")
    p.add_argument("--out-dir", default="runs/ntire2026/train")
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--patch", type=int, default=48)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--min-lr", type=float, default=1e-6)
    p.add_argument("--lambda-lpips", type=float, default=0.0)
    p.add_argument("--lambda-dists", type=float, default=0.0)
    p.add_argument("--lambda-geo", type=float, default=0.0)
    p.add_argument("--ori-weight", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--val-every", type=int, default=1000)
    p.add_argument("--save-every", type=int, default=1000)
    p.add_argument("--bf16", action="store_true")
    args = p.parse_args()

    seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    out = Path(args.out_dir) / args.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(args), indent=2))

    if args.backbone == "swinir":
        ckpt = args.checkpoint or "checkpoints/pretrained/001_classicalSR_DIV2K_s48w8_SwinIR-M_x4.pth"
        model = GeometryGuidedSwinIR(build_swinir_backbone(ckpt, tiny=False), kind="none").to(device)
    else:
        ckpt = args.checkpoint or "checkpoints/pretrained/DAT_x4.safetensors"
        model = DATWrapper(checkpoint=ckpt, tile=256, tile_overlap=32).to(device)

    model.train()
    for param in model.parameters():
        param.requires_grad_(True)

    import pyiqa

    lpips_loss_fn = pyiqa.create_metric("lpips", device=device, as_loss=True) if args.lambda_lpips > 0 else None
    dists_loss_fn = pyiqa.create_metric("dists", device=device, as_loss=True) if args.lambda_dists > 0 else None
    lpips_eval_fn = pyiqa.create_metric("lpips", device=device, as_loss=False)
    dists_eval_fn = pyiqa.create_metric("dists", device=device, as_loss=False)
    geo_loss_fn = StructureTensorGeoLoss(ori_weight=args.ori_weight).to(device) if args.lambda_geo > 0 else None

    for fn in (lpips_loss_fn, dists_loss_fn):
        if fn is not None:
            fn.eval()
            for param in fn.parameters():
                param.requires_grad_(False)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.min_lr)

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

    val_pairs = [x for x in pair_files(args.val_hr_dir, args.val_lr_dir) if x[0] in VAL_SUBSET_IDS]
    data_iter = iter(loader)

    train_log = out / "train.jsonl"
    val_log = out / "val.jsonl"
    if train_log.exists():
        train_log.unlink()
    if val_log.exists():
        val_log.unlink()

    use_bf16 = args.bf16 and device.type == "cuda"

    for step in range(1, args.steps + 1):
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            batch = next(data_iter)

        lr = batch["lr"].to(device, non_blocking=True)
        hr = batch["hr"].to(device, non_blocking=True)

        opt.zero_grad(set_to_none=True)
        t0 = time.perf_counter()

        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            pred = model(lr)
            loss_l1 = (pred - hr).abs().mean()

        pred_fp32 = pred.float().clamp(0.0, 1.0)
        hr_fp32 = hr.float()
        loss = loss_l1.float()

        loss_lp = 0.0
        if lpips_loss_fn is not None:
            lp_val = lpips_loss_fn(pred_fp32, hr_fp32).mean()
            loss = loss + args.lambda_lpips * lp_val
            loss_lp = float(lp_val.detach())

        loss_ds = 0.0
        if dists_loss_fn is not None:
            ds_val = dists_loss_fn(pred_fp32, hr_fp32).mean()
            loss = loss + args.lambda_dists * ds_val
            loss_ds = float(ds_val.detach())

        loss_geo_val = 0.0
        geo_parts = {}
        if geo_loss_fn is not None:
            g_val, geo_parts = geo_loss_fn(pred_fp32, hr_fp32)
            loss = loss + args.lambda_geo * g_val
            loss_geo_val = float(g_val.detach())

        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite loss at step {step}: {loss}")

        loss.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        opt.step()
        sched.step()

        dt = time.perf_counter() - t0
        row = {
            "step": step,
            "lr": float(opt.param_groups[0]["lr"]),
            "total": float(loss.detach()),
            "l1": float(loss_l1.detach()),
            "lpips": loss_lp,
            "dists": loss_ds,
            "geo": loss_geo_val,
            "grad_norm": grad_norm,
            "sec": dt,
            **geo_parts,
        }
        with train_log.open("a") as f:
            f.write(json.dumps(row) + "\n")

        if step % args.log_every == 0 or step == 1:
            print(f"[{args.name}] step {step}/{args.steps} l1={row['l1']:.5f} lpips={row['lpips']:.4f} geo={row['geo']:.5f} total={row['total']:.5f} ({dt:.2f}s)", flush=True)

        if step % args.val_every == 0 or step == args.steps:
            val_metrics = quick_validate(model, args.backbone, val_pairs, device, lpips_eval_fn, dists_eval_fn)
            vrow = {"step": step, **val_metrics}
            with val_log.open("a") as f:
                f.write(json.dumps(vrow) + "\n")
            print(f"[{args.name} VAL@{step}] {vrow}", flush=True)

        if step % args.save_every == 0 or step == args.steps:
            ckpt_obj = {
                "step": step,
                "backbone": args.backbone,
                "model": model.state_dict(),
                "args": vars(args),
            }
            torch.save(ckpt_obj, out / "last.pth")


if __name__ == "__main__":
    main()
