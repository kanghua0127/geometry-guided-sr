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
from torch.nn import functional as F
from torch.utils.data import DataLoader

from ggsr.losses.decoupled_gan_loss import CachedSpatialLPIPS
from ggsr.models.struct_diff_v3 import StructDiffV3, extract_differentiable_signed_grad
from ggsr.models.struct_prior_net import extract_hr_struct_targets
from train_pisa_geo_rectifier import high_pass, multi_scale_ori_only_loss, sample_scalar_gamma
from train_struct_diff_v3 import (
    RealStructureMinedDataset,
    _clone_nested_sd,
    _update_nested_ema,
    _worker_init,
)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="struct_diff_v4")
    p.add_argument("--hr-dir", default="data/DIV2K_full/DIV2K_train_HR")
    p.add_argument("--prior-ckpt", default="runs/phase_f_stage1/struct_prior_v2/last.pth")
    p.add_argument("--init-ckpt", default="runs/phase_f_stage2/struct_diff_v3/last.pth")
    p.add_argument("--patch-hr", type=int, default=384)
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--ema-decay", type=float, default=0.995)
    p.add_argument("--w-fid", type=float, default=0.35)
    p.add_argument("--w-lpips", type=float, default=0.55)
    p.add_argument("--w-geo", type=float, default=0.30)
    p.add_argument("--w-reg", type=float, default=0.10)
    p.add_argument("--attn-rank", type=int, default=96)
    p.add_argument("--gate-json", default="runs/phase_f_stage2/gate_cfg_selected.json")
    p.add_argument("--gate-mode", default="dual_attn")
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

    ck_init = torch.load(args.init_ckpt, map_location="cpu", weights_only=True)
    model.load_trainable_state_dict(ck_init["ema"])
    ema_sd = _clone_nested_sd(ck_init["ema"])

    gate_cfg = json.loads(Path(args.gate_json).read_text())["cfg"]
    print(f"[{args.name}] Using gate cfg {gate_cfg} with gate_mode={args.gate_mode}", flush=True)
    (out_dir / "gate_cfg.json").write_text(json.dumps({"cfg": gate_cfg, "gate_mode": args.gate_mode}, indent=2))

    ds = RealStructureMinedDataset(args.hr_dir, patch_hr=args.patch_hr, scale=4)
    dl = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        drop_last=True,
        worker_init_fn=_worker_init,
    )
    it = iter(dl)

    opt = torch.optim.AdamW(model.trainable_parameters(), lr=args.lr, weight_decay=1e-4)
    warmup = 80

    def lr_lambda(step_idx: int) -> float:
        if step_idx < warmup:
            return float(step_idx + 1) / float(warmup)
        prog = float(step_idx - warmup) / max(1, args.steps - warmup)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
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
        opt.zero_grad(set_to_none=True)
        m_loss = m_fid = m_lp = m_geo = m_sharp = m_reg = m_dl1 = m_dz = 0.0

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
                base = model.extract_base(x_up)
                base["g_pix"], base["g_lat"] = model.compute_gate(base, gate_cfg)
                if gamma == 1.0:
                    x_pisa_ref = base["img_sem_base"]
                else:
                    z_pisa_ref = base["z_pix"] + gamma * (base["z_sem_base"] - base["z_pix"])
                    x_pisa_ref = model._decode_no_grad(z_pisa_ref, x_up)
                gt_st = extract_hr_struct_targets(model.ms_geo, hr)
                m_hr = gt_st["m"]

            out = model.forward_from_base(base, x_up, gamma=gamma, beta=1.0, use_ckpt=True, gate_mode=args.gate_mode)
            x_out = out["sr"]
            z_out = out["z_out"]
            z_pisa = out["z_pisa"]

            l_fid = ((0.15 + 0.85 * m_hr) * (x_out - hr).abs()).mean()
            l_lp = lpips_fn(x_out, hr)

            l_ori = multi_scale_ori_only_loss(model.ms_geo, x_out, hr)
            gx_sr, gy_sr = extract_differentiable_signed_grad(model.ms_geo, x_out)
            l_sgrad = ((0.2 + 2.0 * m_hr) * ((gx_sr - gt_st["gx"]).abs() + (gy_sr - gt_st["gy"]).abs())).mean()

            y_sr = (x_out.float() * model.ms_geo.luma).sum(1, keepdim=True)
            y_hr = (hr.float() * model.ms_geo.luma).sum(1, keepdim=True)
            hp_sr = high_pass(y_sr)
            hp_hr = high_pass(y_hr)
            rms_sr = torch.sqrt(F.avg_pool2d(hp_sr.pow(2), 8) + 1e-6)
            rms_hr = torch.sqrt(F.avg_pool2d(hp_hr.pow(2), 8) + 1e-6)
            m_8 = F.avg_pool2d(m_hr, 8)
            l_rms = (m_8 * (rms_sr - rms_hr).abs()).sum() / (m_8.sum() + 1e-4)

            with torch.amp.autocast("cuda", enabled=False):
                z_sr = torch.fft.rfft2((m_hr * hp_sr).float(), norm="ortho")
                z_hr = torch.fft.rfft2((m_hr * hp_hr).float(), norm="ortho")
                ap_sr = torch.log1p(torch.sqrt(z_sr.real.pow(2) + z_sr.imag.pow(2) + 1e-8))
                ap_hr = torch.log1p(torch.sqrt(z_hr.real.pow(2) + z_hr.imag.pow(2) + 1e-8))
                l_fft = (ap_sr - ap_hr).abs().mean()
            l_sharp = l_rms + 0.5 * l_fft
            l_geo = l_ori + 0.25 * l_sgrad + 1.20 * l_sharp

            m_lat = F.adaptive_avg_pool2d(m_hr, z_out.shape[-2:])
            l_reg = ((1.0 - m_lat) * (z_out - z_pisa).pow(2)).mean()

            loss = (
                args.w_fid * l_fid
                + args.w_lpips * l_lp
                + args.w_geo * l_geo
                + args.w_reg * l_reg
            ) / float(args.grad_accum)
            loss.backward()
            model.clear_ctx()

            with torch.no_grad():
                dl1 = float((x_pisa_ref - hr).abs().mean() - (x_out - hr).abs().mean())
                dz = float((z_out - z_pisa).abs().mean())
                m_loss += float(loss)
                m_fid += float(l_fid) / args.grad_accum
                m_lp += float(l_lp) / args.grad_accum
                m_geo += float(l_geo) / args.grad_accum
                m_sharp += float(l_sharp) / args.grad_accum
                m_reg += float(l_reg) / args.grad_accum
                m_dl1 += dl1 / args.grad_accum
                m_dz += dz / args.grad_accum

        torch.nn.utils.clip_grad_norm_(model.trainable_parameters(), 1.0)
        opt.step()
        sched.step()

        with torch.no_grad():
            _update_nested_ema(ema_sd, model.trainable_state_dict(), args.ema_decay)

        if step == 1 or step % 150 == 0 or step == args.steps:
            with torch.no_grad():
                a_mean = float(torch.stack([m.alpha.detach().abs() for m in model.struct_attn_modules]).mean())
            dt = time.perf_counter() - t0
            print(
                f"[{args.name} | step {step:4d}/{args.steps}] "
                f"loss={m_loss:.4f} fid={m_fid:.4f} lp={m_lp:.4f} geo={m_geo:.4f} sharp={m_sharp:.4f} reg={m_reg:.4f} | "
                f"dL1={m_dl1:+.5f} |dz|={m_dz:.4f} |a|={a_mean:.4f} ({dt:.1f}s)",
                flush=True,
            )

        if step % 500 == 0 or step == args.steps:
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
