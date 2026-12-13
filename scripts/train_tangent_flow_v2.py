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
from ggsr.models.struct_diff_v3 import extract_differentiable_signed_grad
from ggsr.models.struct_prior_net import extract_hr_struct_targets
from ggsr.models.tangent_flow_v2 import TangentFlowV2
from train_pisa_geo_rectifier import high_pass, multi_scale_ori_only_loss, sample_scalar_gamma
from train_struct_diff_v3 import (
    RealStructureMinedDataset,
    _clone_nested_sd,
    _update_nested_ema,
    _worker_init,
)


def dino_feat_grad(dino_ext, img_01: torch.Tensor) -> torch.Tensor:
    h, w = img_01.shape[-2:]
    h_d = max(14, round(h / 14) * 14)
    w_d = max(14, round(w / 14) * 14)
    x = F.interpolate(img_01.float(), size=(h_d, w_d), mode="bilinear", align_corners=False)
    x = ((x - dino_ext.mean.to(x.device)) / dino_ext.std.to(x.device)).to(dtype=dino_ext.dtype)
    toks = dino_ext.dino(pixel_values=x).last_hidden_state[:, 1:, :]
    gh, gw = h_d // 14, w_d // 14
    return toks.permute(0, 2, 1).reshape(img_01.shape[0], toks.shape[-1], gh, gw).float()


def sample_tf2_betas() -> tuple[float, float, float]:
    """Sample (beta_geo, beta_vae, beta_sem) with modality dropout."""
    u = random.random()
    if u < 0.50:
        return 1.0, 1.0, 1.0
    if u < 0.65:
        return 0.65, 0.65, 0.65
    if u < 0.80:
        b = random.uniform(0.45, 1.15)
        return b, b, b
    if u < 0.90:
        return 1.0, 1.0, 0.0
    return 0.0, 0.0, 1.0


def _make_loader(hr_dir: str, patch_hr: int, batch_size: int) -> DataLoader:
    ds = RealStructureMinedDataset(hr_dir, patch_hr=patch_hr, scale=4)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        drop_last=True,
        worker_init_fn=_worker_init,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="tangent_flow_v2")
    p.add_argument("--hr-dir", default="data/DIV2K_full/DIV2K_train_HR")
    p.add_argument("--prior-ckpt", default="runs/phase_f_stage1/struct_prior_v2/last.pth")
    p.add_argument("--steps", type=int, default=2400)
    p.add_argument("--phase1-steps", type=int, default=1400)
    p.add_argument("--lr", type=float, default=2.5e-4)
    p.add_argument("--ema-decay", type=float, default=0.996)
    p.add_argument("--w-lpips", type=float, default=0.60)
    p.add_argument("--w-dino", type=float, default=0.25)
    p.add_argument("--w-geo", type=float, default=0.35)
    p.add_argument("--w-bg", type=float, default=0.15)
    p.add_argument("--attn-rank", type=int, default=32)
    p.add_argument("--gate-json", default="runs/phase_f_stage2/gate_cfg_selected.json")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--resume", default="")
    args = p.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda")
    out_dir = Path("runs/phase_i_tangent") / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(vars(args), indent=2))

    gate_cfg = json.loads(Path(args.gate_json).read_text())["cfg"]
    (out_dir / "gate_cfg.json").write_text(json.dumps({"cfg": gate_cfg}, indent=2))
    print(f"[{args.name}] gate_cfg={gate_cfg}", flush=True)

    model = TangentFlowV2(
        prior_ckpt=args.prior_ckpt,
        base_dtype=torch.bfloat16,
        attn_rank=args.attn_rank,
    ).to(device)
    lpips_fn = CachedSpatialLPIPS().to(device)
    n_train = sum(p.numel() for p in model.trainable_parameters())
    print(f"[{args.name}] Trainable params: {n_train / 1e6:.3f}M", flush=True)

    opt = torch.optim.AdamW(model.trainable_parameters(), lr=args.lr, weight_decay=1e-4)
    warmup = 100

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

    dl = None
    it = None
    cur_phase = None

    t0 = time.perf_counter()
    model.train()
    for step in range(start_step, args.steps + 1):
        in_phase1 = step <= args.phase1_steps
        phase_tag = "256x4" if in_phase1 else "384x2x2"
        grad_accum = 1 if in_phase1 else 2

        if cur_phase != phase_tag:
            cur_phase = phase_tag
            it = None
            dl = _make_loader(args.hr_dir, patch_hr=256 if in_phase1 else 384, batch_size=4 if in_phase1 else 2)
            it = iter(dl)
            print(f"[{args.name} | step {step}] Switched DataLoader to {phase_tag}", flush=True)

        opt.zero_grad(set_to_none=True)
        m_loss = m_lp = m_dino = m_geo = m_sharp = m_bg = m_dl1 = m_dz = m_dx = 0.0

        for _ in range(grad_accum):
            try:
                batch = next(it)
            except StopIteration:
                it = iter(dl)
                batch = next(it)

            hr = batch["hr"].to(device, non_blocking=True)
            x_up = batch["x_up"].to(device, non_blocking=True)
            gamma = sample_scalar_gamma()
            bg, bv, bs = sample_tf2_betas()

            with torch.no_grad():
                base = model.extract_base(x_up, gate_cfg=gate_cfg)
                if gamma == 1.0:
                    x_pisa_ref = base["img_sem_base"]
                else:
                    z_pisa_ref = base["z_pix"] + gamma * (base["z_sem_base"] - base["z_pix"])
                    x_pisa_ref = model._decode_no_grad(z_pisa_ref, x_up)
                gt_st = extract_hr_struct_targets(model.ms_geo, hr)
                m_hr = gt_st["m"]
                df_hr = dino_feat_grad(model.prior_net.dino_extractor, hr)
                y_pisa_ref = (x_pisa_ref.float() * model.ms_geo.luma).sum(1, keepdim=True)
                hp_pisa_ref = high_pass(y_pisa_ref)

            out = model.forward_from_base(
                base,
                x_up,
                gamma=gamma,
                beta_geo=bg,
                beta_vae=bv,
                beta_sem=bs,
                use_ckpt=True,
            )
            x_out = out["sr"]
            z_out = out["z_out"]
            z_pisa = out["z_pisa"]

            l_lp = lpips_fn(x_out, hr)
            df_sr = dino_feat_grad(model.prior_net.dino_extractor, x_out)
            l_dino = (1.0 - F.cosine_similarity(df_sr, df_hr, dim=1)).mean()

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
            l_rms_asym = (m_8 * (2.5 * F.relu(rms_hr - rms_sr) + 0.5 * F.relu(rms_sr - rms_hr))).sum() / (
                m_8.sum() + 1e-4
            )

            with torch.amp.autocast("cuda", enabled=False):
                z_sr_fft = torch.fft.rfft2((m_hr * hp_sr).float(), norm="ortho")
                z_hr_fft = torch.fft.rfft2((m_hr * hp_hr).float(), norm="ortho")
                ap_sr = torch.log1p(torch.sqrt(z_sr_fft.real.pow(2) + z_sr_fft.imag.pow(2) + 1e-8))
                ap_hr = torch.log1p(torch.sqrt(z_hr_fft.real.pow(2) + z_hr_fft.imag.pow(2) + 1e-8))
                l_fft = (ap_sr - ap_hr).abs().mean()
            l_sharp = l_rms_asym + 0.5 * l_fft
            l_geo = l_ori + 0.25 * l_sgrad + 0.90 * l_sharp + 0.30 * (m_hr * (x_out - hr).abs()).mean()

            l_bg = ((1.0 - m_hr) * (x_out - x_pisa_ref).abs()).mean() + 2.0 * (
                (1.0 - m_hr) * (hp_sr - hp_pisa_ref).pow(2)
            ).mean()

            loss = (
                args.w_lpips * l_lp + args.w_dino * l_dino + args.w_geo * l_geo + args.w_bg * l_bg
            ) / float(grad_accum)
            loss.backward()
            model.clear_ctx()

            with torch.no_grad():
                dl1 = float((x_pisa_ref - hr).abs().mean() - (x_out - hr).abs().mean())
                dz = float((z_out - z_pisa).abs().mean())
                dx_struct = float((m_hr * (x_out - x_pisa_ref).abs()).sum() / (m_hr.sum() + 1e-4))
                m_loss += float(loss)
                m_lp += float(l_lp) / grad_accum
                m_dino += float(l_dino) / grad_accum
                m_geo += float(l_geo) / grad_accum
                m_sharp += float(l_sharp) / grad_accum
                m_bg += float(l_bg) / grad_accum
                m_dl1 += dl1 / grad_accum
                m_dz += dz / grad_accum
                m_dx += dx_struct / grad_accum

        torch.nn.utils.clip_grad_norm_(model.trainable_parameters(), 1.0)
        opt.step()
        sched.step()

        with torch.no_grad():
            _update_nested_ema(ema_sd, model.trainable_state_dict(), args.ema_decay)

        if step == 1 or step % 150 == 0 or step == args.phase1_steps or step == args.steps:
            with torch.no_grad():
                a_mean = float(torch.stack([m.alpha.detach().abs() for m in model.struct_attn_modules]).mean())
            dt = time.perf_counter() - t0
            print(
                f"[{args.name} | step {step:4d}/{args.steps} ({phase_tag})] "
                f"loss={m_loss:.4f} lp={m_lp:.4f} dino={m_dino:.4f} geo={m_geo:.4f} sharp={m_sharp:.4f} bg={m_bg:.4f} | "
                f"dL1={m_dl1:+.5f} |dz|={m_dz:.4f} |dx_st|={m_dx:.4f} |a|={a_mean:.4f} ({dt:.1f}s)",
                flush=True,
            )

        if step % 600 == 0 or step == args.phase1_steps or step == args.steps:
            payload = {
                "model": model.trainable_state_dict(),
                "ema": ema_sd,
                "opt": opt.state_dict(),
                "sched": sched.state_dict(),
                "step": step,
            }
            torch.save(payload, out_dir / "last.pth")
            if step == args.phase1_steps:
                torch.save(payload, out_dir / f"step_{step}.pth")

    print(f"[{args.name}] Finished {args.steps} steps in {(time.perf_counter() - t0) / 60.0:.2f} min", flush=True)


if __name__ == "__main__":
    main()
