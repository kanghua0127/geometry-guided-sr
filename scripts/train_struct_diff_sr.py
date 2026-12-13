import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from ggsr.losses.decoupled_gan_loss import (
    CachedSpatialLPIPS,
    PatchGANDiscriminator,
    discriminator_loss,
    generator_gan_loss,
)
from ggsr.models.struct_diff_sr import StructDiffSR, haar_dwt
from train_pisa_geo_rectifier import MixedPiSADataset, high_pass, multi_scale_ori_only_loss, sample_scalar_gamma


def compute_dwt_hf(x: torch.Tensor) -> torch.Tensor:
    _, lh, hl, hh = haar_dwt(x.float())
    return torch.cat([lh, hl, hh], dim=1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="struct_diff_v1")
    p.add_argument("--hr-dir", default="data/DIV2K_full/DIV2K_train_HR")
    p.add_argument("--patch-hr", type=int, default=384)
    p.add_argument("--steps", type=int, default=800)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--lr-d", type=float, default=1e-4)
    p.add_argument("--d-warmup", type=int, default=100)
    p.add_argument("--w-l1", type=float, default=0.50)
    p.add_argument("--w-lpips", type=float, default=0.35)
    p.add_argument("--w-dwt", type=float, default=0.30)
    p.add_argument("--w-ori", type=float, default=0.15)
    p.add_argument("--w-tex", type=float, default=0.25)
    p.add_argument("--w-dhf-tex", type=float, default=1.0)
    p.add_argument("--w-gan", type=float, default=0.02)
    p.add_argument("--attn-rank", type=int, default=96)
    p.add_argument("--seed", type=int, default=2026)
    args = p.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda")
    out_dir = Path("runs/phase_e_struct") / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(vars(args), indent=2))

    model = StructDiffSR(base_dtype=torch.bfloat16, attn_rank=args.attn_rank).to(device)
    lpips_fn = CachedSpatialLPIPS().to(device)
    disc = PatchGANDiscriminator(in_chans=3, base_ch=64).to(device)

    ds = MixedPiSADataset(args.hr_dir, patch_hr=args.patch_hr, scale=4)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
    it = iter(dl)

    alpha_params = [p for n, p in model.named_parameters() if p.requires_grad and n.endswith(".alpha")]
    other_params = [p for n, p in model.named_parameters() if p.requires_grad and not n.endswith(".alpha")]
    opt_g = torch.optim.AdamW(
        [
            {"params": other_params, "lr": args.lr},
            {"params": alpha_params, "lr": args.lr * 5.0},
        ],
        weight_decay=1e-4,
    )
    opt_d = torch.optim.AdamW(disc.parameters(), lr=args.lr_d, betas=(0.9, 0.99), weight_decay=1e-4)

    warmup = min(50, max(10, args.steps // 16))

    def lr_lambda(step_idx: int) -> float:
        if step_idx < warmup:
            return float(step_idx + 1) / float(warmup)
        prog = float(step_idx - warmup) / max(1, args.steps - warmup)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched_g = torch.optim.lr_scheduler.LambdaLR(opt_g, lr_lambda)
    sched_d = torch.optim.lr_scheduler.LambdaLR(opt_d, lr_lambda)

    t0 = time.perf_counter()
    stats = {"loss": [], "l1": [], "lp": [], "dwt": [], "ori": [], "gan": [], "d_loss": [], "dl1": []}

    for step in range(1, args.steps + 1):
        model.train()
        disc.train()
        opt_g.zero_grad(set_to_none=True)
        for p_d in disc.parameters():
            p_d.requires_grad_(False)

        micro_batches = []
        g_loss_val = 0.0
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
                if gamma == 1.0:
                    x_pisa_ref = base["img_sem_base"]
                else:
                    z_pisa = base["z_pix"] + gamma * (base["z_sem_base"] - base["z_pix"])
                    x_pisa_ref = model._decode_no_grad(z_pisa, x_up)
                hf_hr = compute_dwt_hf(hr)
                m_hr, _, _ = model.ms_geo.extract_hr_geometry_field(hr)
                m_hr_h2 = F.avg_pool2d(m_hr, 2)

            out = model.forward_from_base(base, x_up, gamma=gamma, beta=1.0, use_ckpt=True)
            x_out = out["sr"]
            micro_batches.append((hr, x_out.detach()))

            l_l1 = (x_out - hr).abs().mean()
            l_lp = lpips_fn(x_out, hr)
            l_dwt = (m_hr_h2 * (compute_dwt_hf(x_out) - hf_hr).abs()).mean()
            l_ori = multi_scale_ori_only_loss(model.ms_geo, x_out, hr)
            l_dhf_tex = ((1.0 - m_hr_h2) * out["d_hf"].pow(2)).mean()
            l_tex = 0.65 * (
                (out["z_out"] - out["z_pisa"]).pow(2).mean()
                + 4.0 * ((1.0 - m_hr) * (high_pass(x_out) - high_pass(x_pisa_ref)).pow(2)).mean()
            )

            gan_scale = 1.0 if step > args.d_warmup else 0.0
            if gan_scale > 0.0:
                l_gan = generator_gan_loss(disc(x_out))
            else:
                l_gan = x_out.new_zeros(())

            loss_g = (
                args.w_l1 * l_l1
                + args.w_lpips * l_lp
                + args.w_dwt * l_dwt
                + args.w_ori * l_ori
                + args.w_tex * l_tex
                + args.w_dhf_tex * l_dhf_tex
                + args.w_gan * gan_scale * l_gan
            ) / float(args.grad_accum)
            loss_g.backward()
            model.clear_ctx()

            g_loss_val += float(loss_g.detach().item())
            with torch.no_grad():
                dl1 = float(((x_pisa_ref - hr).abs().mean() - (x_out - hr).abs().mean()).item())
            stats["l1"].append(float(l_l1.detach().item()))
            stats["lp"].append(float(l_lp.detach().item()))
            stats["dwt"].append(float(l_dwt.detach().item()))
            stats["ori"].append(float(l_ori.detach().item()))
            stats["gan"].append(float(l_gan.detach().item()))
            stats["dl1"].append(dl1)

        stats["loss"].append(g_loss_val)
        torch.nn.utils.clip_grad_norm_(alpha_params + other_params, 1.0)
        opt_g.step()
        sched_g.step()

        # Update PatchGAN discriminator
        for p_d in disc.parameters():
            p_d.requires_grad_(True)
        opt_d.zero_grad(set_to_none=True)
        d_val = 0.0
        for hr_mb, fake_mb in micro_batches:
            l_d = discriminator_loss(disc(hr_mb), disc(fake_mb)) / float(args.grad_accum)
            l_d.backward()
            d_val += float(l_d.detach().item())
        torch.nn.utils.clip_grad_norm_(disc.parameters(), 1.0)
        opt_d.step()
        sched_d.step()
        stats["d_loss"].append(d_val)

        if step % 50 == 0 or step == 1:
            elapsed = time.perf_counter() - t0
            mean_alpha = float(np.mean([abs(float(torch.tanh(m.alpha).item())) for m in model.struct_attn_modules]))
            dhf_norm = float(out["d_hf"].detach().abs().mean().item())
            print(
                f"[{args.name} | step {step:4d}/{args.steps}] "
                f"loss={np.mean(stats['loss'][-50:]):.4f} "
                f"l1={np.mean(stats['l1'][-100:]):.4f} "
                f"lp={np.mean(stats['lp'][-100:]):.4f} "
                f"dwt={np.mean(stats['dwt'][-100:]):.4f} "
                f"ori={np.mean(stats['ori'][-100:]):.4f} "
                f"gan={np.mean(stats['gan'][-100:]):.3f} "
                f"D={np.mean(stats['d_loss'][-50:]):.3f} "
                f"dL1={np.mean(stats['dl1'][-100:]):+.5f} "
                f"|a|={mean_alpha:.4f} |dhf|={dhf_norm:.4f} "
                f"({elapsed:.1f}s)",
                flush=True,
            )

        if step % 400 == 0 or step == args.steps:
            ckpt = {
                "step": step,
                "args": vars(args),
                "model": model.trainable_state_dict(),
                "disc": disc.state_dict(),
            }
            torch.save(ckpt, out_dir / "last.pth")
            if step == args.steps:
                torch.save(ckpt, out_dir / f"step_{step}.pth")

    print(f"[{args.name}] Finished {args.steps} steps in {(time.perf_counter() - t0)/60.0:.2f} min", flush=True)


if __name__ == "__main__":
    main()
