import json
from pathlib import Path

import torch
from torch.nn import functional as F

from ggsr.losses.decoupled_gan_loss import CachedSpatialLPIPS
from ggsr.models.struct_diff_v5 import StructDiffV5


def main():
    device = torch.device("cuda")
    torch.manual_seed(42)
    model = StructDiffV5(
        prior_ckpt="runs/phase_f_stage1/struct_prior_v2/last.pth",
        base_dtype=torch.bfloat16,
        attn_rank=96,
    ).to(device)
    lpips_fn = CachedSpatialLPIPS().to(device)

    n_train = sum(p.numel() for p in model.trainable_parameters())
    train_ptrs = {id(p) for p in model.trainable_parameters()}
    frozen_leak = sum(
        p.numel()
        for p in model.parameters()
        if id(p) not in train_ptrs and p.requires_grad
    )
    print(f"Trainable params: {n_train / 1e6:.3f}M | frozen_leak={frozen_leak}", flush=True)
    assert frozen_leak == 0, f"Frozen leak detected: {frozen_leak}"
    assert abs(n_train - 23_595_000) < 500_000, f"Unexpected trainable param count: {n_train}"

    gate_cfg = json.loads(Path("runs/phase_f_stage2/gate_cfg_selected.json").read_text())["cfg"]

    # 1. Exact Step-0 identity tests
    model.eval()
    x_up = torch.rand(1, 3, 256, 256, device=device)
    with torch.no_grad():
        base = model.extract_base(x_up)
        base["g_pix"], base["g_lat"] = model.compute_gate(base, gate_cfg)

        d_g0 = float((model.forward_from_base(base, x_up, gamma=0.0, beta=1.0, use_ckpt=False)["sr"] - base["img_pix"]).abs().max())
        d_b0 = float((model.forward_from_base(base, x_up, gamma=1.0, beta=0.0, use_ckpt=False)["sr"] - base["img_sem_base"]).abs().max())
        d_11 = float((model.forward_from_base(base, x_up, gamma=1.0, beta_pix=1.0, beta_sem=1.0, use_ckpt=False)["sr"] - base["img_sem_base"]).abs().max())
        d_10 = float((model.forward_from_base(base, x_up, gamma=1.0, beta_pix=1.0, beta_sem=0.0, use_ckpt=False)["sr"] - base["img_sem_base"]).abs().max())
        d_01 = float((model.forward_from_base(base, x_up, gamma=1.0, beta_pix=0.0, beta_sem=1.0, use_ckpt=False)["sr"] - base["img_sem_base"]).abs().max())

    print(
        f"Identity diffs: g0={d_g0:.2e} b0={d_b0:.2e} (1,1)={d_11:.2e} (1,0)={d_10:.2e} (0,1)={d_01:.2e}",
        flush=True,
    )
    for name, val in [("g0", d_g0), ("b0", d_b0), ("1,1", d_11), ("1,0", d_10), ("0,1", d_01)]:
        assert val <= 1e-6, f"Step-0 identity failed for {name}: {val}"

    # 2. 2-step gradient wakeup + zero CheckpointError verification
    model.train()
    opt = torch.optim.AdamW(model.trainable_parameters(), lr=1e-3)
    hr = torch.rand(1, 3, 256, 256, device=device)
    with torch.no_grad():
        z_hr = model.vae.encode((hr * 2.0 - 1.0).to(model.base_dtype)).latent_dist.mean.float() * model.scale_f

    for step_idx in (1, 2):
        opt.zero_grad(set_to_none=True)
        out = model.forward_from_base(base, x_up, gamma=1.0, beta_pix=1.0, beta_sem=1.0, use_ckpt=True, gate_mode="dual_attn")
        loss = (out["z_pix_out"] - z_hr).abs().mean() + (out["sr"] - hr).abs().mean()
        loss.backward()
        model.clear_ctx()

        zero_sft = [
            k for k, hd in model.sft_pyramid.sft_heads.items()
            if all((p.grad is None or float(p.grad.abs().max()) == 0.0) for p in hd.parameters())
        ]
        zero_attn = [
            i for i, m in enumerate(model.struct_attn_modules)
            if all((p.grad is None or float(p.grad.abs().max()) == 0.0) for p in m.parameters())
        ]
        tp_grad = sum(float(p.grad.abs().sum()) for p in model.token_proj.parameters() if p.grad is not None)
        dz_p = float(out["dz_pix"].abs().mean())
        dz_s = float(out["dz_sem"].abs().mean())
        print(
            f"Wakeup step {step_idx}: zero_sft={len(zero_sft)} zero_attn={len(zero_attn)} "
            f"tp_grad={tp_grad:.4e} |dz_pix|={dz_p:.4e} |dz_sem|={dz_s:.4e}",
            flush=True,
        )
        if step_idx == 2:
            assert len(zero_sft) == 0, f"Zero grad SFT heads at step 2: {zero_sft}"
            assert len(zero_attn) == 0, f"Zero grad attn2 layers at step 2: {zero_attn}"
            assert tp_grad > 0.0, "Zero grad on token_proj at step 2"
            assert dz_p > 0.0 and dz_s > 0.0, f"Collapsed deltas at step 2: dz_p={dz_p}, dz_s={dz_s}"
        opt.step()

    # 3. Peak VRAM check at [4, 3, 256, 256] and [2, 3, 384, 384]
    for bs, sz in [(4, 256), (2, 384)]:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        xb = torch.rand(bs, 3, sz, sz, device=device)
        hb = torch.rand(bs, 3, sz, sz, device=device)
        with torch.no_grad():
            bb = model.extract_base(xb)
            bb["g_pix"], bb["g_lat"] = model.compute_gate(bb, gate_cfg)
            zb = model.vae.encode((hb * 2.0 - 1.0).to(model.base_dtype)).latent_dist.mean.float() * model.scale_f
        opt.zero_grad(set_to_none=True)
        ob = model.forward_from_base(bb, xb, gamma=1.0, beta=1.0, use_ckpt=True, gate_mode="dual_attn")
        lb = (ob["z_pix_out"] - zb).abs().mean() + (ob["sr"] - hb).abs().mean() + lpips_fn(ob["sr"], hb)
        lb.backward()
        model.clear_ctx()
        peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
        print(f"Peak VRAM [{bs}, 3, {sz}, {sz}]: {peak_gb:.2f} GB", flush=True)
        assert peak_gb <= 19.5, f"Peak VRAM {peak_gb:.2f} GB exceeded 19.5 GB"

    print("ALL StructDiffV5 UNIT TESTS PASSED!", flush=True)


if __name__ == "__main__":
    main()
