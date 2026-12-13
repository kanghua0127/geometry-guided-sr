import json
from pathlib import Path

import torch

from ggsr.losses.decoupled_gan_loss import CachedSpatialLPIPS
from ggsr.models.tangent_flow_sr import TangentContinuationBlock, TangentFlowSR


def main():
    device = torch.device("cuda")
    torch.manual_seed(42)

    # 1. Sign-flip t <-> -t invariance test on TangentContinuationBlock (with random non-zero weights)
    ctx_t = {}
    tblock = TangentContinuationBlock(32, ctx_t, d_c=16, offsets=(1.0, 2.0, 4.0)).to(device).eval()
    torch.nn.init.normal_(tblock.out_proj.weight, std=0.1)
    torch.nn.init.normal_(tblock.out_proj.bias, std=0.1)
    h_test = torch.randn(2, 32, 32, 32, device=device)
    theta = torch.rand(2, 1, 32, 32, device=device) * 3.14159
    tan_pos = torch.cat([torch.cos(theta), torch.sin(theta)], dim=1)
    c2s2 = torch.cat([torch.cos(2 * theta), torch.sin(2 * theta)], dim=1)
    m_coh = torch.rand(2, 1, 32, 32, device=device)
    r_mask = torch.rand(2, 1, 32, 32, device=device)
    with torch.no_grad():
        ctx_t.update({"tangent": tan_pos, "c2s2": c2s2, "m_coh": m_coh, "r_mask": r_mask, "scale": 1.0})
        y_pos = tblock(h_test)
        ctx_t.update({"tangent": -tan_pos, "c2s2": c2s2, "m_coh": m_coh, "r_mask": r_mask, "scale": 1.0})
        y_neg = tblock(h_test)
        flip_diff = float((y_pos - y_neg).abs().max())
    print(f"Sign-flip t <-> -t invariance diff: {flip_diff:.2e}", flush=True)
    assert flip_diff < 1e-4, f"Sign-flip invariance failed: {flip_diff}"

    # 2. Full TangentFlowSR checks
    model = TangentFlowSR(
        prior_ckpt="runs/phase_f_stage1/struct_prior_v2/last.pth",
        base_dtype=torch.bfloat16,
    ).to(device)
    lpips_fn = CachedSpatialLPIPS().to(device)

    n_train = sum(p.numel() for p in model.trainable_parameters())
    train_ptrs = {id(p) for p in model.trainable_parameters()}
    frozen_leak = sum(p.numel() for p in model.parameters() if id(p) not in train_ptrs and p.requires_grad)
    print(f"Trainable params: {n_train / 1e6:.3f}M | frozen_leak={frozen_leak}", flush=True)
    assert frozen_leak == 0, f"Frozen leak detected: {frozen_leak}"
    assert 1_000_000 <= n_train <= 4_000_000, f"Unexpected param budget: {n_train}"

    gate_cfg = json.loads(Path("runs/phase_f_stage2/gate_cfg_selected.json").read_text())["cfg"]

    # 3. Exact Step-0 identity
    model.eval()
    x_up = torch.rand(1, 3, 256, 256, device=device)
    with torch.no_grad():
        base = model.extract_base(x_up, gate_cfg=gate_cfg)
        d_g0 = float((model.forward_from_base(base, x_up, gamma=0.0, beta=1.0, use_ckpt=False)["sr"] - base["img_pix"]).abs().max())
        d_b0 = float((model.forward_from_base(base, x_up, gamma=1.0, beta=0.0, use_ckpt=False)["sr"] - base["img_sem_base"]).abs().max())
        d_11 = float((model.forward_from_base(base, x_up, gamma=1.0, beta_unet=1.0, beta_vae=1.0, use_ckpt=False)["sr"] - base["img_sem_base"]).abs().max())
        d_10 = float((model.forward_from_base(base, x_up, gamma=1.0, beta_unet=1.0, beta_vae=0.0, use_ckpt=False)["sr"] - base["img_sem_base"]).abs().max())
        d_01 = float((model.forward_from_base(base, x_up, gamma=1.0, beta_unet=0.0, beta_vae=1.0, use_ckpt=False)["sr"] - base["img_sem_base"]).abs().max())

    print(f"Identity diffs: g0={d_g0:.2e} b0={d_b0:.2e} (1,1)={d_11:.2e} (1,0)={d_10:.2e} (0,1)={d_01:.2e}", flush=True)
    for k, v in [("g0", d_g0), ("b0", d_b0), ("1,1", d_11), ("1,0", d_10), ("0,1", d_01)]:
        assert v <= 1e-6, f"Step-0 identity failed for {k}: {v}"

    # 4. 2-step gradient wakeup on (1,1) and (0,1) VAE-only standalone
    model.train()
    opt = torch.optim.AdamW(model.trainable_parameters(), lr=3e-4)
    hr = torch.rand(1, 3, 256, 256, device=device)
    for step_idx in (1, 2):
        opt.zero_grad(set_to_none=True)
        out = model.forward_from_base(base, x_up, gamma=1.0, beta_unet=1.0, beta_vae=1.0, use_ckpt=True)
        loss = (out["sr"] - hr).abs().mean()
        loss.backward()
        model.clear_ctx()

        zero_u = [i for i, m in enumerate(model.unet_ops) if all((p.grad is None or float(p.grad.abs().max()) == 0.0) for p in m.parameters())]
        zero_v = [i for i, m in enumerate(model.vae_ops) if all((p.grad is None or float(p.grad.abs().max()) == 0.0) for p in m.parameters())]
        print(f"Wakeup step {step_idx} (1,1): zero_unet_ops={zero_u} zero_vae_ops={zero_v}", flush=True)
        if step_idx == 2:
            assert len(zero_u) == 0, f"Zero grad unet_ops: {zero_u}"
            assert len(zero_v) == 0, f"Zero grad vae_ops: {zero_v}"
        opt.step()

    # Check (0, 1) VAE-only standalone checkpoint backward
    opt.zero_grad(set_to_none=True)
    out_v = model.forward_from_base(base, x_up, gamma=1.0, beta_unet=0.0, beta_vae=1.0, use_ckpt=True)
    (out_v["sr"] - hr).abs().mean().backward()
    model.clear_ctx()
    zero_v_only = [i for i, m in enumerate(model.vae_ops) if all((p.grad is None or float(p.grad.abs().max()) == 0.0) for p in m.parameters())]
    print(f"Standalone VAE-only (0,1) zero_vae_ops={zero_v_only}", flush=True)
    assert len(zero_v_only) == 0, f"Zero grad vae_ops in (0,1): {zero_v_only}"

    # 5. Peak VRAM check at [4, 3, 256, 256] and [2, 3, 384, 384]
    for bs, sz in [(4, 256), (2, 384)]:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        xb = torch.rand(bs, 3, sz, sz, device=device)
        hb = torch.rand(bs, 3, sz, sz, device=device)
        with torch.no_grad():
            bb = model.extract_base(xb, gate_cfg=gate_cfg)
        opt.zero_grad(set_to_none=True)
        ob = model.forward_from_base(bb, xb, gamma=1.0, beta=1.0, use_ckpt=True)
        lb = (ob["sr"] - hb).abs().mean() + lpips_fn(ob["sr"], hb)
        lb.backward()
        model.clear_ctx()
        peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
        print(f"Peak VRAM [{bs}, 3, {sz}, {sz}]: {peak_gb:.2f} GB", flush=True)
        assert peak_gb <= 18.0, f"Peak VRAM {peak_gb:.2f} GB exceeded 18.0 GB"

    print("ALL TangentFlowSR UNIT TESTS PASSED!", flush=True)


if __name__ == "__main__":
    main()
