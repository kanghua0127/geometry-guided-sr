import json
from pathlib import Path

import torch
from torch.nn import functional as F

from ggsr.losses.decoupled_gan_loss import CachedSpatialLPIPS
from ggsr.models.tangent_flow_v2 import FreqSplitTangentContinuationBlock, TangentFlowV2


def dino_feat_grad(dino_ext, img_01: torch.Tensor) -> torch.Tensor:
    h, w = img_01.shape[-2:]
    h_d = max(14, round(h / 14) * 14)
    w_d = max(14, round(w / 14) * 14)
    x = F.interpolate(img_01.float(), size=(h_d, w_d), mode="bilinear", align_corners=False)
    x = ((x - dino_ext.mean.to(x.device)) / dino_ext.std.to(x.device)).to(dtype=dino_ext.dtype)
    toks = dino_ext.dino(pixel_values=x).last_hidden_state[:, 1:, :]
    gh, gw = h_d // 14, w_d // 14
    return toks.permute(0, 2, 1).reshape(img_01.shape[0], toks.shape[-1], gh, gw).float()


def main():
    device = torch.device("cuda")
    torch.manual_seed(42)

    # 1. t <-> -t invariance on FreqSplitTangentContinuationBlock
    ctx_t = {}
    tblock = FreqSplitTangentContinuationBlock(32, ctx_t, d_c=16, offsets=(1.0, 2.0, 4.0)).to(device).eval()
    torch.nn.init.normal_(tblock.out_proj.weight, std=0.1)
    torch.nn.init.normal_(tblock.out_proj.bias, std=0.1)
    torch.nn.init.normal_(tblock.hp_scale, std=0.2)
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
    print(f"FreqSplit t <-> -t invariance diff: {flip_diff:.2e}", flush=True)
    assert flip_diff < 1e-4, f"Sign-flip invariance failed: {flip_diff}"

    # 2. Full TangentFlowV2 checks
    model = TangentFlowV2(
        prior_ckpt="runs/phase_f_stage1/struct_prior_v2/last.pth",
        base_dtype=torch.bfloat16,
        attn_rank=32,
    ).to(device)
    lpips_fn = CachedSpatialLPIPS().to(device)

    n_train = sum(p.numel() for p in model.trainable_parameters())
    train_ptrs = {id(p) for p in model.trainable_parameters()}
    frozen_leak = sum(p.numel() for p in model.parameters() if id(p) not in train_ptrs and p.requires_grad)
    print(f"Trainable params: {n_train / 1e6:.3f}M | frozen_leak={frozen_leak}", flush=True)
    assert frozen_leak == 0, f"Frozen leak: {frozen_leak}"
    assert 2_000_000 <= n_train <= 5_000_000, f"Unexpected param count: {n_train}"

    gate_cfg = json.loads(Path("runs/phase_f_stage2/gate_cfg_selected.json").read_text())["cfg"]

    # 3. Exact Step-0 identity across all knob combinations
    model.eval()
    x_up = torch.rand(1, 3, 256, 256, device=device)
    with torch.no_grad():
        base = model.extract_base(x_up, gate_cfg=gate_cfg)
        d_g0 = float((model.forward_from_base(base, x_up, gamma=0.0, beta=1.0, use_ckpt=False)["sr"] - base["img_pix"]).abs().max())
        d_b0 = float((model.forward_from_base(base, x_up, gamma=1.0, beta=0.0, use_ckpt=False)["sr"] - base["img_sem_base"]).abs().max())
        d_111 = float((model.forward_from_base(base, x_up, gamma=1.0, beta_geo=1.0, beta_vae=1.0, beta_sem=1.0, use_ckpt=False)["sr"] - base["img_sem_base"]).abs().max())
        d_110 = float((model.forward_from_base(base, x_up, gamma=1.0, beta_geo=1.0, beta_vae=1.0, beta_sem=0.0, use_ckpt=False)["sr"] - base["img_sem_base"]).abs().max())
        d_001 = float((model.forward_from_base(base, x_up, gamma=1.0, beta_geo=0.0, beta_vae=0.0, beta_sem=1.0, use_ckpt=False)["sr"] - base["img_sem_base"]).abs().max())
        d_010 = float((model.forward_from_base(base, x_up, gamma=1.0, beta_geo=0.0, beta_vae=1.0, beta_sem=0.0, use_ckpt=False)["sr"] - base["img_sem_base"]).abs().max())

    print(f"Identity diffs: g0={d_g0:.2e} b0={d_b0:.2e} (111)={d_111:.2e} (110)={d_110:.2e} (001)={d_001:.2e} (010)={d_010:.2e}", flush=True)
    for k, v in [("g0", d_g0), ("b0", d_b0), ("111", d_111), ("110", d_110), ("001", d_001), ("010", d_010)]:
        assert v <= 1e-6, f"Step-0 identity failed for {k}: {v}"

    # 4. 2-step gradient wakeup + DINO loss grad check
    model.train()
    opt = torch.optim.AdamW(model.trainable_parameters(), lr=2.5e-4)
    hr = torch.rand(1, 3, 256, 256, device=device)
    with torch.no_grad():
        df_hr = dino_feat_grad(model.prior_net.dino_extractor, hr)

    for step_idx in (1, 2):
        opt.zero_grad(set_to_none=True)
        out = model.forward_from_base(base, x_up, gamma=1.0, beta_geo=1.0, beta_vae=1.0, beta_sem=1.0, use_ckpt=True)
        df_sr = dino_feat_grad(model.prior_net.dino_extractor, out["sr"])
        l_dino = (1.0 - F.cosine_similarity(df_sr, df_hr, dim=1)).mean()
        loss = (out["sr"] - hr).abs().mean() + 0.25 * l_dino
        loss.backward()
        model.clear_ctx()

        zero_u = [i for i, m in enumerate(model.unet_ops) if all((p.grad is None or float(p.grad.abs().max()) == 0.0) for p in m.parameters())]
        zero_v = [i for i, m in enumerate(model.vae_ops) if all((p.grad is None or float(p.grad.abs().max()) == 0.0) for p in m.parameters())]
        zero_a = [i for i, m in enumerate(model.struct_attn_modules) if all((p.grad is None or float(p.grad.abs().max()) == 0.0) for p in m.parameters())]
        tp_grad = sum(float(p.grad.abs().sum()) for p in model.dino_token_proj.parameters() if p.grad is not None)
        print(f"Wakeup step {step_idx}: zero_u={zero_u} zero_v={zero_v} zero_a={len(zero_a)} tp_grad={tp_grad:.3e} l_dino={float(l_dino):.4f}", flush=True)
        if step_idx == 2:
            assert not zero_u and not zero_v and len(zero_a) == 0 and tp_grad > 0.0
        opt.step()

    # Standalone (0,1,0) VAE-only and (0,0,1) Sem-only backward checks
    for tag, bg, bv, bs in [("VAE-only", 0.0, 1.0, 0.0), ("Sem-only", 0.0, 0.0, 1.0)]:
        opt.zero_grad(set_to_none=True)
        osub = model.forward_from_base(base, x_up, gamma=1.0, beta_geo=bg, beta_vae=bv, beta_sem=bs, use_ckpt=True)
        (osub["sr"] - hr).abs().mean().backward()
        model.clear_ctx()
        print(f"Standalone {tag} backward OK!", flush=True)

    # 5. Peak VRAM checks at [4, 256] and [2, 384]
    for bs, sz in [(4, 256), (2, 384)]:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        xb = torch.rand(bs, 3, sz, sz, device=device)
        hb = torch.rand(bs, 3, sz, sz, device=device)
        with torch.no_grad():
            bb = model.extract_base(xb, gate_cfg=gate_cfg)
            df_h = dino_feat_grad(model.prior_net.dino_extractor, hb)
        opt.zero_grad(set_to_none=True)
        ob = model.forward_from_base(bb, xb, gamma=1.0, beta=1.0, use_ckpt=True)
        lb = (ob["sr"] - hb).abs().mean() + lpips_fn(ob["sr"], hb) + 0.25 * (1.0 - F.cosine_similarity(dino_feat_grad(model.prior_net.dino_extractor, ob["sr"]), df_h, dim=1)).mean()
        lb.backward()
        model.clear_ctx()
        peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
        print(f"Peak VRAM [{bs}, 3, {sz}, {sz}]: {peak_gb:.2f} GB", flush=True)
        assert peak_gb <= 18.0, f"Peak VRAM {peak_gb:.2f} GB exceeded 18.0 GB"

    print("ALL TangentFlowV2 UNIT TESTS PASSED!", flush=True)


if __name__ == "__main__":
    main()
