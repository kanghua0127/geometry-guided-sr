import torch

from ggsr.models.struct_diff_v3 import StructDiffV3


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = StructDiffV3(
        prior_ckpt="runs/phase_f_stage1/struct_prior_v2/last.pth",
        base_dtype=torch.bfloat16,
        attn_rank=96,
    ).to(device)

    trainable_params = sum(p.numel() for p in model.trainable_parameters())
    frozen_mods = (model.vae, model.unet_pix, model.prior_net)
    frozen_trainable = sum(p.numel() for m in frozen_mods for p in m.parameters() if p.requires_grad)
    attn_param_ids = {id(p) for p in model.struct_attn_modules.parameters()}
    unet_base_trainable = sum(
        p.numel() for p in model.unet_full.parameters() if p.requires_grad and id(p) not in attn_param_ids
    )
    print(
        f"[Param check V3] trainable={trainable_params / 1e6:.3f}M across "
        f"{len(model.struct_attn_modules)} attn2 layers + 9 SFT stages | "
        f"frozen_leak={frozen_trainable + unet_base_trainable}"
    )
    assert 10_000_000 <= trainable_params <= 25_000_000, f"Unexpected trainable params: {trainable_params}"
    assert frozen_trainable == 0 and unet_base_trainable == 0, "Frozen backbone leaked trainable grads"
    assert len(model.struct_attn_modules) == 16

    # Step-0 exact identity check
    x_id = torch.rand(1, 3, 256, 256, device=device)
    with torch.no_grad():
        base_id = model.extract_base(x_id)
        out_g0 = model.forward_from_base(base_id, x_id, gamma=0.0, beta=1.0, use_ckpt=False, gate_mode="dual")["sr"]
        out_b0 = model.forward_from_base(base_id, x_id, gamma=1.0, beta=0.0, use_ckpt=False, gate_mode="dual")["sr"]
        out_init = model.forward_from_base(base_id, x_id, gamma=1.0, beta=1.0, use_ckpt=False, gate_mode="dual")["sr"]
    diff_g0 = float((out_g0 - base_id["img_pix"]).abs().max())
    diff_b0 = float((out_b0 - base_id["img_sem_base"]).abs().max())
    diff_init = float((out_init - base_id["img_sem_base"]).abs().max())
    print(f"[Identity check V3] diff(g=0)={diff_g0:.2e}, diff(b=0)={diff_b0:.2e}, diff(init)={diff_init:.2e}")
    assert diff_g0 == 0.0 and diff_b0 == 0.0 and diff_init < 1e-5

    opt = torch.optim.AdamW(model.trainable_parameters(), lr=2e-4)
    peak_gbs = []
    for step_idx, (sz, bs) in enumerate(((256, 4), (384, 2)), start=1):
        opt.zero_grad(set_to_none=True)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        x = torch.rand(bs, 3, sz, sz, device=device)
        hr = torch.rand(bs, 3, sz, sz, device=device)
        with torch.no_grad():
            base = model.extract_base(x)
        model.train()
        gmode = "none" if step_idx == 1 else "dual_attn"
        out = model.forward_from_base(base, x, gamma=1.0, beta=1.0, use_ckpt=True, gate_mode=gmode)
        loss = (out["sr"] - hr).abs().mean()
        loss.backward()
        model.clear_ctx()

        sft_grads = {
            k: sum(p.grad.abs().mean().item() for p in head.parameters() if p.grad is not None)
            for k, head in model.sft_pyramid.sft_heads.items()
        }
        v_grads = [
            float(m.to_v_struct[-1].weight.grad.abs().mean())
            for m in model.struct_attn_modules
            if m.to_v_struct[-1].weight.grad is not None
        ]
        k_grads = [
            float(m.to_k_struct[-1].weight.grad.abs().mean())
            for m in model.struct_attn_modules
            if m.to_k_struct[-1].weight.grad is not None
        ]
        tok_grad = sum(p.grad.abs().mean().item() for p in model.token_proj.parameters() if p.grad is not None)
        peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3) if device.type == "cuda" else 0.0
        peak_gbs.append(peak_gb)
        min_k = min(k_grads) if k_grads else 0.0
        print(
            f"[Grad check V3 step{step_idx} @ {sz}x{sz} b={bs}] min_sft={min(sft_grads.values()):.2e} | "
            f"v_grads={len(v_grads)}/16 min_v={min(v_grads):.2e} | min_k={min_k:.2e} | "
            f"tok={tok_grad:.2e} | peak={peak_gb:.2f} GB"
        )
        assert len(sft_grads) == 9 and min(sft_grads.values()) > 0
        assert len(v_grads) == 16 and min(v_grads) > 0
        if step_idx == 2:
            assert len(k_grads) == 16 and min_k > 0, "to_k_struct did not wake up on step 2!"
            assert tok_grad > 0, "token_proj did not wake up on step 2!"
        for name, p in model.trainable_named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"Missing/non-finite grad in {name}"
        opt.step()
        assert peak_gb <= 18.0

    # Roundtrip check
    sd = model.trainable_state_dict()
    model.load_trainable_state_dict(sd)
    print(f"[PASS] StructDiffV3 verified! Max Peak VRAM = {max(peak_gbs):.2f} GB")


if __name__ == "__main__":
    main()
