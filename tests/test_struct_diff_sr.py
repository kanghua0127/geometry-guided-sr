import torch

from ggsr.models.struct_diff_sr import StructDiffSR, haar_dwt, haar_idwt


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Exact Haar DWT / IDWT roundtrip
    x = torch.rand(2, 3, 384, 384, device=device)
    ll, lh, hl, hh = haar_dwt(x)
    x_rec = haar_idwt(ll, lh, hl, hh)
    rec_err = float((x - x_rec).abs().max().item())
    assert rec_err < 1e-6, f"Haar roundtrip error {rec_err}"
    print(f"[Haar check] max roundtrip err = {rec_err:.2e}")

    # 2. Load StructDiffSR and check trainable vs frozen params
    model = StructDiffSR(base_dtype=torch.bfloat16, attn_rank=96).to(device)
    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    frozen = [n for n, p in model.named_parameters() if not p.requires_grad]
    n_train = sum(p.numel() for _, p in trainable)
    assert len(model.struct_attn_modules) == 16, f"Expected 16 attn2 procs, got {len(model.struct_attn_modules)}"
    assert len(frozen) > 0
    print(f"[Param check] trainable={n_train/1e6:.3f}M across {len(model.struct_attn_modules)} attn2 layers | frozen_tensors={len(frozen)}")

    # 3. Identity & zero-drift checks at step 0
    torch.manual_seed(42)
    x_up = torch.rand(2, 3, 384, 384, device=device, dtype=torch.float32)
    model.eval()
    with torch.no_grad():
        base = model.extract_base(x_up)
        out_g0 = model.forward_from_base(base, x_up, gamma=0.0, beta=1.0, use_ckpt=False)["sr"]
        diff_g0 = float((out_g0 - base["img_pix"]).abs().max().item())
        assert diff_g0 == 0.0, f"gamma=0 drift: {diff_g0}"

        out_b0 = model.forward_from_base(base, x_up, gamma=1.0, beta=0.0, use_ckpt=False)["sr"]
        diff_b0 = float((out_b0 - base["img_sem_base"]).abs().max().item())
        assert diff_b0 == 0.0, f"beta=0 drift: {diff_b0}"

        out_init = model.forward_from_base(base, x_up, gamma=1.0, beta=1.0, use_ckpt=False)["sr"]
        diff_init = float((out_init - base["img_sem_base"]).abs().max().item())
        assert diff_init < 1e-4, f"Step-0 identity drift too high: {diff_init}"
    print(f"[Identity check] diff(g=0)={diff_g0:.1e}, diff(b=0)={diff_b0:.1e}, diff(init)={diff_init:.2e}")

    # 4. 2 backward steps checking grads across ALL 3 paths + gradient checkpointing + VRAM
    model.train()
    opt = torch.optim.AdamW([p for _, p in trainable], lr=1e-3)
    hr = torch.rand(2, 3, 384, 384, device=device, dtype=torch.float32)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    for step in range(2):
        opt.zero_grad(set_to_none=True)
        out = model.forward_from_base(base, x_up, gamma=1.0, beta=1.0, use_ckpt=True)
        loss = (out["sr"] - hr).abs().mean() + 0.1 * out["d_hf"].abs().mean()
        loss.backward()
        model.clear_ctx()

        for n, p in trainable:
            assert p.grad is not None, f"Missing grad on {n} at step {step}"
            assert torch.isfinite(p.grad).all(), f"Non-finite grad on {n} at step {step}"
        opt.step()

    # Check step 1 (after alpha/zero_proj moved off exact 0) has nonzero grads across all 4 components
    tok_g = float(model.struct_token_enc.net[1].weight.grad.abs().max().item())
    spec_g = float(model.spectral_enc.stem[0].weight.grad.abs().max().item())
    wav_g = float(model.wavelet_head.out_conv.weight.grad.abs().max().item())
    attn_g = min(float(m.alpha.grad.abs().max().item()) for m in model.struct_attn_modules)
    attn_k_g = min(float(m.to_k_struct[0].weight.grad.abs().max().item()) for m in model.struct_attn_modules)
    assert tok_g > 0 and spec_g > 0 and wav_g > 0 and attn_g > 0 and attn_k_g > 0, (
        f"Zero grad detected: tok={tok_g}, spec={spec_g}, wav={wav_g}, attn_alpha={attn_g}, attn_k={attn_k_g}"
    )
    peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3) if device.type == "cuda" else 0.0
    assert peak_gb < 20.0, f"VRAM too high: {peak_gb:.2f} GB"
    print(
        f"[Grad check step 1] tok={tok_g:.2e} | spec={spec_g:.2e} | wav={wav_g:.2e} | "
        f"min_attn_alpha={attn_g:.2e} | min_attn_k={attn_k_g:.2e}"
    )
    print(f"[PASS] StructDiffSR verified! Peak VRAM (batch=2, 384x384) = {peak_gb:.2f} GB")


if __name__ == "__main__":
    main()
