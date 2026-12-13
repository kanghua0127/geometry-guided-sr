import torch

from ggsr.models.pisa_geo_rectifier import PiSAGeoRectifiedSR


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = PiSAGeoRectifiedSR(
        sd21_dir="checkpoints/sd21-base",
        pisa_dir="checkpoints/pisa-sr",
        base_dtype=torch.bfloat16,
    ).to(device)

    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    frozen_names = [n for n, p in model.named_parameters() if not p.requires_grad]
    n_trainable = sum(p.numel() for _, p in trainable)
    assert all(n.startswith("rectifier.") for n, _ in trainable), "Unexpected trainable params outside rectifier!"
    assert len(frozen_names) > 0, "Frozen base must exist!"
    assert 1_000_000 <= n_trainable <= 3_000_000, f"Unexpected trainable count: {n_trainable}"
    print(f"[Param check] trainable={n_trainable/1e6:.3f}M | frozen_tensors={len(frozen_names)}")

    torch.manual_seed(42)
    x_up = torch.rand(2, 3, 512, 512, device=device, dtype=torch.float32)

    # 1. Zero-drift & exact identity checks at step 0
    model.eval()
    with torch.no_grad():
        base = model.extract_pisa_base(x_up)
        out_g0 = model.forward_from_base(base, x_up, gamma=0.0, beta=1.0, use_ckpt=False)
        diff_g0 = float((out_g0["sr"] - base["img_pix"]).abs().max().item())
        assert diff_g0 == 0.0, f"gamma=0 drift nonzero: {diff_g0}"

        out_b0 = model.forward_from_base(base, x_up, gamma=1.0, beta=0.0, use_ckpt=False)
        diff_b0 = float((out_b0["sr"] - base["img_sem"]).abs().max().item())
        assert diff_b0 == 0.0, f"beta=0 drift nonzero: {diff_b0}"

        out_init = model.forward_from_base(base, x_up, gamma=1.0, beta=1.0, use_ckpt=False)
        diff_init = float((out_init["sr"] - base["img_sem"]).abs().max().item())
        assert diff_init == 0.0, f"step-0 identity drift nonzero: {diff_init}"
    print(f"[Identity check] diff(g=0)={diff_g0:.1e}, diff(b=0)={diff_b0:.1e}, diff(init)={diff_init:.1e}")

    # 2. Backward + VRAM check (2 tiny steps so gate_head & geo_stem also receive full grads)
    model.train()
    opt = torch.optim.AdamW(model.rectifier.parameters(), lr=1e-3)
    hr = torch.rand(2, 3, 512, 512, device=device, dtype=torch.float32)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    for step in range(2):
        opt.zero_grad(set_to_none=True)
        out = model.forward_from_base(base, x_up, gamma=1.0, beta=1.0, use_ckpt=True)
        loss = (out["sr"] - hr).abs().mean() + 0.1 * out["delta_z"].abs().mean() + 0.1 * out["g"].abs().mean()
        loss.backward()

        for n, p in trainable:
            assert p.grad is not None, f"Missing grad on {n} at step {step}"
            assert torch.isfinite(p.grad).all(), f"Non-finite grad on {n} at step {step}"

        if step == 0:
            gs_grad = float(model.rectifier.gate_scale.grad.abs().max().item())
            oh_grad = float(model.rectifier.ortho_head.weight.grad.abs().max().item())
            assert gs_grad > 0.0 and oh_grad > 0.0, f"Zero step-0 grads: gate_scale={gs_grad}, ortho={oh_grad}"
        else:
            stem_grad = float(model.rectifier.geo_stem[0].weight.grad.abs().max().item())
            gate_grad = float(model.rectifier.gate_head.weight.grad.abs().max().item())
            oh_grad = float(model.rectifier.ortho_head.weight.grad.abs().max().item())
            assert stem_grad > 0.0 and gate_grad > 0.0 and oh_grad > 0.0, (
                f"Zero step-1 grads: stem={stem_grad}, gate={gate_grad}, ortho={oh_grad}"
            )
            print(f"[Grad check step 1] geo_stem={stem_grad:.3e} | gate_head={gate_grad:.3e} | ortho_head={oh_grad:.3e}")
        opt.step()

    peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3) if device.type == "cuda" else 0.0
    assert peak_gb < 16.0, f"VRAM too high: {peak_gb:.2f} GB"
    print(f"[PASS] All checks passed! Peak VRAM (batch=2, 512x512) = {peak_gb:.2f} GB")


if __name__ == "__main__":
    main()
