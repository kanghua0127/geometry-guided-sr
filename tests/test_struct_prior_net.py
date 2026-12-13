import torch
from torch.nn import functional as F

from ggsr.models.struct_prior_net import StructPriorPredictorV2, extract_hr_struct_targets


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = StructPriorPredictorV2(dino_dir="checkpoints/dinov2-small").to(device)

    trainable_params = sum(p.numel() for p in model.trainable_parameters())
    dino_trainable = sum(p.numel() for p in model.dino_extractor.parameters() if p.requires_grad)
    print(f"[Param check V2] trainable={trainable_params / 1e6:.3f}M | dino_trainable={dino_trainable}")
    assert 4_000_000 <= trainable_params <= 12_000_000, f"Unexpected param count: {trainable_params}"
    assert dino_trainable == 0, "DINOv2 must remain completely frozen"

    for sz in (256, 384, 512):
        x_up = torch.rand(1, 3, sz, sz, device=device)
        img_pix = torch.rand(1, 3, sz, sz, device=device)
        img_sem = torch.rand(1, 3, sz, sz, device=device)
        with torch.no_grad():
            out = model(x_up, img_pix, img_sem)
        assert out["m"].shape == (1, 1, sz, sz)
        assert out["weights"].shape == (1, 3, sz, sz)
        assert out["dino_hr_pred"].shape == (1, 384, sz // 8, sz // 8)
        assert out["feats"]["f8"].shape == (1, 192, sz // 8, sz // 8)
        assert out["feats"]["f4"].shape == (1, 144, sz // 4, sz // 4)
        assert out["feats"]["f2"].shape == (1, 96, sz // 2, sz // 2)
        assert out["feats"]["f1"].shape == (1, 48, sz, sz)
        for k in ("m", "c2", "s2", "gx", "gy", "edge", "weights", "dino_hr_pred"):
            assert torch.isfinite(out[k]).all(), f"Non-finite output {k} at size {sz}"
    print("[Resolution check V2] 256 / 384 / 512 passed")

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    hr = torch.rand(4, 3, 256, 256, device=device)
    x_up = torch.rand(4, 3, 256, 256, device=device)
    img_pix = torch.rand(4, 3, 256, 256, device=device)
    img_sem = torch.rand(4, 3, 256, 256, device=device)
    target_dino = torch.randn(4, 384, 32, 32, device=device)

    model.train()
    out = model(x_up, img_pix, img_sem)
    gt = extract_hr_struct_targets(model.ms_geo, hr)
    loss = (
        F.binary_cross_entropy_with_logits(out["logit_m"], gt["m"])
        + (out["c2"] - gt["c2"]).abs().mean()
        + (out["gx"] - gt["gx"]).abs().mean()
        + (1.0 - F.cosine_similarity(out["dino_hr_pred"], target_dino, dim=1)).mean()
        + 0.25 * (out["dino_hr_pred"] - target_dino).abs().mean()
    )
    loss.backward()

    fft_gn = sum(p.grad.abs().mean().item() for p in model.enc3[1].parameters() if p.grad is not None)
    attn_gn = sum(p.grad.abs().mean().item() for p in model.global_attn.parameters() if p.grad is not None)
    gate_gn = sum(p.grad.abs().mean().item() for p in model.dino_gate_head.parameters() if p.grad is not None)
    delta_gn = sum(p.grad.abs().mean().item() for p in model.dino_delta_head.parameters() if p.grad is not None)
    sketch_gn = sum(p.grad.abs().mean().item() for p in model.sketch_head.parameters() if p.grad is not None)
    print(
        f"[Grad check V2] fft={fft_gn:.2e} | attn={attn_gn:.2e} | "
        f"dino_gate={gate_gn:.2e} | dino_delta={delta_gn:.2e} | sketch={sketch_gn:.2e}"
    )
    assert fft_gn > 0 and attn_gn > 0 and gate_gn > 0 and delta_gn > 0 and sketch_gn > 0
    for name, p in model.trainable_named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad in {name}"

    peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3) if device.type == "cuda" else 0.0
    assert peak_gb <= 18.0, f"Peak VRAM too high: {peak_gb:.2f} GB"

    sd = model.trainable_state_dict()
    model.load_trainable_state_dict(sd)
    print(f"[PASS] StructPriorPredictorV2 verified! Peak VRAM (batch=4, 256x256) = {peak_gb:.2f} GB")


if __name__ == "__main__":
    main()
