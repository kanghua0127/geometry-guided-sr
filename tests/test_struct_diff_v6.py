import json
from pathlib import Path

import torch

from ggsr.losses.decoupled_gan_loss import CachedSpatialLPIPS
from ggsr.models.struct_diff_v6 import StructDiffV6


def main():
    device = torch.device("cuda")
    torch.manual_seed(42)
    model = StructDiffV6(
        prior_ckpt="runs/phase_f_stage1/struct_prior_v2/last.pth",
        base_dtype=torch.bfloat16,
        attn_rank=96,
    ).to(device)
    lpips_fn = CachedSpatialLPIPS().to(device)

    n_train = sum(p.numel() for p in model.trainable_parameters())
    train_ptrs = {id(p) for p in model.trainable_parameters()}
    frozen_leak = sum(p.numel() for p in model.parameters() if id(p) not in train_ptrs and p.requires_grad)
    print(f"Trainable params: {n_train / 1e6:.3f}M | frozen_leak={frozen_leak}", flush=True)
    assert frozen_leak == 0, f"Frozen leak: {frozen_leak}"
    assert n_train < 22_000_000, f"Expected <22M params after removing up0..up3 SFT heads, got {n_train}"
    assert list(model.sft_pyramid.sft_heads.keys()) == ["down0", "down1", "down2", "down3", "mid"]

    gate_cfg = json.loads(Path("runs/phase_f_stage2/gate_cfg_selected.json").read_text())["cfg"]

    # 1. Exact Step-0 identity before warm-start
    model.eval()
    x_up = torch.rand(1, 3, 256, 256, device=device)
    with torch.no_grad():
        base = model.extract_base(x_up)
        base["g_pix"], base["g_lat"] = model.compute_gate(base, gate_cfg)
        d_g0 = float((model.forward_from_base(base, x_up, gamma=0.0, beta=1.0, use_ckpt=False)["sr"] - base["img_pix"]).abs().max())
        d_b0 = float((model.forward_from_base(base, x_up, gamma=1.0, beta=0.0, use_ckpt=False)["sr"] - base["img_sem_base"]).abs().max())
        d_11 = float((model.forward_from_base(base, x_up, gamma=1.0, beta_sft=1.0, beta_attn=1.0, use_ckpt=False)["sr"] - base["img_sem_base"]).abs().max())
        d_10 = float((model.forward_from_base(base, x_up, gamma=1.0, beta_sft=1.0, beta_attn=0.0, use_ckpt=False)["sr"] - base["img_sem_base"]).abs().max())
        d_01 = float((model.forward_from_base(base, x_up, gamma=1.0, beta_sft=0.0, beta_attn=1.0, use_ckpt=False)["sr"] - base["img_sem_base"]).abs().max())

    print(f"Identity diffs: g0={d_g0:.2e} b0={d_b0:.2e} (1,1)={d_11:.2e} (1,0)={d_10:.2e} (0,1)={d_01:.2e}", flush=True)
    for k, v in [("g0", d_g0), ("b0", d_b0), ("1,1", d_11), ("1,0", d_10), ("0,1", d_01)]:
        assert v <= 1e-6, f"Step-0 identity failed for {k}: {v}"

    # 2. Warm-start from v4 EMA check
    sd_v4 = torch.load("runs/phase_f_stage2/struct_diff_v4/last.pth", map_location="cpu", weights_only=True)["ema"]
    model.load_from_v4_ema(sd_v4)
    model.to(device)
    print("load_from_v4_ema succeeded with 0 missing/unexpected keys!", flush=True)

    # 3. 2-step backward wakeup + zero CheckpointError
    model.train()
    opt = torch.optim.AdamW(model.trainable_parameters(), lr=1e-4)
    hr = torch.rand(1, 3, 256, 256, device=device)
    for step_idx in (1, 2):
        opt.zero_grad(set_to_none=True)
        out = model.forward_from_base(base, x_up, gamma=1.0, beta_sft=1.0, beta_attn=1.0, use_ckpt=True, gate_mode="dual_attn")
        loss = (out["sr"] - hr).abs().mean()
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
        dz = float((out["z_out"] - out["z_pisa"]).abs().mean())
        print(f"Wakeup step {step_idx}: zero_sft={len(zero_sft)} zero_attn={len(zero_attn)} tp_grad={tp_grad:.4e} |dz|={dz:.4e}", flush=True)
        assert len(zero_sft) == 0, f"Zero grad SFT heads: {zero_sft}"
        assert len(zero_attn) == 0, f"Zero grad attn2 layers: {zero_attn}"
        assert tp_grad > 0.0, "Zero grad on token_proj"
        assert dz > 0.0, "Zero |dz|"
        opt.step()

    # 4. Peak VRAM check at [2, 3, 384, 384]
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    xb = torch.rand(2, 3, 384, 384, device=device)
    hb = torch.rand(2, 3, 384, 384, device=device)
    with torch.no_grad():
        bb = model.extract_base(xb)
        bb["g_pix"], bb["g_lat"] = model.compute_gate(bb, gate_cfg)
    opt.zero_grad(set_to_none=True)
    ob = model.forward_from_base(bb, xb, gamma=1.0, beta=1.0, use_ckpt=True, gate_mode="dual_attn")
    lb = (ob["sr"] - hb).abs().mean() + lpips_fn(ob["sr"], hb)
    lb.backward()
    model.clear_ctx()
    peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    print(f"Peak VRAM [2, 3, 384, 384]: {peak_gb:.2f} GB", flush=True)
    assert peak_gb <= 16.0, f"Peak VRAM {peak_gb:.2f} GB exceeded 16.0 GB"
    print("ALL StructDiffV6 UNIT TESTS PASSED!", flush=True)


if __name__ == "__main__":
    main()
