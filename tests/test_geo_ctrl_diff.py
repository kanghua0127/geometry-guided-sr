import time
import torch
from ggsr.losses.decoupled_gan_loss import CachedSpatialLPIPS, MultiScaleGeoLoss
from ggsr.models.geo_ctrl_diff import GeoCtrlDiff


def main():
    assert torch.cuda.is_available(), "CUDA required for Phase C tests"
    device = torch.device("cuda")

    # 1. Test CachedSpatialLPIPS + MultiScaleGeoLoss.extract_hr_geometry_field
    lpips_loss = CachedSpatialLPIPS().to(device)
    ms_geo = MultiScaleGeoLoss().to(device)
    a = torch.rand(2, 3, 256, 256, device=device)
    b = (a + 0.1 * torch.randn_like(a)).clamp(0.0, 1.0)
    m_geo, c2, s2 = ms_geo.extract_hr_geometry_field(a)
    assert m_geo.shape == (2, 1, 256, 256) and c2.shape == (2, 1, 256, 256) and s2.shape == (2, 1, 256, 256)
    lp_val = lpips_loss(a, b, m_geo=m_geo, alpha_lpips=0.6)
    assert torch.isfinite(lp_val) and float(lp_val) > 0.0
    print(f"[TEST 1 PASS] CachedSpatialLPIPS={float(lp_val):.6f}, m_geo={float(m_geo.mean()):.4f}")

    # 2. Test GeoCtrlDiff Stage 1 + Stage 2 exact anchor & memory/speed on 96x96 -> 384x384
    model = GeoCtrlDiff(sd_dir="checkpoints/sd-turbo", mode="spatial", beta=0.75, use_geo_attn=True).to(device=device, dtype=torch.bfloat16)

    # Randomize sem_lora, geo_mlps, head_scales to prove mathematical zero-drift at gamma=0.0
    for name, p in model.named_parameters():
        if any(k in name for k in ("sem_A", "sem_B", "geo_mlps", "head_scale")):
            p.data.normal_(0.0, 0.05)

    lr = torch.rand(2, 3, 96, 96, device=device, dtype=torch.bfloat16)
    model.eval()
    with torch.no_grad():
        model.set_training_stage(1)
        out_s1, geo_s1 = model(lr, gamma=0.0, return_geo=True)
        model.set_training_stage(2)
        out_s2_g0, geo_s2 = model(lr, gamma=0.0, return_geo=True)
        out_s2_g1 = model(lr, gamma=1.0)

    diff_g0 = float((out_s1 - out_s2_g0).abs().max())
    diff_g1 = float((out_s1 - out_s2_g1).abs().max())
    print(f"[TEST 2 PASS] Exact anchor max_abs_diff(S1, S2@g=0) = {diff_g0:.8f} | delta@g=1 max = {diff_g1:.4f}")
    assert diff_g0 == 0.0, f"Expected exact 0.0 anchor drift, got {diff_g0}"
    assert diff_g1 > 1e-4, "Expected non-zero output change at gamma=1.0 with randomized sem LoRA"

    # 3. Check Stage 2 training forward+backward memory & speed
    model.set_training_stage(2)
    model.train()
    trainable = [p for p in model.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in trainable)
    n_total = sum(p.numel() for p in model.parameters())
    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        pred, geo_hr = model(lr, gamma=torch.tensor([1.0, 0.5], device=device), return_geo=True)
        loss = (pred.float() - 0.5).abs().mean() + (geo_hr.float() - 0.1).abs().mean()
    loss.backward()
    dt = time.perf_counter() - t0
    peak_mb = torch.cuda.max_memory_allocated(device) / (1024**2)
    print(f"[TEST 3 PASS] Stage2 96->384 b=2 | trainable={n_train/1e6:.2f}M / {n_total/1e6:.1f}M | step={dt:.3f}s | peak_vram={peak_mb:.1f} MB")
    assert peak_mb < 20000.0, f"Peak VRAM {peak_mb:.1f} MB too close to 24GB limit"

    # 4. Check tiled inference on rectangular LR
    model.eval()
    rect_lr = torch.rand(1, 3, 160, 200, device=device, dtype=torch.bfloat16)
    with torch.no_grad():
        sr_t, geo_t = model.infer_tiled(rect_lr, gamma=1.0, beta=0.75, tile_lr=128, overlap_lr=16, return_geo=True)
    assert sr_t.shape == (1, 3, 640, 800) and geo_t.shape == (1, 3, 640, 800)
    print(f"[TEST 4 PASS] Tiled rectangular 160x200 -> {tuple(sr_t.shape)}")


if __name__ == "__main__":
    main()
