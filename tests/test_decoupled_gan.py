import torch
from ggsr.losses.decoupled_gan_loss import (
    MultiScaleGeoLoss,
    PatchGANDiscriminator,
    PlainGradientLoss,
    SpatialLPIPSLoss,
    discriminator_loss,
    generator_gan_loss,
)


def test_multiscale_geo_and_plain_grad():
    ms = MultiScaleGeoLoss()
    pg = PlainGradientLoss()
    hr = torch.rand(2, 3, 192, 192)
    sr = (hr + 0.05 * torch.randn_like(hr)).clamp(0, 1).requires_grad_(True)
    loss, m_geo, stats = ms(sr, hr)
    assert m_geo.shape == (2, 1, 192, 192)
    assert m_geo.min() >= 0.0 and m_geo.max() <= 1.0
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(sr.grad).all() and sr.grad.abs().sum().item() > 0

    flat = torch.zeros(1, 3, 64, 64, requires_grad=True)
    loss_f, m_f, _ = ms(flat, torch.zeros_like(flat))
    loss_f.backward()
    assert torch.isfinite(loss_f) and torch.isfinite(flat.grad).all()
    assert m_f.abs().max().item() < 1e-5

    sr2 = hr.clone().requires_grad_(True)
    lpg = pg(sr2, hr)
    lpg.backward()
    assert torch.isfinite(lpg) and torch.isfinite(sr2.grad).all()


def test_spatial_lpips_and_patchgan():
    lpips_fn = SpatialLPIPSLoss(device="cpu")
    hr = torch.rand(2, 3, 192, 192)
    sr = torch.rand(2, 3, 192, 192, requires_grad=True)
    m_geo = torch.rand(2, 1, 192, 192)

    l_uni = lpips_fn(sr, hr, m_geo=None, alpha_lpips=0.0)
    l_dec = lpips_fn(sr, hr, m_geo=m_geo, alpha_lpips=0.6)
    assert torch.isfinite(l_uni) and torch.isfinite(l_dec)
    l_dec.backward()
    assert torch.isfinite(sr.grad).all() and sr.grad.abs().sum().item() > 0

    disc = PatchGANDiscriminator()
    sr_g = torch.rand(2, 3, 192, 192, requires_grad=True)
    pred_r = disc(hr)
    pred_f_det = disc(sr_g.detach())
    d_loss = discriminator_loss(pred_r, pred_f_det)
    d_loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in disc.parameters() if p.grad is not None)

    pred_f = disc(sr_g)
    g_loss = generator_gan_loss(pred_f, m_geo=m_geo, alpha_gan=0.85)
    g_loss.backward()
    assert torch.isfinite(sr_g.grad).all() and sr_g.grad.abs().sum().item() > 0
