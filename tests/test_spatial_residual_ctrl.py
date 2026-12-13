import torch
from ggsr.models.spatial_residual_ctrl import SpatialResidualCtrlSwinIR
from ggsr.models.swinir_wrapper import backbone as build_swinir_backbone


def test_exact_anchor_at_gamma_zero():
    ckpt = "checkpoints/pretrained/001_classicalSR_DIV2K_s48w8_SwinIR-M_x4.pth"
    ref = build_swinir_backbone(ckpt, tiny=False).eval()
    x = torch.rand(1, 3, 53, 61)
    with torch.no_grad():
        y_ref = ref(x)
        for mode in ("spatial", "global"):
            m = SpatialResidualCtrlSwinIR.from_pretrained(ckpt, mode=mode).eval()
            y0 = m(x, gamma=0.0)
            assert (y0 - y_ref).abs().max().item() == 0.0
            y0_geo, m_hat = m(x, gamma=0.0, return_geo=True)
            assert (y0_geo - y_ref).abs().max().item() == 0.0
            if mode == "spatial":
                assert m_hat.shape == (1, 1, 53 * 4, 61 * 4)


def test_backward_gradients_and_backbone_frozen():
    for mode in ("spatial", "global"):
        m = SpatialResidualCtrlSwinIR.from_pretrained(None, mode=mode, tiny=True).train()
        assert all(not p.requires_grad for p in m.swinir.parameters())
        x = torch.rand(2, 3, 48, 48)
        gamma = torch.tensor([0.25, 1.0])
        sr, m_hat = m(x, gamma=gamma, return_geo=True)
        loss = sr.abs().mean()
        if mode == "spatial":
            loss = loss + m_hat.abs().mean()
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.delta_net.parameters())
        if mode == "spatial":
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.geo_head.parameters())
