import torch
from ggsr.models.controllable_swinir import ControllableSwinIR
from ggsr.models.swinir_wrapper import backbone as build_swinir_backbone


def test_zero_init_equivalence():
    ckpt = "checkpoints/pretrained/001_classicalSR_DIV2K_s48w8_SwinIR-M_x4.pth"
    ref = build_swinir_backbone(ckpt, tiny=False).eval()
    x = torch.rand(1, 3, 53, 61)
    with torch.no_grad():
        y_ref = ref(x)
        for mode in ("spatial", "global"):
            m = ControllableSwinIR.from_pretrained(ckpt, mode=mode).eval()
            for gamma in (0.0, 1.0):
                y = m(x, gamma=gamma)
                assert (y - y_ref).abs().max().item() < 1e-6


def test_tensor_gamma_and_backward():
    for mode in ("spatial", "global"):
        m = ControllableSwinIR.from_pretrained(None, mode=mode, tiny=True).train()
        x = torch.rand(2, 3, 48, 48)
        gamma = torch.tensor([0.0, 1.0])
        sr, m_hat = m(x, gamma=gamma, return_geo=True)
        assert sr.shape == (2, 3, 192, 192)
        loss = sr.abs().mean()
        if mode == "spatial":
            assert m_hat.shape == (2, 1, 192, 192)
            assert m_hat.min() >= 0.0 and m_hat.max() <= 1.0
            loss = loss + m_hat.abs().mean()
        else:
            assert m_hat is None
        loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
