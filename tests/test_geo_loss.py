import torch
from ggsr.geometry.sobel_orientation import SobelOrientation
from ggsr.losses.geometry_perceptual import StructureTensorGeoLoss


def test_orientation_matches_sobel_orientation():
    sobel = SobelOrientation()
    geo_loss = StructureTensorGeoLoss()
    # Create synthetic image with horizontal, vertical, and diagonal edges
    img = torch.zeros(1, 3, 64, 64)
    img[:, :, 16:48, 28:36] = 0.9
    for i in range(64):
        for j in range(64):
            if i - j > 10:
                img[:, :, i, j] += 0.5
    img = img.clamp(0, 1)
    ref = sobel(img)
    edge, cos2, sin2, conf = geo_loss._compute_stats(img)
    mask = ref['confidence'] > 0.2
    assert mask.any()
    assert (cos2[mask] - ref['orientation_cos2'][mask]).abs().max().item() < 1e-3
    assert (sin2[mask] - ref['orientation_sin2'][mask]).abs().max().item() < 1e-3
    strong = ref['confidence'] > 0.5
    assert strong.any()
    assert (cos2[strong] - ref['orientation_cos2'][strong]).abs().max().item() < 1e-4
    assert (sin2[strong] - ref['orientation_sin2'][strong]).abs().max().item() < 1e-4
    assert (edge - ref['edge']).abs().max().item() < 1e-5
    assert (conf - ref['confidence']).abs().max().item() < 1e-4


def test_backward_finite_and_flat_safe():
    geo_loss = StructureTensorGeoLoss()
    hr = torch.rand(2, 3, 64, 64)
    sr = (hr + 0.05 * torch.randn_like(hr)).clamp(0, 1).requires_grad_(True)
    loss, parts = geo_loss(sr, hr)
    loss.backward()
    assert torch.isfinite(loss)
    assert torch.isfinite(sr.grad).all()
    assert sr.grad.abs().sum().item() > 0

    flat = torch.zeros(1, 3, 32, 32, requires_grad=True)
    loss_flat, _ = geo_loss(flat, torch.zeros_like(flat))
    loss_flat.backward()
    assert torch.isfinite(loss_flat)
    assert torch.isfinite(flat.grad).all()
