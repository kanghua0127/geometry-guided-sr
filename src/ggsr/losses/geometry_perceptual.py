import torch
from torch import nn
from torch.nn import functional as F


class StructureTensorGeoLoss(nn.Module):
    """Differentiable HR geometry consistency loss based on Sobel gradients and structure-tensor orientation."""

    def __init__(self, ori_weight: float = 0.5, eps: float = 1e-12):
        super().__init__()
        self.ori_weight = ori_weight
        self.eps = eps
        k = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]) / 8.0
        self.register_buffer('kernels', torch.stack([k, k.T])[:, None])
        g = torch.tensor([1.0, 4.0, 6.0, 4.0, 1.0])
        g = g[:, None] * g[None, :]
        g = g / g.sum()
        self.register_buffer('smooth', g[None, None].repeat(3, 1, 1, 1))
        self.register_buffer('luma', torch.tensor([0.299, 0.587, 0.114])[None, :, None, None])

    def _compute_stats(self, rgb: torch.Tensor):
        y = (rgb.float() * self.luma).sum(1, keepdim=True)
        gx, gy = F.conv2d(F.pad(y, (1, 1, 1, 1), mode='replicate'), self.kernels).chunk(2, 1)
        j = F.conv2d(
            F.pad(torch.cat([gx * gx, gx * gy, gy * gy], 1), (2, 2, 2, 2), mode='replicate'),
            self.smooth,
            groups=3,
        )
        a, b, c = j.chunk(3, 1)
        delta = torch.sqrt((a - c) ** 2 + 4.0 * b * b + self.eps)
        cos2 = (c - a) / (delta + 1e-8)
        sin2 = (-2.0 * b) / (delta + 1e-8)
        edge = torch.sqrt(gx * gx + gy * gy + self.eps)
        delta_raw = ((a - c) ** 2 + 4.0 * b * b).clamp_min(0.0).sqrt()
        energy_raw = (a + c).clamp_min(0.0).sqrt()
        conf = ((delta_raw / (a + c + 1e-8)) * (energy_raw / (energy_raw + 0.02))).clamp(0.0, 1.0)
        return edge, cos2, sin2, conf

    def forward(self, sr: torch.Tensor, hr: torch.Tensor):
        edge_sr, cos2_sr, sin2_sr, _ = self._compute_stats(sr)
        with torch.no_grad():
            edge_hr, cos2_hr, sin2_hr, conf_hr = self._compute_stats(hr)
        loss_edge = (edge_sr - edge_hr).abs().mean()
        loss_ori = (conf_hr * ((cos2_sr - cos2_hr).abs() + (sin2_sr - sin2_hr).abs())).sum() / (
            conf_hr.sum() + 1e-6
        )
        total = loss_edge + self.ori_weight * loss_ori
        return total, {'loss_edge': float(loss_edge.detach()), 'loss_ori': float(loss_ori.detach())}
