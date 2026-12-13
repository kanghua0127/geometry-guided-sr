import torch
from torch import nn
from torch.nn import functional as F


class MultiScaleGeoLoss(nn.Module):
    """Multi-scale differentiable HR structure-tensor loss and smooth coherence map M_geo."""

    def __init__(self, ori_weight: float = 0.5, eps: float = 1e-12):
        super().__init__()
        self.ori_weight = ori_weight
        self.eps = eps
        k = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]) / 8.0
        self.register_buffer("kernels", torch.stack([k, k.T])[:, None])
        g = torch.tensor([1.0, 4.0, 6.0, 4.0, 1.0])
        g = g[:, None] * g[None, :]
        g = g / g.sum()
        self.register_buffer("smooth3", g[None, None].repeat(3, 1, 1, 1))
        self.register_buffer("smooth1", g[None, None])
        self.register_buffer("luma", torch.tensor([0.299, 0.587, 0.114])[None, :, None, None])

    def _stats_from_luma(self, y: torch.Tensor):
        gx, gy = F.conv2d(F.pad(y, (1, 1, 1, 1), mode="replicate"), self.kernels).chunk(2, 1)
        j = F.conv2d(
            F.pad(torch.cat([gx * gx, gx * gy, gy * gy], 1), (2, 2, 2, 2), mode="replicate"),
            self.smooth3,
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

    def forward(self, sr: torch.Tensor, hr: torch.Tensor, sample_weights: torch.Tensor | None = None):
        y_sr = (sr.float() * self.luma).sum(1, keepdim=True)
        with torch.no_grad():
            y_hr = (hr.float() * self.luma).sum(1, keepdim=True)

        weights = (0.5, 0.3, 0.2)
        confs = []
        total_loss = y_sr.new_zeros(())
        edge_total = 0.0
        ori_total = 0.0
        h_full, w_full = y_sr.shape[-2:]
        sw = None
        if sample_weights is not None:
            sw = sample_weights.float().view(-1, 1, 1, 1)

        cur_sr, cur_hr = y_sr, y_hr
        for s_idx, w in enumerate(weights):
            if s_idx > 0:
                cur_sr = F.avg_pool2d(cur_sr, 2)
                cur_hr = F.avg_pool2d(cur_hr, 2)
            edge_sr, cos2_sr, sin2_sr, _ = self._stats_from_luma(cur_sr)
            with torch.no_grad():
                edge_hr, cos2_hr, sin2_hr, conf_hr = self._stats_from_luma(cur_hr)
                confs.append(
                    conf_hr
                    if conf_hr.shape[-2:] == (h_full, w_full)
                    else F.interpolate(conf_hr, size=(h_full, w_full), mode="bilinear", align_corners=False)
                )
            if sw is not None:
                l_edge = (sw * (edge_sr - edge_hr).abs()).mean()
                per_ori = (conf_hr * ((cos2_sr - cos2_hr).abs() + (sin2_sr - sin2_hr).abs())).sum(dim=(1, 2, 3)) / (
                    conf_hr.sum(dim=(1, 2, 3)) + 1e-6
                )
                l_ori = (sample_weights.float().view(-1) * per_ori).mean()
            else:
                l_edge = (edge_sr - edge_hr).abs().mean()
                l_ori = (conf_hr * ((cos2_sr - cos2_hr).abs() + (sin2_sr - sin2_hr).abs())).sum() / (
                    conf_hr.sum() + 1e-6
                )
            total_loss = total_loss + w * (l_edge + self.ori_weight * l_ori)
            edge_total += w * float(l_edge.detach())
            ori_total += w * float(l_ori.detach())

        with torch.no_grad():
            m_geo = torch.maximum(confs[0], torch.maximum(0.85 * confs[1], 0.70 * confs[2])).clamp(0.0, 1.0)
            m_geo = F.conv2d(F.pad(m_geo, (2, 2, 2, 2), mode="replicate"), self.smooth1).clamp(0.0, 1.0)

        return total_loss, m_geo, {"loss_ms_edge": edge_total, "loss_ms_ori": ori_total, "m_geo_mean": float(m_geo.mean())}

    @torch.no_grad()
    def extract_hr_geometry_field(self, hr: torch.Tensor):
        """Return 3-channel HR geometry target (m_geo, cos2_hr, sin2_hr), all in [B, 1, H, W]."""
        y_hr = (hr.float() * self.luma).sum(1, keepdim=True)
        h_full, w_full = y_hr.shape[-2:]
        confs = []
        cos2_full, sin2_full = None, None
        cur = y_hr
        for s_idx in range(3):
            if s_idx > 0:
                cur = F.avg_pool2d(cur, 2)
            _, cos2, sin2, conf = self._stats_from_luma(cur)
            if s_idx == 0:
                cos2_full, sin2_full = cos2, sin2
            confs.append(
                conf if conf.shape[-2:] == (h_full, w_full)
                else F.interpolate(conf, size=(h_full, w_full), mode="bilinear", align_corners=False)
            )
        m_geo = torch.maximum(confs[0], torch.maximum(0.85 * confs[1], 0.70 * confs[2])).clamp(0.0, 1.0)
        m_geo = F.conv2d(F.pad(m_geo, (2, 2, 2, 2), mode="replicate"), self.smooth1).clamp(0.0, 1.0)
        return m_geo, cos2_full, sin2_full

    @torch.no_grad()
    def extract_scale_space_geometry_field(self, hr: torch.Tensor, scale: int = 8):
        """Scale-space structure tensor integration at latent H/scale x W/scale."""
        y_hr = (hr.float() * self.luma).sum(1, keepdim=True)
        gx, gy = F.conv2d(F.pad(y_hr, (1, 1, 1, 1), mode="replicate"), self.kernels).chunk(2, 1)
        j_hr = torch.cat([gx * gx, gx * gy, gy * gy], dim=1)
        j_lat = F.avg_pool2d(j_hr, kernel_size=scale, stride=scale)
        j_lat = F.conv2d(F.pad(j_lat, (2, 2, 2, 2), mode="replicate"), self.smooth3, groups=3)
        a, b, c = j_lat.chunk(3, 1)
        delta = torch.sqrt((a - c) ** 2 + 4.0 * b * b + self.eps)
        cos2 = (c - a) / (delta + 1e-8)
        sin2 = (-2.0 * b) / (delta + 1e-8)
        delta_raw = ((a - c) ** 2 + 4.0 * b * b).clamp_min(0.0).sqrt()
        energy_raw = (a + c).clamp_min(0.0).sqrt()
        conf = ((delta_raw / (a + c + 1e-8)) * (energy_raw / (energy_raw + 0.015))).clamp(0.0, 1.0)
        return conf, cos2, sin2


class PlainGradientLoss(nn.Module):
    """Single-scale Sobel edge magnitude L1 loss (no orientation, no multi-scale, no gating)."""

    def __init__(self, eps: float = 1e-12):
        super().__init__()
        self.eps = eps
        k = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]) / 8.0
        self.register_buffer("kernels", torch.stack([k, k.T])[:, None])
        self.register_buffer("luma", torch.tensor([0.299, 0.587, 0.114])[None, :, None, None])

    def _edge(self, rgb: torch.Tensor):
        y = (rgb.float() * self.luma).sum(1, keepdim=True)
        gx, gy = F.conv2d(F.pad(y, (1, 1, 1, 1), mode="replicate"), self.kernels).chunk(2, 1)
        return torch.sqrt(gx * gx + gy * gy + self.eps)

    def forward(self, sr: torch.Tensor, hr: torch.Tensor):
        e_sr = self._edge(sr)
        with torch.no_grad():
            e_hr = self._edge(hr)
        return (e_sr - e_hr).abs().mean()


class SpatialLPIPSLoss(nn.Module):
    """Spatial-map LPIPS loss supporting spatially decoupled attenuation (1 - alpha * M_geo)."""

    def __init__(self, device: torch.device | str = "cpu"):
        super().__init__()
        import pyiqa

        metric = pyiqa.create_metric("lpips", device=device, as_loss=True)
        metric.eval()
        for p in metric.parameters():
            p.requires_grad_(False)
        metric.net.spatial = True
        self.net = metric.net

    def forward(
        self,
        sr: torch.Tensor,
        hr: torch.Tensor,
        m_geo: torch.Tensor | None = None,
        alpha_lpips: float = 0.0,
        reduction: str = "mean",
    ):
        lmap = self.net.forward(sr.float(), hr.float(), normalize=True)
        if alpha_lpips > 0.0 and m_geo is not None:
            w = (1.0 - alpha_lpips * m_geo.detach()).clamp_min(0.1)
            w = w / (w.mean(dim=(1, 2, 3), keepdim=True) + 1e-6)
            loss_map = w * lmap
        else:
            loss_map = lmap
        if reduction == "none":
            return loss_map.mean(dim=(1, 2, 3))
        return loss_map.mean()


class PatchGANDiscriminator(nn.Module):
    """4-stage Spectral-Normalized PatchGAN producing a 2D spatial logit map (H/8 x W/8)."""

    def __init__(self, in_chans: int = 3, base_ch: int = 64):
        super().__init__()
        sn = nn.utils.spectral_norm
        self.net = nn.Sequential(
            sn(nn.Conv2d(in_chans, base_ch, 4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            sn(nn.Conv2d(base_ch, base_ch * 2, 4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            sn(nn.Conv2d(base_ch * 2, base_ch * 4, 4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            sn(nn.Conv2d(base_ch * 4, base_ch * 8, 4, stride=1, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            sn(nn.Conv2d(base_ch * 8, 1, 4, stride=1, padding=1)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def discriminator_loss(pred_real: torch.Tensor, pred_fake: torch.Tensor) -> torch.Tensor:
    return 0.5 * (F.softplus(-pred_real).mean() + F.softplus(pred_fake).mean())


def generator_gan_loss(
    pred_fake: torch.Tensor, m_geo: torch.Tensor | None = None, alpha_gan: float = 0.0, reduction: str = "mean"
) -> torch.Tensor:
    gan_map = F.softplus(-pred_fake)
    if alpha_gan > 0.0 and m_geo is not None:
        m_d = F.adaptive_avg_pool2d(m_geo.detach(), pred_fake.shape[-2:])
        w = (1.0 - alpha_gan * m_d).clamp_min(0.1)
        w = w / (w.mean(dim=(1, 2, 3), keepdim=True) + 1e-6)
        loss_map = w * gan_map
    else:
        loss_map = gan_map
    if reduction == "none":
        return loss_map.mean(dim=(1, 2, 3))
    return loss_map.mean()


class CachedSpatialLPIPS(nn.Module):
    """Self-contained AlexNet LPIPS spatial loss using locally cached checkpoints (no pyiqa dependency)."""

    def __init__(
        self,
        alexnet_path: str = "/home/tangkh/.cache/torch/hub/checkpoints/alexnet-owt-7be5be79.pth",
        lpips_path: str = "/home/tangkh/.cache/torch/hub/pyiqa/LPIPS_v0.1_alex-df73285e.pth",
    ):
        super().__init__()
        from torchvision.models import alexnet

        net = alexnet(weights=None)
        net.load_state_dict(torch.load(alexnet_path, map_location="cpu", weights_only=True), strict=True)
        feats = net.features
        self.slices = nn.ModuleList([
            nn.Sequential(*[feats[i] for i in range(0, 2)]),
            nn.Sequential(*[feats[i] for i in range(2, 5)]),
            nn.Sequential(*[feats[i] for i in range(5, 8)]),
            nn.Sequential(*[feats[i] for i in range(8, 10)]),
            nn.Sequential(*[feats[i] for i in range(10, 12)]),
        ])
        chs = (64, 192, 384, 256, 256)
        self.lins = nn.ModuleList([nn.Conv2d(c, 1, 1, bias=False) for c in chs])
        lp_sd = torch.load(lpips_path, map_location="cpu", weights_only=True)
        for idx in range(5):
            self.lins[idx].weight.data.copy_(lp_sd[f"lin{idx}.model.1.weight"])

        self.register_buffer("shift", torch.tensor([-0.030, -0.088, -0.188]).view(1, 3, 1, 1))
        self.register_buffer("scale", torch.tensor([0.458, 0.448, 0.450]).view(1, 3, 1, 1))
        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)

    def _encode(self, x: torch.Tensor):
        h = (2.0 * x - 1.0 - self.shift) / self.scale
        outs = []
        for sl in self.slices:
            h = sl(h)
            outs.append(h / (torch.sqrt((h * h).sum(dim=1, keepdim=True)) + 1e-10))
        return outs

    def forward(
        self,
        sr: torch.Tensor,
        hr: torch.Tensor,
        m_geo: torch.Tensor | None = None,
        alpha_lpips: float = 0.0,
        reduction: str = "mean",
    ):
        f_sr = self._encode(sr.float())
        with torch.no_grad():
            f_hr = self._encode(hr.float())
        hw = sr.shape[-2:]
        lmap = 0.0
        for lin, a, b in zip(self.lins, f_sr, f_hr):
            d = lin((a - b) ** 2)
            lmap = lmap + F.interpolate(d, size=hw, mode="bilinear", align_corners=False)

        if alpha_lpips > 0.0 and m_geo is not None:
            w = (1.0 - alpha_lpips * m_geo.detach()).clamp_min(0.1)
            w = w / (w.mean(dim=(1, 2, 3), keepdim=True) + 1e-6)
            loss_map = w * lmap
        else:
            loss_map = lmap
        if reduction == "none":
            return loss_map.mean(dim=(1, 2, 3))
        return loss_map.mean()
