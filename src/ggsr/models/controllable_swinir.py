import torch
from torch import nn
from torch.nn import functional as F
from .swinir_wrapper import backbone as build_swinir_backbone


class ControllableSwinIR(nn.Module):
    """Spatially-Conditioned Controllable SwinIR with HR-distilled geometry coherence modulation."""

    def __init__(self, swinir: nn.Module, mode: str = "spatial", beta: float = 0.75):
        super().__init__()
        if mode not in ("spatial", "global"):
            raise ValueError(f"Unsupported mode: {mode}")
        self.swinir = swinir
        self.mode = mode
        self.beta = float(beta)
        embed_dim = swinir.embed_dim
        num_feat = 64

        if mode == "spatial":
            self.geo_head = nn.Sequential(
                nn.Conv2d(embed_dim, 64, 3, 1, 1),
                nn.LeakyReLU(0.2, inplace=True),
                nn.Conv2d(64, 32, 3, 1, 1),
                nn.LeakyReLU(0.2, inplace=True),
                nn.Conv2d(32, 1, 3, 1, 1),
                nn.Sigmoid(),
            )
        else:
            self.geo_head = None

        self.film_lr = nn.Sequential(
            nn.Conv2d(2, 64, 3, 1, 1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, embed_dim * 2, 1, 1, 0),
        )
        self.film_hr = nn.Sequential(
            nn.Conv2d(2, 32, 3, 1, 1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(32, num_feat * 2, 1, 1, 0),
        )
        # Zero-init output FiLM projections so model starts strictly at pretrained SwinIR-M
        nn.init.zeros_(self.film_lr[-1].weight)
        nn.init.zeros_(self.film_lr[-1].bias)
        nn.init.zeros_(self.film_hr[-1].weight)
        nn.init.zeros_(self.film_hr[-1].bias)

    @classmethod
    def from_pretrained(cls, checkpoint: str | None = None, mode: str = "spatial", beta: float = 0.75, tiny: bool = False):
        swinir = build_swinir_backbone(checkpoint, tiny=tiny)
        return cls(swinir, mode=mode, beta=beta)

    def forward(self, x: torch.Tensor, gamma: float | torch.Tensor = 0.0, beta: float | None = None, return_geo: bool = False):
        s = self.swinir
        b, _, h, w = x.shape
        x_pad = s.check_image_size(x)
        s.mean = s.mean.type_as(x_pad)
        x_norm = (x_pad - s.mean) * s.img_range

        x_first = s.conv_first(x_norm)
        feat = s.conv_after_body(s.forward_features(x_first)) + x_first

        gamma_t = torch.as_tensor(gamma, device=feat.device, dtype=feat.dtype).view(-1, 1, 1, 1)
        if gamma_t.shape[0] == 1 and b > 1:
            gamma_t = gamma_t.expand(b, 1, 1, 1)

        b_val = self.beta if beta is None else float(beta)
        if self.mode == "spatial":
            m_hat_lr = self.geo_head(feat)
            g_lr = gamma_t * (1.0 - b_val * m_hat_lr)
            cond_lr = torch.cat([g_lr, m_hat_lr], dim=1)
        else:
            g_lr = gamma_t.expand(b, 1, feat.shape[-2], feat.shape[-1])
            cond_lr = torch.cat([g_lr, torch.zeros_like(g_lr)], dim=1)

        s_lr, b_lr = self.film_lr(cond_lr).chunk(2, dim=1)
        feat = feat * (1.0 + s_lr) + b_lr

        pre_up = s.conv_before_upsample(feat)
        s_hr, b_hr = self.film_hr(cond_lr).chunk(2, dim=1)
        pre_up = pre_up * (1.0 + s_hr) + b_hr
        hr_feat = s.upsample(pre_up)

        out = (s.conv_last(hr_feat) / s.img_range + s.mean)[:, :, : h * s.upscale, : w * s.upscale]
        if return_geo:
            if self.mode == "spatial":
                m_hat_hr = F.interpolate(m_hat_lr, size=hr_feat.shape[-2:], mode="bilinear", align_corners=False)[:, :, : h * s.upscale, : w * s.upscale]
            else:
                m_hat_hr = None
            return out, m_hat_hr
        return out
