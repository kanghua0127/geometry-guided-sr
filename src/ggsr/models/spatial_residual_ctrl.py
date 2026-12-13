import torch
from torch import nn
from torch.nn import functional as F
from .swinir_wrapper import backbone as build_swinir_backbone


class _ResBlock(nn.Module):
    def __init__(self, ch: int = 64, res_scale: float = 0.2):
        super().__init__()
        self.res_scale = res_scale
        self.body = nn.Sequential(
            nn.Conv2d(ch, ch, 3, 1, 1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(ch, ch, 3, 1, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.res_scale * self.body(x)


class SpatialResidualCtrlSwinIR(nn.Module):
    """Exact-anchor controllable SR: sr_l1 + gamma * (1 - beta * M_hat) * delta_perc(F_deep)."""

    def __init__(self, swinir: nn.Module, mode: str = "spatial", beta: float = 0.75):
        super().__init__()
        if mode not in ("spatial", "global"):
            raise ValueError(f"Unsupported mode: {mode}")
        self.swinir = swinir
        self.swinir.requires_grad_(False)
        self.swinir.eval()
        self.mode = mode
        self.beta = float(beta)
        embed_dim = swinir.embed_dim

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

        self.delta_net = nn.Sequential(
            nn.Conv2d(embed_dim, 64, 3, 1, 1),
            nn.LeakyReLU(0.2, inplace=True),
            *[_ResBlock(64, 0.2) for _ in range(6)],
            nn.Conv2d(64, 64 * 4, 3, 1, 1),
            nn.PixelShuffle(2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 64 * 4, 3, 1, 1),
            nn.PixelShuffle(2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 32, 3, 1, 1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(32, 3, 3, 1, 1),
        )
        nn.init.normal_(self.delta_net[-1].weight, std=1e-3)
        nn.init.zeros_(self.delta_net[-1].bias)

    @classmethod
    def from_pretrained(cls, checkpoint: str | None = None, mode: str = "spatial", beta: float = 0.75, tiny: bool = False):
        swinir = build_swinir_backbone(checkpoint, tiny=tiny)
        return cls(swinir, mode=mode, beta=beta)

    def train(self, mode: bool = True):
        super().train(mode)
        self.swinir.eval()
        return self

    def forward(self, x: torch.Tensor, gamma: float | torch.Tensor = 1.0, beta: float | None = None, return_geo: bool = False):
        s = self.swinir
        b, _, h, w = x.shape
        with torch.no_grad():
            x_pad = s.check_image_size(x)
            s.mean = s.mean.type_as(x_pad)
            x_norm = (x_pad - s.mean) * s.img_range
            x_first = s.conv_first(x_norm)
            feat = s.conv_after_body(s.forward_features(x_first)) + x_first
            sr_l1 = (s.conv_last(s.upsample(s.conv_before_upsample(feat))) / s.img_range + s.mean)[
                :, :, : h * s.upscale, : w * s.upscale
            ]

        if isinstance(gamma, (int, float)) and gamma == 0.0 and not return_geo:
            return sr_l1

        delta_hr = self.delta_net(feat)[:, :, : h * s.upscale, : w * s.upscale]
        if self.mode == "spatial":
            m_hat_lr = self.geo_head(feat)
            m_hat_hr = F.interpolate(m_hat_lr, scale_factor=s.upscale, mode="bilinear", align_corners=False)[
                :, :, : h * s.upscale, : w * s.upscale
            ]
        else:
            m_hat_hr = None

        gamma_t = torch.as_tensor(gamma, device=delta_hr.device, dtype=delta_hr.dtype).view(-1, 1, 1, 1)
        if gamma_t.shape[0] == 1 and b > 1:
            gamma_t = gamma_t.expand(b, 1, 1, 1)

        b_val = self.beta if beta is None else float(beta)
        if self.mode == "spatial":
            # Detach m_hat_hr inside gate so geo_head is cleanly supervised only by HR distillation
            gate = gamma_t * (1.0 - b_val * m_hat_hr.detach())
        else:
            gate = gamma_t

        out = sr_l1 + gate * delta_hr
        if return_geo:
            return out, m_hat_hr
        return out
