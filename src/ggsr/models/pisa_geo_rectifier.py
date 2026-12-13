import math
from pathlib import Path

import numpy as np
import torch
from diffusers import AutoencoderKL, UNet2DConditionModel
from PIL import Image
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from transformers import AutoTokenizer, CLIPTextModel

from ggsr.losses.decoupled_gan_loss import MultiScaleGeoLoss


def adain_match(target_01: torch.Tensor, source_01: torch.Tensor) -> torch.Tensor:
    """Differentiable float32 AdaIN color matching to source_01, clamped to [0, 1]."""
    t = target_01.float()
    s = source_01.float()
    t_mean = t.mean(dim=(2, 3), keepdim=True)
    t_std = t.std(dim=(2, 3), keepdim=True)
    s_mean = s.mean(dim=(2, 3), keepdim=True)
    s_std = s.std(dim=(2, 3), keepdim=True)
    return (((t - t_mean) / (t_std + 1e-5)) * s_std + s_mean).clamp(0.0, 1.0)


@torch.no_grad()
def compute_pisa_geo_evidence(
    ms_geo: MultiScaleGeoLoss,
    img_pix: torch.Tensor,
    img_sem: torch.Tensor,
) -> torch.Tensor:
    """Extract 9-channel HR-free geometry evidence [B, 9, H, W] from img_pix and img_sem."""
    m_pix, c2_pix, s2_pix = ms_geo.extract_hr_geometry_field(img_pix)
    m_sem, c2_sem, s2_sem = ms_geo.extract_hr_geometry_field(img_sem)

    y_pix = (img_pix.float() * ms_geo.luma).sum(1, keepdim=True)
    y_sem = (img_sem.float() * ms_geo.luma).sum(1, keepdim=True)
    h_full, w_full = y_pix.shape[-2:]

    cur_p, cur_s = y_pix, y_sem
    d_scales = []
    conf_s_0 = None
    for s_idx in range(3):
        if s_idx > 0:
            cur_p = F.avg_pool2d(cur_p, 2)
            cur_s = F.avg_pool2d(cur_s, 2)
        _, c2_p, s2_p, conf_p = ms_geo._stats_from_luma(cur_p)
        _, c2_s, s2_s, conf_s = ms_geo._stats_from_luma(cur_s)
        if s_idx == 0:
            conf_s_0 = conf_s
        dis_s = (0.5 * (1.0 - (c2_p * c2_s + s2_p * s2_s))).clamp(0.0, 1.0)
        conf_joint_s = torch.sqrt((conf_p * conf_s).clamp_min(0.0))
        d_s = conf_joint_s * dis_s
        if d_s.shape[-2:] != (h_full, w_full):
            d_s = F.interpolate(d_s, size=(h_full, w_full), mode="bilinear", align_corners=False)
        d_scales.append(d_s)

    d_ori = torch.maximum(d_scales[0], torch.maximum(0.9 * d_scales[1], 0.75 * d_scales[2]))
    d_ori = F.conv2d(F.pad(d_ori, (2, 2, 2, 2), mode="replicate"), ms_geo.smooth1).clamp(0.0, 1.0)
    d_ori_n = (d_ori / 0.18).clamp(0.0, 1.0)

    y_diff = (y_sem - y_pix).clamp(-1.0, 1.0)
    d_crack = ((1.0 - m_pix).clamp(0.0, 1.0) * conf_s_0 * (y_diff.abs() / 0.15).clamp(0.0, 1.0)).clamp(0.0, 1.0)
    d_crack = F.conv2d(F.pad(d_crack, (2, 2, 2, 2), mode="replicate"), ms_geo.smooth1).clamp(0.0, 1.0)

    return torch.cat(
        [m_pix, c2_pix, s2_pix, m_sem, c2_sem, s2_sem, d_ori_n, d_crack, y_diff],
        dim=1,
    )


class _FiLMResBlock(nn.Module):
    """Residual conv block with GroupNorm, SiLU, and gamma-FiLM modulation."""

    def __init__(self, in_ch: int, out_ch: int, emb_dim: int = 128):
        super().__init__()
        self.norm1 = nn.GroupNorm(min(8, in_ch), in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.norm2 = nn.GroupNorm(min(8, out_ch), out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.emb_proj = nn.Linear(emb_dim, out_ch * 2)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.emb_proj(emb)[:, :, None, None].chunk(2, dim=1)
        h = self.norm2(h) * (1.0 + scale) + shift
        h = self.conv2(F.silu(h))
        return h + self.skip(x)


class GeoLatentRectifier(nn.Module):
    """Lightweight (~1.7M params) FP32 orientation-conflict latent rectifier with exact zero init."""

    def __init__(self, geo_ch: int = 9, lat_ch: int = 4):
        super().__init__()
        self.geo_stem = nn.Sequential(
            nn.Conv2d(geo_ch, 16, 3, stride=2, padding=1),
            nn.GroupNorm(4, 16),
            nn.SiLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1),
            nn.GroupNorm(8, 32),
            nn.SiLU(),
            nn.Conv2d(32, 32, 3, stride=2, padding=1),
            nn.GroupNorm(8, 32),
            nn.SiLU(),
        )
        # Sinusoidal + MLP embedding for scalar gamma
        half = 16
        freqs = torch.exp(-math.log(1000.0) * torch.arange(half, dtype=torch.float32) / half)
        self.register_buffer("gamma_freqs", freqs)
        self.gamma_mlp = nn.Sequential(
            nn.Linear(half * 2 + 1, 64),
            nn.SiLU(),
            nn.Linear(64, 128),
            nn.SiLU(),
        )

        # Latent fusion: [z_pix(4), z_sem(4), z_sem - z_pix(4), geo_feat(32)] -> 44 ch
        self.in_conv = nn.Conv2d(lat_ch * 3 + 32, 96, 3, padding=1)

        # 3-scale UNet (64 -> 32 -> 16 -> 32 -> 64)
        self.enc1 = _FiLMResBlock(96, 96, 128)
        self.down1 = nn.Conv2d(96, 128, 3, stride=2, padding=1)
        self.enc2 = _FiLMResBlock(128, 128, 128)
        self.down2 = nn.Conv2d(128, 160, 3, stride=2, padding=1)
        self.mid = _FiLMResBlock(160, 160, 128)

        self.up2 = nn.Conv2d(160, 128, 3, padding=1)
        self.dec2 = _FiLMResBlock(256, 128, 128)
        self.up1 = nn.Conv2d(128, 96, 3, padding=1)
        self.dec1 = _FiLMResBlock(192, 96, 128)
        self.out_norm = nn.GroupNorm(8, 96)

        # Dual zero-initialized heads
        self.gate_head = nn.Conv2d(96, 1, 3, padding=1)
        self.gate_scale = nn.Parameter(torch.zeros(1))
        self.ortho_head = nn.Conv2d(96, lat_ch, 3, padding=1)
        nn.init.zeros_(self.ortho_head.weight)
        nn.init.zeros_(self.ortho_head.bias)

    def _embed_gamma(self, gamma: torch.Tensor) -> torch.Tensor:
        g_flat = gamma.float().view(-1, 1)
        ang = g_flat * (self.gamma_freqs[None, :] * 10.0)
        feat = torch.cat([g_flat, torch.sin(ang), torch.cos(ang)], dim=1)
        return self.gamma_mlp(feat)

    def forward(
        self,
        z_pix: torch.Tensor,
        z_sem: torch.Tensor,
        geo_ev: torch.Tensor,
        gamma: torch.Tensor | float,
        beta: float = 1.0,
    ):
        z_pix_f = z_pix.float()
        z_sem_f = z_sem.float()
        b = z_pix_f.shape[0]
        if not isinstance(gamma, torch.Tensor):
            g_tensor = z_pix_f.new_full((b, 1, 1, 1), float(gamma))
        else:
            g_tensor = gamma.float().view(b, 1, 1, 1)

        geo_feat = self.geo_stem(geo_ev.float())
        emb = self._embed_gamma(g_tensor)
        x_in = torch.cat([z_pix_f, z_sem_f, z_sem_f - z_pix_f, geo_feat], dim=1)

        h1 = self.enc1(self.in_conv(x_in), emb)
        h2 = self.enc2(self.down1(h1), emb)
        hm = self.mid(self.down2(h2), emb)

        u2 = self.up2(F.interpolate(hm, size=h2.shape[-2:], mode="bilinear", align_corners=False))
        d2 = self.dec2(torch.cat([u2, h2], dim=1), emb)
        u1 = self.up1(F.interpolate(d2, size=h1.shape[-2:], mode="bilinear", align_corners=False))
        d1 = self.dec1(torch.cat([u1, h1], dim=1), emb)
        feat = F.silu(self.out_norm(d1))

        g = torch.sigmoid(self.gate_head(feat)) * self.gate_scale.clamp(-0.5, 1.0)
        delta_z = self.ortho_head(feat)

        diff_sem = z_sem_f - z_pix_f
        z_pisa = z_pix_f + g_tensor * diff_sem
        z_out = z_pix_f + g_tensor * ((1.0 - float(beta) * g) * diff_sem + float(beta) * delta_z)
        return z_out, z_pisa, g, delta_z


class PiSAGeoRectifiedSR(nn.Module):
    """Frozen CVPR'25 PiSA-SR paired with trainable GeoLatentRectifier and exact gamma=0 anchor."""

    def __init__(
        self,
        sd21_dir: str = "checkpoints/sd21-base",
        pisa_dir: str = "checkpoints/pisa-sr",
        base_dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__()
        self.base_dtype = base_dtype
        tok = AutoTokenizer.from_pretrained(sd21_dir, subfolder="tokenizer")
        te = CLIPTextModel.from_pretrained(sd21_dir, subfolder="text_encoder", variant="fp16")
        ids = tok("", max_length=tok.model_max_length, padding="max_length", truncation=True, return_tensors="pt").input_ids
        with torch.no_grad():
            emb = te(ids)[0].to(dtype=base_dtype)
        self.register_buffer("empty_prompt_emb", emb)
        del tok, te

        self.vae = AutoencoderKL.from_pretrained(sd21_dir, subfolder="vae", variant="fp16").to(dtype=base_dtype)
        self.unet_pix = UNet2DConditionModel.from_pretrained(pisa_dir, subfolder="unet_pix").to(dtype=base_dtype)
        self.unet_full = UNet2DConditionModel.from_pretrained(pisa_dir, subfolder="unet_full").to(dtype=base_dtype)
        self.scale_f = float(self.vae.config.scaling_factor)

        for mod in (self.vae, self.unet_pix, self.unet_full):
            mod.eval()
            for p in mod.parameters():
                p.requires_grad_(False)

        self.ms_geo = MultiScaleGeoLoss()
        self.rectifier = GeoLatentRectifier()

    def _decode_no_grad(self, z_lat: torch.Tensor, x_up_lanczos: torch.Tensor) -> torch.Tensor:
        out_m1_1 = self.vae.decode((z_lat / self.scale_f).to(self.base_dtype)).sample
        return adain_match((out_m1_1.float() * 0.5 + 0.5).clamp(0.0, 1.0), x_up_lanczos)

    def _decode_grad(self, z_lat: torch.Tensor, x_up_lanczos: torch.Tensor, use_ckpt: bool = True) -> torch.Tensor:
        z_scaled = (z_lat / self.scale_f).to(self.base_dtype)
        if use_ckpt and torch.is_grad_enabled():
            out_m1_1 = checkpoint(lambda z_in: self.vae.decode(z_in).sample, z_scaled, use_reentrant=False)
        else:
            out_m1_1 = self.vae.decode(z_scaled).sample
        return adain_match((out_m1_1.float() * 0.5 + 0.5).clamp(0.0, 1.0), x_up_lanczos)

    @torch.no_grad()
    def extract_pisa_base(self, x_up_lanczos: torch.Tensor):
        device = x_up_lanczos.device
        b = x_up_lanczos.shape[0]
        x_m1_1 = (x_up_lanczos.float() * 2.0 - 1.0).to(self.base_dtype)
        z = self.vae.encode(x_m1_1).latent_dist.mean * self.scale_f
        t_pisa = torch.ones((b,), device=device, dtype=torch.long)
        emb = self.empty_prompt_emb.to(device=device, dtype=self.base_dtype).expand(b, -1, -1)

        pred_pix = self.unet_pix(z, t_pisa, encoder_hidden_states=emb).sample
        pred_sem = self.unet_full(z, t_pisa, encoder_hidden_states=emb).sample
        z_pix = (z - pred_pix).float()
        z_sem = (z - pred_sem).float()

        img_pix = self._decode_no_grad(z_pix, x_up_lanczos)
        img_sem = self._decode_no_grad(z_sem, x_up_lanczos)
        geo_ev = compute_pisa_geo_evidence(self.ms_geo, img_pix, img_sem)
        return {
            "z": z.float(),
            "pred_pix": pred_pix.float(),
            "pred_sem": pred_sem.float(),
            "z_pix": z_pix,
            "z_sem": z_sem,
            "img_pix": img_pix,
            "img_sem": img_sem,
            "geo_ev": geo_ev,
        }

    def forward_from_base(
        self,
        base: dict,
        x_up_lanczos: torch.Tensor,
        gamma: torch.Tensor | float = 1.0,
        beta: float = 1.0,
        use_ckpt: bool = True,
        return_pisa_img: bool = False,
    ):
        if not isinstance(gamma, torch.Tensor) and float(gamma) == 0.0:
            zero_g = base["z_pix"].new_zeros((base["z_pix"].shape[0], 1, *base["z_pix"].shape[-2:]))
            zero_dz = base["z_pix"].new_zeros(base["z_pix"].shape)
            out = {
                "sr": base["img_pix"],
                "z_out": base["z_pix"],
                "z_pisa": base["z_pix"],
                "g": zero_g,
                "delta_z": zero_dz,
            }
            if return_pisa_img:
                out["sr_pisa"] = base["img_pix"]
            return out

        z_out, z_pisa, g, delta_z = self.rectifier(base["z_pix"], base["z_sem"], base["geo_ev"], gamma=gamma, beta=beta)
        if not isinstance(gamma, torch.Tensor) and float(beta) == 0.0 and float(gamma) == 1.0:
            sr = base["img_sem"]
        else:
            sr = self._decode_grad(z_out, x_up_lanczos, use_ckpt=use_ckpt)

        out = {
            "sr": sr,
            "z_out": z_out,
            "z_pisa": z_pisa,
            "g": g,
            "delta_z": delta_z,
        }
        if return_pisa_img:
            if not isinstance(gamma, torch.Tensor) and float(gamma) == 1.0:
                out["sr_pisa"] = base["img_sem"]
            else:
                with torch.no_grad():
                    out["sr_pisa"] = self._decode_no_grad(z_pisa, x_up_lanczos)
        return out

    @staticmethod
    def preprocess_lr_to_lanczos(lr_01: torch.Tensor, hr_hw: tuple[int, int]) -> torch.Tensor:
        """Exact PIL Lanczos x4 preprocessing matching official PiSA-SR."""
        outs = []
        arrs = (lr_01.detach().cpu().clamp(0.0, 1.0).numpy().transpose(0, 2, 3, 1) * 255.0).round().astype(np.uint8)
        th, tw = hr_hw[1], hr_hw[0]
        for a in arrs:
            up = Image.fromarray(a).resize((th, tw), resample=Image.Resampling.LANCZOS)
            outs.append(torch.from_numpy(np.array(up, dtype=np.float32).transpose(2, 0, 1).copy()) / 255.0)
        return torch.stack(outs, dim=0).to(device=lr_01.device, dtype=torch.float32)
