import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModel

from ggsr.losses.decoupled_gan_loss import MultiScaleGeoLoss


@torch.no_grad()
def extract_hr_struct_targets(ms_geo: MultiScaleGeoLoss, img_01: torch.Tensor) -> dict[str, torch.Tensor]:
    """Extract FP32 de-aliased geometry & contrast-normalized signed gradient targets from an image in [0, 1]."""
    img_f = img_01.float()
    m, c2, s2 = ms_geo.extract_hr_geometry_field(img_f)
    y = (img_f * ms_geo.luma).sum(1, keepdim=True)
    gx, gy = F.conv2d(F.pad(y, (1, 1, 1, 1), mode="replicate"), ms_geo.kernels).chunk(2, 1)
    mag = torch.sqrt(gx * gx + gy * gy + 1e-8)
    gx_norm = gx / (mag + 0.025)
    gy_norm = gy / (mag + 0.025)
    edge_norm = torch.sqrt(gx_norm * gx_norm + gy_norm * gy_norm + 1e-8).clamp(0.0, 1.0)
    return {
        "m": m.float(),
        "c2": c2.float(),
        "s2": s2.float(),
        "gx": gx_norm.float(),
        "gy": gy_norm.float(),
        "edge": edge_norm.float(),
    }


class FrozenDINOv2Extractor(nn.Module):
    """Frozen DINOv2-small patch-token extractor interpolated to target latent spatial size."""

    def __init__(self, dino_dir: str = "checkpoints/dinov2-small", dtype: torch.dtype = torch.bfloat16):
        super().__init__()
        self.dtype = dtype
        self.dino = AutoModel.from_pretrained(dino_dir).to(dtype=dtype)
        self.dino.eval()
        for p in self.dino.parameters():
            p.requires_grad_(False)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406])[None, :, None, None], persistent=False)
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225])[None, :, None, None], persistent=False)

    @torch.no_grad()
    def forward(self, img_01: torch.Tensor, out_hw: tuple[int, int]) -> torch.Tensor:
        h, w = img_01.shape[-2:]
        h_d = max(14, round(h / 14) * 14)
        w_d = max(14, round(w / 14) * 14)
        x = F.interpolate(img_01.float(), size=(h_d, w_d), mode="bilinear", align_corners=False)
        x = ((x - self.mean.to(x.device)) / self.std.to(x.device)).to(dtype=self.dtype)
        toks = self.dino(pixel_values=x).last_hidden_state[:, 1:, :]
        gh, gw = h_d // 14, w_d // 14
        feat = toks.permute(0, 2, 1).reshape(img_01.shape[0], toks.shape[-1], gh, gw).float()
        if (gh, gw) != tuple(out_hw):
            feat = F.interpolate(feat, size=out_hw, mode="bilinear", align_corners=False)
        return feat


class _ResBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        groups = min(8, channels)
        self.net = nn.Sequential(
            nn.GroupNorm(groups, channels),
            nn.SiLU(),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.GroupNorm(groups, channels),
            nn.SiLU(),
            nn.Conv2d(channels, channels, 3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class FFTSpectralBlock(nn.Module):
    """Resolution-agnostic 2D frequency-domain periodic lattice enhancer."""

    def __init__(self, channels: int):
        super().__init__()
        c2 = 2 * channels
        last = nn.Conv2d(c2, c2, 1)
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
        self.freq_mlp = nn.Sequential(
            nn.Conv2d(c2 + 3, c2, 1),
            nn.GroupNorm(min(8, c2), c2),
            nn.SiLU(),
            last,
        )
        self.spatial_conv = nn.Conv2d(channels, channels, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, _, h, w = x.shape
        with torch.amp.autocast("cuda", enabled=False):
            xf = x.float()
            z = torch.fft.rfft2(xf, norm="ortho")
            wf = z.shape[-1]
            fy = (torch.fft.fftfreq(h, device=x.device).abs() * 2.0).view(1, 1, h, 1).expand(b, 1, h, wf)
            fx = (torch.fft.rfftfreq(w, device=x.device) * 2.0).view(1, 1, 1, wf).expand(b, 1, h, wf)
            fr = torch.sqrt(fx * fx + fy * fy + 1e-8)
            z_in = torch.cat([z.real, z.imag, fx, fy, fr], dim=1)
            dr, di = self.freq_mlp(z_in).chunk(2, dim=1)
            y = torch.fft.irfft2(torch.complex(z.real + dr, z.imag + di), s=(h, w), norm="ortho")
            out = xf + self.spatial_conv(y)
        return out.to(dtype=x.dtype)


class GlobalSelfAttnBlock(nn.Module):
    """Non-local spatial self-similarity & ConvFFN block operating at H/8 x W/8."""

    def __init__(self, dim: int = 192, heads: int = 6):
        super().__init__()
        self.dim = dim
        self.heads = heads
        self.dw_pos = nn.Conv2d(dim, dim, 3, padding=1, groups=dim)
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

        self.norm2 = nn.LayerNorm(dim)
        hidden = dim * 2
        self.fc1 = nn.Linear(dim, hidden)
        self.dw_ffn = nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden)
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        x = x + self.dw_pos(x)
        seq = x.flatten(2).transpose(1, 2)  # [B, HW, C]

        h1 = self.norm1(seq)
        q, k, v = self.qkv(h1).chunk(3, dim=-1)
        head_dim = c // self.heads
        q = q.view(b, -1, self.heads, head_dim).transpose(1, 2)
        k = k.view(b, -1, self.heads, head_dim).transpose(1, 2)
        v = v.view(b, -1, self.heads, head_dim).transpose(1, 2)
        attn_out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)
        attn_out = attn_out.transpose(1, 2).reshape(b, h * w, c)
        seq = seq + self.proj(attn_out)

        h2 = self.fc1(self.norm2(seq)).transpose(1, 2).reshape(b, c * 2, h, w)
        h2 = F.silu(self.dw_ffn(h2)).flatten(2).transpose(1, 2)
        seq = seq + self.fc2(h2)
        return seq.transpose(1, 2).reshape(b, c, h, w)


class StructPriorPredictor(nn.Module):
    """Stage-1 strongly-supervised LR -> HR de-aliased structure & semantic sketch predictor."""

    def __init__(self, dino_dir: str = "checkpoints/dinov2-small", dino_dtype: torch.dtype = torch.bfloat16):
        super().__init__()
        self.ms_geo = MultiScaleGeoLoss()
        self.dino_extractor = FrozenDINOv2Extractor(dino_dir=dino_dir, dtype=dino_dtype)

        # Encoder: H -> H/2 -> H/4 (FFT) -> H/8 (DINO fusion + GlobalSelfAttn)
        self.enc1 = nn.Sequential(nn.Conv2d(7, 48, 3, padding=1), _ResBlock(48), _ResBlock(48))
        self.enc2 = nn.Sequential(nn.Conv2d(48, 96, 3, stride=2, padding=1), _ResBlock(96), _ResBlock(96))
        self.enc3 = nn.Sequential(
            nn.Conv2d(96, 144, 3, stride=2, padding=1),
            FFTSpectralBlock(144),
            _ResBlock(144),
            _ResBlock(144),
        )
        self.enc4_down = nn.Conv2d(144, 192, 3, stride=2, padding=1)
        self.dino_in_proj = nn.Sequential(
            nn.Conv2d(384, 192, 1),
            nn.GroupNorm(8, 192),
            nn.SiLU(),
        )
        self.enc4_fuse = nn.Sequential(
            nn.Conv2d(384, 192, 3, padding=1),
            nn.GroupNorm(8, 192),
            nn.SiLU(),
        )
        self.global_attn = nn.Sequential(
            GlobalSelfAttnBlock(192, heads=6),
            GlobalSelfAttnBlock(192, heads=6),
        )

        # Head A: HR DINOv2 residual de-aliasing head at H/8
        self.dino_head = nn.Sequential(
            nn.Conv2d(192, 256, 3, padding=1),
            nn.GroupNorm(8, 256),
            nn.SiLU(),
            nn.Conv2d(256, 384, 1),
        )

        # Decoder: H/8 -> H/4 (FFT) -> H/2 -> H
        self.dec3 = nn.Sequential(
            nn.Conv2d(192 + 144, 144, 3, padding=1),
            FFTSpectralBlock(144),
            _ResBlock(144),
        )
        self.dec2 = nn.Sequential(
            nn.Conv2d(144 + 96, 96, 3, padding=1),
            _ResBlock(96),
            _ResBlock(96),
        )
        self.dec1 = nn.Sequential(
            nn.Conv2d(96 + 48, 48, 3, padding=1),
            _ResBlock(48),
            _ResBlock(48),
        )

        # Head B: Explicit HR geometry sketch [logit_m, rc2, rs2, gx, gy]
        self.sketch_head = nn.Sequential(
            nn.Conv2d(48, 48, 3, padding=1),
            nn.GroupNorm(8, 48),
            nn.SiLU(),
            nn.Conv2d(48, 5, 3, padding=1),
        )

    def trainable_named_parameters(self):
        for name, p in self.named_parameters():
            if not name.startswith("dino_extractor.") and p.requires_grad:
                yield name, p

    def trainable_parameters(self):
        for _, p in self.trainable_named_parameters():
            yield p

    def trainable_state_dict(self) -> dict[str, torch.Tensor]:
        return {
            k: v.detach().cpu()
            for k, v in self.state_dict().items()
            if not k.startswith("dino_extractor.") and not k.startswith("ms_geo.")
        }

    def load_trainable_state_dict(self, sd: dict[str, torch.Tensor]):
        missing, unexpected = self.load_state_dict(sd, strict=False)
        bad_missing = [k for k in missing if not k.startswith("dino_extractor.") and not k.startswith("ms_geo.")]
        if bad_missing or unexpected:
            raise RuntimeError(f"State dict mismatch: missing={bad_missing}, unexpected={unexpected}")

    def forward(self, x_up: torch.Tensor, dino_lr: torch.Tensor | None = None) -> dict:
        h, w = x_up.shape[-2:]
        with torch.no_grad():
            lr_t = extract_hr_struct_targets(self.ms_geo, x_up)
            if dino_lr is None:
                dino_lr = self.dino_extractor(x_up, (h // 8, w // 8))

        x_in = torch.cat([x_up.float(), lr_t["m"], lr_t["c2"], lr_t["s2"], lr_t["edge"]], dim=1)
        e1 = self.enc1(x_in)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4_raw = self.enc4_down(e3)
        d_proj = self.dino_in_proj(dino_lr.float())
        e4 = self.global_attn(self.enc4_fuse(torch.cat([e4_raw, d_proj], dim=1)))

        dino_hr_pred = dino_lr.float() + self.dino_head(e4).float()

        d3 = self.dec3(torch.cat([F.interpolate(e4, size=e3.shape[-2:], mode="bilinear", align_corners=False), e3], dim=1))
        d2 = self.dec2(torch.cat([F.interpolate(d3, size=e2.shape[-2:], mode="bilinear", align_corners=False), e2], dim=1))
        d1 = self.dec1(torch.cat([F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False), e1], dim=1))

        raw = self.sketch_head(d1).float()
        logit_m = raw[:, 0:1]
        m = torch.sigmoid(logit_m)
        rc2, rs2 = raw[:, 1:2], raw[:, 2:3]
        ncs = torch.sqrt(rc2 * rc2 + rs2 * rs2 + 1e-6)
        c2 = rc2 / ncs
        s2 = rs2 / ncs
        gx = torch.tanh(raw[:, 3:4])
        gy = torch.tanh(raw[:, 4:5])
        edge = torch.sqrt(gx * gx + gy * gy + 1e-8).clamp(0.0, 1.0)

        return {
            "logit_m": logit_m,
            "m": m,
            "c2": c2,
            "s2": s2,
            "gx": gx,
            "gy": gy,
            "edge": edge,
            "dino_hr_pred": dino_hr_pred,
            "feats": {"f8": e4, "f4": d3, "f2": d2, "f1": d1},
        }



class StructPriorPredictorV2(nn.Module):
    """Multi-hypothesis diffusion consensus + spectral/non-local HR structure rectifier."""

    def __init__(self, dino_dir: str = "checkpoints/dinov2-small", dino_dtype: torch.dtype = torch.bfloat16):
        super().__init__()
        self.ms_geo = MultiScaleGeoLoss()
        self.dino_extractor = FrozenDINOv2Extractor(dino_dir=dino_dir, dtype=dino_dtype)

        # 26ch input: [x_up, img_pix, img_sem (9)] + 3x[m, c2, s2, gx, gy (15)] + [ori_conflict, phantom_crack (2)]
        self.enc1 = nn.Sequential(nn.Conv2d(26, 48, 3, padding=1), _ResBlock(48), _ResBlock(48))
        self.enc2 = nn.Sequential(nn.Conv2d(48, 96, 3, stride=2, padding=1), _ResBlock(96), _ResBlock(96))
        self.enc3 = nn.Sequential(
            nn.Conv2d(96, 144, 3, stride=2, padding=1),
            FFTSpectralBlock(144),
            _ResBlock(144),
            _ResBlock(144),
        )
        self.enc4_down = nn.Conv2d(144, 192, 3, stride=2, padding=1)
        self.dino_in_proj = nn.Sequential(
            nn.Conv2d(768, 192, 1),
            nn.GroupNorm(8, 192),
            nn.SiLU(),
        )
        self.enc4_fuse = nn.Sequential(
            nn.Conv2d(384, 192, 3, padding=1),
            nn.GroupNorm(8, 192),
            nn.SiLU(),
        )
        self.global_attn = nn.Sequential(
            GlobalSelfAttnBlock(192, heads=6),
            GlobalSelfAttnBlock(192, heads=6),
        )

        # Head A: Consensus + residual HR DINOv2 de-aliasing at H/8
        gate_last = nn.Conv2d(64, 1, 1)
        nn.init.normal_(gate_last.weight, std=1e-3)
        nn.init.zeros_(gate_last.bias)
        self.dino_gate_head = nn.Sequential(
            nn.Conv2d(192, 64, 3, padding=1),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            gate_last,
        )
        delta_last = nn.Conv2d(256, 384, 1)
        nn.init.normal_(delta_last.weight, std=1e-3)
        nn.init.zeros_(delta_last.bias)
        self.dino_delta_head = nn.Sequential(
            nn.Conv2d(192, 256, 3, padding=1),
            nn.GroupNorm(8, 256),
            nn.SiLU(),
            delta_last,
        )

        # Decoder: H/8 -> H/4 (FFT) -> H/2 -> H
        self.dec3 = nn.Sequential(
            nn.Conv2d(192 + 144, 144, 3, padding=1),
            FFTSpectralBlock(144),
            _ResBlock(144),
        )
        self.dec2 = nn.Sequential(
            nn.Conv2d(144 + 96, 96, 3, padding=1),
            _ResBlock(96),
            _ResBlock(96),
        )
        self.dec1 = nn.Sequential(
            nn.Conv2d(96 + 48, 48, 3, padding=1),
            _ResBlock(48),
            _ResBlock(48),
        )

        # Head B: 3-way consensus softmax + residual logits/angles/gradients [w0, w1, w2, d_m, d_c2, d_s2, d_gx, d_gy]
        sketch_last = nn.Conv2d(48, 8, 3, padding=1)
        nn.init.normal_(sketch_last.weight, std=1e-3)
        with torch.no_grad():
            sketch_last.bias.copy_(torch.tensor([-1.5, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0]))
        self.sketch_head = nn.Sequential(
            nn.Conv2d(48, 48, 3, padding=1),
            nn.GroupNorm(8, 48),
            nn.SiLU(),
            sketch_last,
        )

    def trainable_named_parameters(self):
        for name, p in self.named_parameters():
            if not name.startswith("dino_extractor.") and p.requires_grad:
                yield name, p

    def trainable_parameters(self):
        for _, p in self.trainable_named_parameters():
            yield p

    def trainable_state_dict(self) -> dict[str, torch.Tensor]:
        return {
            k: v.detach().cpu()
            for k, v in self.state_dict().items()
            if not k.startswith("dino_extractor.") and not k.startswith("ms_geo.")
        }

    def load_trainable_state_dict(self, sd: dict[str, torch.Tensor]):
        missing, unexpected = self.load_state_dict(sd, strict=False)
        bad_missing = [k for k in missing if not k.startswith("dino_extractor.") and not k.startswith("ms_geo.")]
        if bad_missing or unexpected:
            raise RuntimeError(f"State dict mismatch: missing={bad_missing}, unexpected={unexpected}")

    def forward(
        self,
        x_up: torch.Tensor,
        img_pix: torch.Tensor,
        img_sem: torch.Tensor,
        dino_pix: torch.Tensor | None = None,
        dino_sem: torch.Tensor | None = None,
    ) -> dict:
        h, w = x_up.shape[-2:]
        with torch.no_grad():
            st_lr = extract_hr_struct_targets(self.ms_geo, x_up)
            st_pix = extract_hr_struct_targets(self.ms_geo, img_pix)
            st_sem = extract_hr_struct_targets(self.ms_geo, img_sem)
            if dino_pix is None:
                dino_pix = self.dino_extractor(img_pix, (h // 8, w // 8))
            if dino_sem is None:
                dino_sem = self.dino_extractor(img_sem, (h // 8, w // 8))
            ori_conflict = (0.5 * (1.0 - (st_pix["c2"] * st_sem["c2"] + st_pix["s2"] * st_sem["s2"]))).clamp(0.0, 1.0)
            phantom_crack = (st_sem["m"] - st_pix["m"]).clamp(0.0, 1.0)

        x_in = torch.cat(
            [
                x_up.float(),
                img_pix.float(),
                img_sem.float(),
                st_lr["m"], st_lr["c2"], st_lr["s2"], st_lr["gx"], st_lr["gy"],
                st_pix["m"], st_pix["c2"], st_pix["s2"], st_pix["gx"], st_pix["gy"],
                st_sem["m"], st_sem["c2"], st_sem["s2"], st_sem["gx"], st_sem["gy"],
                ori_conflict,
                phantom_crack,
            ],
            dim=1,
        )
        e1 = self.enc1(x_in)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4_raw = self.enc4_down(e3)
        d_proj = self.dino_in_proj(torch.cat([dino_pix.float(), dino_sem.float()], dim=1))
        e4 = self.global_attn(self.enc4_fuse(torch.cat([e4_raw, d_proj], dim=1)))

        g_dino = torch.sigmoid(self.dino_gate_head(e4).float())
        dino_delta = self.dino_delta_head(e4).float()
        dino_hr_pred = g_dino * dino_sem.float() + (1.0 - g_dino) * dino_pix.float() + dino_delta

        d3 = self.dec3(torch.cat([F.interpolate(e4, size=e3.shape[-2:], mode="bilinear", align_corners=False), e3], dim=1))
        d2 = self.dec2(torch.cat([F.interpolate(d3, size=e2.shape[-2:], mode="bilinear", align_corners=False), e2], dim=1))
        d1 = self.dec1(torch.cat([F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False), e1], dim=1))

        raw = self.sketch_head(d1).float()
        w_prob = F.softmax(raw[:, 0:3], dim=1)
        w0, w1, w2 = w_prob[:, 0:1], w_prob[:, 1:2], w_prob[:, 2:3]

        m_base = (w0 * st_lr["m"] + w1 * st_pix["m"] + w2 * st_sem["m"]).clamp(0.02, 0.98)
        logit_m = torch.logit(m_base) + raw[:, 3:4]
        m = torch.sigmoid(logit_m)

        rc2 = w0 * st_lr["c2"] + w1 * st_pix["c2"] + w2 * st_sem["c2"] + raw[:, 4:5]
        rs2 = w0 * st_lr["s2"] + w1 * st_pix["s2"] + w2 * st_sem["s2"] + raw[:, 5:6]
        ncs = torch.sqrt(rc2 * rc2 + rs2 * rs2 + 1e-6)
        c2 = rc2 / ncs
        s2 = rs2 / ncs

        gx_base = (w0 * st_lr["gx"] + w1 * st_pix["gx"] + w2 * st_sem["gx"]).clamp(-0.95, 0.95)
        gy_base = (w0 * st_lr["gy"] + w1 * st_pix["gy"] + w2 * st_sem["gy"]).clamp(-0.95, 0.95)
        gx = torch.tanh(torch.atanh(gx_base) + raw[:, 6:7])
        gy = torch.tanh(torch.atanh(gy_base) + raw[:, 7:8])
        edge = torch.sqrt(gx * gx + gy * gy + 1e-8).clamp(0.0, 1.0)

        return {
            "logit_m": logit_m,
            "m": m,
            "c2": c2,
            "s2": s2,
            "gx": gx,
            "gy": gy,
            "edge": edge,
            "weights": w_prob,
            "dino_hr_pred": dino_hr_pred,
            "feats": {"f8": e4, "f4": d3, "f2": d2, "f1": d1},
        }
