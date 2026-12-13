import math

import torch
from diffusers import AutoencoderKL, UNet2DConditionModel
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from transformers import AutoModel, AutoModelForDepthEstimation, AutoTokenizer, CLIPTextModel

from ggsr.losses.decoupled_gan_loss import MultiScaleGeoLoss
from ggsr.models.pisa_geo_rectifier import compute_pisa_geo_evidence


def haar_dwt(x: torch.Tensor):
    """Exact orthogonal 2x2 Haar DWT: [B, C, H, W] -> (ll, lh, hl, hh) each [B, C, H/2, W/2]."""
    x00 = x[..., 0::2, 0::2]
    x01 = x[..., 0::2, 1::2]
    x10 = x[..., 1::2, 0::2]
    x11 = x[..., 1::2, 1::2]
    ll = 0.5 * (x00 + x01 + x10 + x11)
    lh = 0.5 * (x00 + x01 - x10 - x11)
    hl = 0.5 * (x00 - x01 + x10 - x11)
    hh = 0.5 * (x00 - x01 - x10 + x11)
    return ll, lh, hl, hh


def haar_idwt(ll: torch.Tensor, lh: torch.Tensor, hl: torch.Tensor, hh: torch.Tensor) -> torch.Tensor:
    """Exact inverse of haar_dwt: (ll, lh, hl, hh) -> [B, C, H, W]."""
    x00 = 0.5 * (ll + lh + hl + hh)
    x01 = 0.5 * (ll + lh - hl - hh)
    x10 = 0.5 * (ll - lh + hl - hh)
    x11 = 0.5 * (ll - lh - hl + hh)
    b, c, h2, w2 = ll.shape
    out = ll.new_empty((b, c, h2 * 2, w2 * 2))
    out[..., 0::2, 0::2] = x00
    out[..., 0::2, 1::2] = x01
    out[..., 1::2, 0::2] = x10
    out[..., 1::2, 1::2] = x11
    return out


def adain_match(target_01: torch.Tensor, source_01: torch.Tensor) -> torch.Tensor:
    t = target_01.float()
    s = source_01.float()
    t_mean = t.mean(dim=(2, 3), keepdim=True)
    t_std = t.std(dim=(2, 3), keepdim=True)
    s_mean = s.mean(dim=(2, 3), keepdim=True)
    s_std = s.std(dim=(2, 3), keepdim=True)
    return (((t - t_mean) / (t_std + 1e-5)) * s_std + s_mean).clamp(0.0, 1.0)


class FrozenPriorExtractor(nn.Module):
    """Frozen DINOv2-Small + Depth-Anything-V2-Small for semantic structure & 3D normal/planarity."""

    def __init__(
        self,
        dino_dir: str = "checkpoints/dinov2-small",
        depth_dir: str = "checkpoints/depth-anything-v2-small",
        dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__()
        self.dtype = dtype
        self.dino = AutoModel.from_pretrained(dino_dir, torch_dtype=dtype).eval()
        self.depth = AutoModelForDepthEstimation.from_pretrained(depth_dir, torch_dtype=dtype).eval()
        for m in (self.dino, self.depth):
            for p in m.parameters():
                p.requires_grad_(False)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    @torch.no_grad()
    def forward(self, img_01: torch.Tensor):
        b, _, h, w = img_01.shape
        x_norm = (img_01.float() - self.mean) / self.std

        x_dino = F.interpolate(x_norm, size=(224, 224), mode="bicubic", align_corners=False).to(self.dtype)
        dino_tokens = self.dino(pixel_values=x_dino).last_hidden_state[:, 1:, :].float()
        dino_feat = dino_tokens.transpose(1, 2).reshape(b, 384, 16, 16)

        x_dep = F.interpolate(x_norm, size=(392, 392), mode="bicubic", align_corners=False).to(self.dtype)
        dep_raw = self.depth(pixel_values=x_dep).predicted_depth.float().unsqueeze(1)
        d_min = dep_raw.amin(dim=(2, 3), keepdim=True)
        d_max = dep_raw.amax(dim=(2, 3), keepdim=True)
        dep_n = (dep_raw - d_min) / (d_max - d_min + 1e-6)
        dep_hw = F.interpolate(dep_n, size=(h, w), mode="bilinear", align_corners=False)

        # Convert normalized depth to 3D surface normals (nx, ny, nz) + local planarity
        dzdx = F.pad(dep_hw[..., :, 2:] - dep_hw[..., :, :-2], (1, 1, 0, 0), mode="replicate") * 12.0
        dzdy = F.pad(dep_hw[..., 2:, :] - dep_hw[..., :-2, :], (0, 0, 1, 1), mode="replicate") * 12.0
        n_vec = torch.cat([-dzdx, -dzdy, torch.ones_like(dzdx)], dim=1)
        n_vec = n_vec / (torch.linalg.norm(n_vec, dim=1, keepdim=True) + 1e-6)
        n_mean = F.avg_pool2d(F.pad(n_vec, (4, 4, 4, 4), mode="replicate"), 9, stride=1)
        n_var = ((n_vec - n_mean) ** 2).sum(dim=1, keepdim=True)
        planarity = torch.exp(-8.0 * n_var).clamp(0.0, 1.0)
        normal_planarity = torch.cat([n_vec, planarity], dim=1)
        return dino_feat, normal_planarity


class StructTokenEncoder(nn.Module):
    """Maps frozen 16x16 DINOv2 + 3D normal/planarity + 2D pos enc -> 64 Structure Embeddings [B, 64, 1024]."""

    def __init__(self, in_ch: int = 384 + 4, hidden_dim: int = 512, out_dim: int = 1024):
        super().__init__()
        # 2D sinusoidal positional encoding on 8x8 grid: 16 channels (4 freqs * sin/cos * 2 axes)
        ys = torch.linspace(-1.0, 1.0, 8)
        xs = torch.linspace(-1.0, 1.0, 8)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        freqs = torch.tensor([1.0, 2.0, 4.0, 8.0]) * math.pi
        pos_list = []
        for f in freqs:
            pos_list.extend([torch.sin(f * gx), torch.cos(f * gx), torch.sin(f * gy), torch.cos(f * gy)])
        pos = torch.stack(pos_list, dim=0).unsqueeze(0)  # [1, 16, 8, 8]
        self.register_buffer("pos_8x8", pos)

        self.net = nn.Sequential(
            nn.LayerNorm(in_ch + 16),
            nn.Linear(in_ch + 16, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, out_dim),
            nn.LayerNorm(out_dim),
        )

    def forward(self, dino_feat: torch.Tensor, normal_planarity: torch.Tensor) -> torch.Tensor:
        d8 = F.adaptive_avg_pool2d(dino_feat.float(), (8, 8))
        n8 = F.adaptive_avg_pool2d(normal_planarity.float(), (8, 8))
        p8 = self.pos_8x8.expand(d8.shape[0], -1, -1, -1)
        tok = torch.cat([d8, n8, p8], dim=1).flatten(2).transpose(1, 2)  # [B, 64, 404]
        return self.net(tok)


class DecoupledStructAttnProcessor(nn.Module):
    """IP-Adapter style decoupled Cross-Attention over all 16 idle SD2.1 attn2 layers."""

    def __init__(self, query_dim: int, cross_dim: int, rank: int, ctx_ref: dict):
        super().__init__()
        self.ctx_ref = ctx_ref
        self.to_k_struct = nn.Sequential(
            nn.Linear(cross_dim, rank, bias=False),
            nn.SiLU(),
            nn.Linear(rank, query_dim, bias=False),
        )
        self.to_v_struct = nn.Sequential(
            nn.Linear(cross_dim, rank, bias=False),
            nn.SiLU(),
            nn.Linear(rank, query_dim, bias=False),
        )
        self.alpha = nn.Parameter(torch.zeros(1))

    def _sdpa_attn(self, attn, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, batch_size: int, attn_mask=None):
        head_dim = attn.inner_dim // attn.heads
        q = q.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        k = k.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        v = v.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=0.0, is_causal=False)
        return out.transpose(1, 2).reshape(batch_size, -1, attn.heads * head_dim)

    def __call__(
        self,
        attn,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        temb: torch.Tensor | None = None,
        *args,
        **kwargs,
    ) -> torch.Tensor:
        residual = hidden_states
        if attn.spatial_norm is not None:
            hidden_states = attn.spatial_norm(hidden_states, temb)
        input_ndim = hidden_states.ndim
        if input_ndim == 4:
            b, c, h, w = hidden_states.shape
            hidden_states = hidden_states.view(b, c, h * w).transpose(1, 2)

        b, seq_len, _ = hidden_states.shape
        enc = hidden_states if encoder_hidden_states is None else encoder_hidden_states
        if attn.group_norm is not None:
            hidden_states = attn.group_norm(hidden_states.transpose(1, 2)).transpose(1, 2)

        q = attn.to_q(hidden_states)
        k = attn.to_k(enc)
        v = attn.to_v(enc)

        if attention_mask is not None:
            attention_mask = attn.prepare_attention_mask(attention_mask, enc.shape[1], b)
            attention_mask = attention_mask.view(b, attn.heads, -1, attention_mask.shape[-1])

        out = self._sdpa_attn(attn, q, k, v, b, attn_mask=attention_mask)

        struct_tokens = self.ctx_ref.get("struct_tokens")
        active_scale = float(self.ctx_ref.get("active_scale", 0.0))
        if struct_tokens is not None and active_scale != 0.0:
            st = struct_tokens.to(dtype=self.to_k_struct[0].weight.dtype)
            ks = self.to_k_struct(st).to(dtype=q.dtype)
            vs = self.to_v_struct(st).to(dtype=q.dtype)
            out_s = self._sdpa_attn(attn, q, ks, vs, b, attn_mask=None)
            out = out + active_scale * torch.tanh(self.alpha).to(dtype=q.dtype) * out_s

        out = attn.to_out[0](out)
        out = attn.to_out[1](out)
        if input_ndim == 4:
            out = out.transpose(-1, -2).reshape(b, c, h, w)
        if attn.residual_connection:
            out = out + residual
        return out / attn.rescale_output_factor


class _ResStage(nn.Module):
    def __init__(self, in_ch: int, mid_ch: int, out_ch: int, stride: int = 2):
        super().__init__()
        self.down = nn.Conv2d(in_ch, mid_ch, 3, stride=stride, padding=1)
        self.norm1 = nn.GroupNorm(min(8, mid_ch), mid_ch)
        self.conv1 = nn.Conv2d(mid_ch, mid_ch, 3, padding=1)
        self.norm2 = nn.GroupNorm(min(8, mid_ch), mid_ch)
        self.conv2 = nn.Conv2d(mid_ch, mid_ch, 3, padding=1)
        self.zero_proj = nn.Conv2d(mid_ch, out_ch, 1)
        nn.init.zeros_(self.zero_proj.weight)
        nn.init.zeros_(self.zero_proj.bias)

    def forward(self, x: torch.Tensor):
        h = self.down(x)
        r = self.conv2(F.silu(self.norm2(self.conv1(F.silu(self.norm1(h))))))
        h = h + r
        return h, self.zero_proj(h)


class SpectralGeoEncoder(nn.Module):
    """Lightweight (~3.5M params) multi-scale T2I-Adapter injecting wavelet + structure-tensor + 3D-normal features."""

    def __init__(self, in_ch: int = 19):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, 64, 3, stride=2, padding=1),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.GroupNorm(8, 128),
            nn.SiLU(),
        )
        # Input at H/2 -> stem downsamples to H/8; narrow mid_ch keeps params ~3.5M instead of 95M
        self.s0 = _ResStage(128, 160, 320, stride=1)    # H/8
        self.s1 = _ResStage(160, 224, 640, stride=2)    # H/16
        self.s2 = _ResStage(224, 288, 1280, stride=2)   # H/32
        self.s3 = _ResStage(288, 320, 1280, stride=2)   # H/64

    def forward(self, img_pix: torch.Tensor, hf_pix: torch.Tensor, m_c2_s2: torch.Tensor, normal_plan: torch.Tensor):
        h2 = hf_pix.shape[-2:]
        x_in = torch.cat(
            [
                F.interpolate(img_pix.float(), size=h2, mode="bilinear", align_corners=False),
                hf_pix.float(),
                F.interpolate(m_c2_s2.float(), size=h2, mode="bilinear", align_corners=False),
                F.interpolate(normal_plan.float(), size=h2, mode="bilinear", align_corners=False),
            ],
            dim=1,
        )
        f = self.stem(x_in)
        f0, r0 = self.s0(f)
        f1, r1 = self.s1(f0)
        f2, r2 = self.s2(f1)
        _, r3 = self.s3(f2)
        return [r0, r1, r2, r3]


class WaveletRefineHead(nn.Module):
    """Cross-8x-VAE-bottleneck Haar high-frequency residual head (LH/HL/HH at H/2 x W/2)."""

    def __init__(self, in_ch: int = 25, width: int = 64):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(in_ch, width, 3, padding=1),
            nn.GroupNorm(8, width),
            nn.SiLU(),
            nn.Conv2d(width, width, 3, padding=1),
            nn.GroupNorm(8, width),
            nn.SiLU(),
            nn.Conv2d(width, width, 3, padding=1),
            nn.GroupNorm(8, width),
            nn.SiLU(),
        )
        self.out_conv = nn.Conv2d(width, 9, 3, padding=1)
        nn.init.zeros_(self.out_conv.weight)
        nn.init.zeros_(self.out_conv.bias)

    def forward(self, hf_vae: torch.Tensor, hf_pix: torch.Tensor, m_c2_s2: torch.Tensor, normal_plan: torch.Tensor):
        h2 = hf_vae.shape[-2:]
        x_in = torch.cat(
            [
                hf_vae.float(),
                hf_pix.float(),
                F.interpolate(m_c2_s2.float(), size=h2, mode="bilinear", align_corners=False),
                F.interpolate(normal_plan.float(), size=h2, mode="bilinear", align_corners=False),
            ],
            dim=1,
        )
        return self.out_conv(self.body(x_in))


class StructDiffSR(nn.Module):
    """Unified Structure-Guided Diffusion SR on Frozen Official CVPR'25 PiSA-SR."""

    def __init__(
        self,
        sd21_dir: str = "checkpoints/sd21-base",
        pisa_dir: str = "checkpoints/pisa-sr",
        dino_dir: str = "checkpoints/dinov2-small",
        depth_dir: str = "checkpoints/depth-anything-v2-small",
        base_dtype: torch.dtype = torch.bfloat16,
        attn_rank: int = 96,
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
        self.unet_full.enable_gradient_checkpointing()

        self.ms_geo = MultiScaleGeoLoss()
        self.prior_extractor = FrozenPriorExtractor(dino_dir=dino_dir, depth_dir=depth_dir, dtype=base_dtype)

        self.struct_token_enc = StructTokenEncoder()
        self.spectral_enc = SpectralGeoEncoder()
        self.wavelet_head = WaveletRefineHead()

        # Install decoupled structural cross-attention processors on ALL 16 attn2 layers
        self.struct_ctx = {"struct_tokens": None, "active_scale": 0.0}
        self.struct_attn_modules = nn.ModuleList()
        new_procs = {}
        named_mods = dict(self.unet_full.named_modules())
        for proc_key, old_proc in self.unet_full.attn_processors.items():
            if ".attn2." in proc_key:
                attn_name = proc_key.removesuffix(".processor")
                attn_mod = named_mods[attn_name]
                sp = DecoupledStructAttnProcessor(
                    query_dim=attn_mod.to_q.in_features,
                    cross_dim=attn_mod.to_k.in_features,
                    rank=attn_rank,
                    ctx_ref=self.struct_ctx,
                )
                self.struct_attn_modules.append(sp)
                new_procs[proc_key] = sp
            else:
                new_procs[proc_key] = old_proc
        self.unet_full.set_attn_processor(new_procs)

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
    def extract_base(self, x_up_lanczos: torch.Tensor):
        device = x_up_lanczos.device
        b = x_up_lanczos.shape[0]
        x_m1_1 = (x_up_lanczos.float() * 2.0 - 1.0).to(self.base_dtype)
        z = self.vae.encode(x_m1_1).latent_dist.mean * self.scale_f
        t_pisa = torch.ones((b,), device=device, dtype=torch.long)
        emb = self.empty_prompt_emb.to(device=device, dtype=self.base_dtype).expand(b, -1, -1)

        pred_pix = self.unet_pix(z, t_pisa, encoder_hidden_states=emb).sample
        self.struct_ctx["struct_tokens"] = None
        self.struct_ctx["active_scale"] = 0.0
        pred_sem_base = self.unet_full(z, t_pisa, encoder_hidden_states=emb).sample

        z_f = z.float()
        z_pix = z_f - pred_pix.float()
        z_sem_base = z_f - pred_sem_base.float()
        img_pix = self._decode_no_grad(z_pix, x_up_lanczos)
        img_sem_base = self._decode_no_grad(z_sem_base, x_up_lanczos)

        dino_feat, normal_planarity = self.prior_extractor(img_pix)
        geo_ev = compute_pisa_geo_evidence(self.ms_geo, img_pix, img_sem_base)
        struct_aux = torch.cat([normal_planarity[:, 0:2], geo_ev[:, 6:8]], dim=1)
        m_pix, c2_pix, s2_pix = self.ms_geo.extract_hr_geometry_field(img_pix)
        m_c2_s2 = torch.cat([m_pix, c2_pix, s2_pix], dim=1)
        _, lh_p, hl_p, hh_p = haar_dwt(img_pix)
        hf_pix = torch.cat([lh_p, hl_p, hh_p], dim=1)

        return {
            "z": z_f,
            "z_pix": z_pix,
            "z_sem_base": z_sem_base,
            "img_pix": img_pix,
            "img_sem_base": img_sem_base,
            "dino_feat": dino_feat,
            "normal_planarity": struct_aux,
            "struct_aux": struct_aux,
            "d_ori_n": geo_ev[:, 6:7],
            "m_c2_s2": m_c2_s2,
            "hf_pix": hf_pix,
        }

    def forward_from_base(
        self,
        base: dict,
        x_up_lanczos: torch.Tensor,
        gamma: float = 1.0,
        beta: float = 1.0,
        use_ckpt: bool = True,
    ):
        gamma_f = float(gamma)
        beta_f = float(beta)
        if gamma_f == 0.0:
            return {"sr": base["img_pix"], "d_hf": base["hf_pix"].new_zeros(base["hf_pix"].shape)}

        active_scale = gamma_f * beta_f
        if active_scale == 0.0:
            if gamma_f == 1.0:
                return {"sr": base["img_sem_base"], "d_hf": base["hf_pix"].new_zeros(base["hf_pix"].shape)}
            z_pisa = base["z_pix"] + gamma_f * (base["z_sem_base"] - base["z_pix"])
            return {"sr": self._decode_no_grad(z_pisa, x_up_lanczos), "d_hf": base["hf_pix"].new_zeros(base["hf_pix"].shape)}

        device = x_up_lanczos.device
        b = x_up_lanczos.shape[0]
        struct_tokens = self.struct_token_enc(base["dino_feat"], base["normal_planarity"])
        res_list = self.spectral_enc(base["img_pix"], base["hf_pix"], base["m_c2_s2"], base["normal_planarity"])
        res_scaled = [(r * active_scale).to(dtype=self.base_dtype) for r in res_list]

        # Ensure input latent has requires_grad=True so UNet checkpointed blocks propagate grads cleanly
        z_in = base["z"].detach().to(dtype=self.base_dtype)
        if torch.is_grad_enabled():
            z_in = z_in.requires_grad_(True)
        t_pisa = torch.ones((b,), device=device, dtype=torch.long)
        emb = self.empty_prompt_emb.to(device=device, dtype=self.base_dtype).expand(b, -1, -1)

        self.struct_ctx["struct_tokens"] = struct_tokens
        self.struct_ctx["active_scale"] = active_scale
        pred_sem = self.unet_full(
            z_in,
            t_pisa,
            encoder_hidden_states=emb,
            down_intrablock_additional_residuals=res_scaled,
        ).sample

        z_sem_struct = base["z"] - pred_sem.float()
        z_out = base["z_pix"] + gamma_f * (z_sem_struct - base["z_pix"])
        z_pisa = base["z_pix"] + gamma_f * (base["z_sem_base"] - base["z_pix"])
        x_vae = self._decode_grad(z_out, x_up_lanczos, use_ckpt=use_ckpt)

        ll_v, lh_v, hl_v, hh_v = haar_dwt(x_vae)
        hf_v = torch.cat([lh_v, hl_v, hh_v], dim=1)
        d_hf = self.wavelet_head(hf_v, base["hf_pix"], base["m_c2_s2"], base["normal_planarity"])
        hf_refined = hf_v + active_scale * d_hf
        lh_r, hl_r, hh_r = hf_refined.chunk(3, dim=1)
        x_out = haar_idwt(ll_v, lh_r, hl_r, hh_r).clamp(0.0, 1.0)
        return {
            "sr": x_out,
            "x_vae": x_vae,
            "d_hf": d_hf,
            "struct_tokens": struct_tokens,
            "z_out": z_out,
            "z_pisa": z_pisa,
        }

    def trainable_state_dict(self) -> dict:
        return {
            "struct_token_enc": self.struct_token_enc.state_dict(),
            "spectral_enc": self.spectral_enc.state_dict(),
            "wavelet_head": self.wavelet_head.state_dict(),
            "struct_attn_modules": self.struct_attn_modules.state_dict(),
        }

    def load_trainable_state_dict(self, sd: dict):
        self.struct_token_enc.load_state_dict(sd["struct_token_enc"], strict=True)
        self.spectral_enc.load_state_dict(sd["spectral_enc"], strict=True)
        self.wavelet_head.load_state_dict(sd["wavelet_head"], strict=True)
        self.struct_attn_modules.load_state_dict(sd["struct_attn_modules"], strict=True)

    def clear_ctx(self):
        self.struct_ctx["struct_tokens"] = None
        self.struct_ctx["active_scale"] = 0.0
