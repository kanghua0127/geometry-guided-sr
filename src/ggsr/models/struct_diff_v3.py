import torch
from diffusers import AutoencoderKL, UNet2DConditionModel
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from transformers import AutoTokenizer, CLIPTextModel

from ggsr.losses.decoupled_gan_loss import MultiScaleGeoLoss
from ggsr.models.struct_diff_sr import adain_match
from ggsr.models.struct_prior_net import (
    StructPriorPredictorV2,
    _ResBlock,
    extract_hr_struct_targets,
)


def extract_differentiable_signed_grad(ms_geo: MultiScaleGeoLoss, img_01: torch.Tensor):
    """Differentiable FP32 contrast-normalized Sobel gradient for geometric supervision."""
    y = (img_01.float() * ms_geo.luma).sum(1, keepdim=True)
    gx, gy = F.conv2d(F.pad(y, (1, 1, 1, 1), mode="replicate"), ms_geo.kernels).chunk(2, 1)
    mag = torch.sqrt(gx * gx + gy * gy + 1e-8)
    return gx / (mag + 0.025), gy / (mag + 0.025)


class SFTWrappedResnet(nn.Module):
    """Wraps a frozen UNet ResNet block to apply spatial-SFT modulation (1 + g)*h + b."""

    def __init__(self, resnet: nn.Module, stage_name: str, ctx_ref: dict):
        super().__init__()
        self.resnet = resnet
        self.stage_name = stage_name
        self.ctx_ref = ctx_ref
        self.in_channels = getattr(resnet, "in_channels", None)
        self.out_channels = getattr(resnet, "out_channels", None)

    def forward(self, input_tensor: torch.Tensor, temb: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        h = self.resnet(input_tensor, temb, *args, **kwargs)
        sft_dict = self.ctx_ref.get("sft")
        scale = float(self.ctx_ref.get("active_scale", 0.0))
        if sft_dict is not None and scale != 0.0 and self.stage_name in sft_dict:
            g_raw, b_raw = sft_dict[self.stage_name]
            if g_raw.shape[-2:] != h.shape[-2:]:
                g_raw = F.interpolate(g_raw, size=h.shape[-2:], mode="bilinear", align_corners=False)
                b_raw = F.interpolate(b_raw, size=h.shape[-2:], mode="bilinear", align_corners=False)
            g = (scale * 0.5 * torch.tanh(g_raw)).to(dtype=h.dtype)
            b = (scale * b_raw).to(dtype=h.dtype)
            gate_sft = self.ctx_ref.get("gate_sft")
            if gate_sft is not None:
                g_mask = gate_sft.float()
                if g_mask.shape[-2:] != h.shape[-2:]:
                    g_mask = F.interpolate(g_mask, size=h.shape[-2:], mode="bilinear", align_corners=False)
                g_mask_d = g_mask.to(dtype=h.dtype)
                g = g * g_mask_d
                b = b * g_mask_d
            h = h * (1.0 + g) + b
        return h


class _ZeroInitSFTHead(nn.Module):
    """Stage-specific zero-initialized 128-ch conv head producing (gamma_raw, beta_raw)."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        last = nn.Conv2d(128, 2 * out_ch, 1)
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, 128, 3, padding=1),
            nn.GroupNorm(8, 128),
            nn.SiLU(),
            last,
        )

    def forward(self, x: torch.Tensor):
        return self.net(x).float().chunk(2, dim=1)


class FullUNetSFTPyramid(nn.Module):
    """Multi-scale structural pyramid projecting Stage-1 sketch + feats to all 9 UNet stages."""

    STAGE_SPECS = (
        ("down0", "c8", 192, 320),
        ("down1", "c16", 256, 640),
        ("down2", "c32", 320, 1280),
        ("down3", "c64", 320, 1280),
        ("mid", "c64", 320, 1280),
        ("up0", "c64", 320, 1280),
        ("up1", "c32", 320, 1280),
        ("up2", "c16", 256, 640),
        ("up3", "c8", 192, 320),
    )

    def __init__(self):
        super().__init__()
        self.s_h8 = nn.Sequential(
            nn.Conv2d(9, 32, 3, stride=2, padding=1),
            nn.GroupNorm(8, 32),
            nn.SiLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.Conv2d(64, 64, 3, stride=2, padding=1),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
        )
        self.f4_h8 = nn.Sequential(
            nn.Conv2d(144, 64, 3, stride=2, padding=1),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
        )
        self.c8_proj = nn.Sequential(
            nn.Conv2d(64 + 64 + 192, 192, 3, padding=1),
            nn.GroupNorm(8, 192),
            nn.SiLU(),
            _ResBlock(192),
        )
        self.c16_down = nn.Sequential(nn.Conv2d(192, 256, 3, stride=2, padding=1), _ResBlock(256))
        self.c32_down = nn.Sequential(nn.Conv2d(256, 320, 3, stride=2, padding=1), _ResBlock(320))
        self.c64_down = nn.Sequential(nn.Conv2d(320, 320, 3, stride=2, padding=1), _ResBlock(320))

        self.sft_heads = nn.ModuleDict(
            {name: _ZeroInitSFTHead(in_c, out_c) for name, _, in_c, out_c in self.STAGE_SPECS}
        )

    def forward(self, sketch_hr: torch.Tensor, f4: torch.Tensor, f8: torch.Tensor):
        s8 = self.s_h8(sketch_hr.float())
        f4_8 = self.f4_h8(f4.float())
        c8 = self.c8_proj(torch.cat([s8, f4_8, f8.float()], dim=1))
        c16 = self.c16_down(c8)
        c32 = self.c32_down(c16)
        c64 = self.c64_down(c32)
        scales = {"c8": c8, "c16": c16, "c32": c32, "c64": c64}
        sft_dict = {name: self.sft_heads[name](scales[sc_key]) for name, sc_key, _, _ in self.STAGE_SPECS}
        return sft_dict, c8, c32


class HRStructTokenProjector(nn.Module):
    """Projects distilled HR DINOv2 + fine/periodic features into 80 unified 768-d tokens."""

    def __init__(self, struct_dim: int = 768):
        super().__init__()
        self.fine_proj = nn.Linear(384 + 192, struct_dim)
        self.coarse_proj = nn.Linear(320, struct_dim)
        self.pos_64 = nn.Parameter(torch.randn(1, 64, struct_dim) * 0.02)
        self.pos_16 = nn.Parameter(torch.randn(1, 16, struct_dim) * 0.02)
        self.norm_in = nn.LayerNorm(struct_dim)
        self.enc = nn.TransformerEncoderLayer(
            d_model=struct_dim,
            nhead=8,
            dim_feedforward=struct_dim * 2,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.norm_out = nn.LayerNorm(struct_dim)

    def forward(self, dino_hr_pred: torch.Tensor, c8: torch.Tensor, c32: torch.Tensor) -> torch.Tensor:
        fine = torch.cat([dino_hr_pred.float(), c8.float()], dim=1)
        fine = F.adaptive_avg_pool2d(fine, (8, 8)).flatten(2).transpose(1, 2)  # [B, 64, 576]
        t_fine = self.fine_proj(fine) + self.pos_64

        coarse = F.adaptive_avg_pool2d(c32.float(), (4, 4)).flatten(2).transpose(1, 2)  # [B, 16, 320]
        t_coarse = self.coarse_proj(coarse) + self.pos_16

        toks = self.norm_in(torch.cat([t_fine, t_coarse], dim=1))
        toks = self.norm_out(self.enc(toks))
        return toks


class DecoupledStructAttnV3(nn.Module):
    """Decoupled structural cross-attention on attn2 with alpha=0.5 & zero-init V for immediate Step-1 grad."""

    def __init__(self, query_dim: int, struct_dim: int = 768, rank: int = 96, ctx_ref: dict | None = None):
        super().__init__()
        self.ctx_ref = ctx_ref if ctx_ref is not None else {}
        self.to_k_struct = nn.Sequential(
            nn.Linear(struct_dim, rank, bias=False),
            nn.SiLU(),
            nn.Linear(rank, query_dim, bias=False),
        )
        v_out = nn.Linear(rank, query_dim, bias=False)
        nn.init.zeros_(v_out.weight)
        self.to_v_struct = nn.Sequential(
            nn.Linear(struct_dim, rank, bias=False),
            nn.SiLU(),
            v_out,
        )
        self.alpha = nn.Parameter(torch.full((1,), 0.5))

    def _sdpa_attn(self, attn, q, k, v, batch_size, attn_mask=None):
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

        b, _, _ = hidden_states.shape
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
            gate_attn = self.ctx_ref.get("gate_attn")
            if gate_attn is not None:
                seq_len = out_s.shape[1]
                lat_h, lat_w = gate_attn.shape[-2:]
                stride = (lat_h * lat_w / float(seq_len)) ** 0.5
                th = max(1, int(round(lat_h / stride)))
                tw = max(1, seq_len // th)
                g_tok = F.interpolate(gate_attn.float(), size=(th, tw), mode="bilinear", align_corners=False)
                g_tok = g_tok.flatten(2).transpose(1, 2).to(dtype=out_s.dtype)  # [B, seq, 1]
                out_s = out_s * g_tok
            out = out + (active_scale * self.alpha).to(dtype=q.dtype) * out_s

        out = attn.to_out[0](out)
        out = attn.to_out[1](out)
        if input_ndim == 4:
            out = out.transpose(-1, -2).reshape(b, c, h, w)
        if attn.residual_connection:
            out = out + residual
        return out / attn.rescale_output_factor


class StructDiffV3(nn.Module):
    """Stage-2 Structure-Guided Diffusion SR: frozen Stage-1 prior -> 9-stage UNet SFT + 16x attn2."""

    def __init__(
        self,
        sd21_dir: str = "checkpoints/sd21-base",
        pisa_dir: str = "checkpoints/pisa-sr",
        dino_dir: str = "checkpoints/dinov2-small",
        prior_ckpt: str = "runs/phase_f_stage1/struct_prior_v2/last.pth",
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
        self.prior_net = StructPriorPredictorV2(dino_dir=dino_dir, dino_dtype=base_dtype)
        if prior_ckpt:
            sd = torch.load(prior_ckpt, map_location="cpu", weights_only=True)
            self.prior_net.load_trainable_state_dict(sd["ema"])
        self.prior_net.eval()
        for p in self.prior_net.parameters():
            p.requires_grad_(False)

        # Trainable Stage-2 modules
        self.sft_pyramid = FullUNetSFTPyramid()
        self.token_proj = HRStructTokenProjector(struct_dim=768)

        self.struct_ctx = {"sft": None, "struct_tokens": None, "active_scale": 0.0, "gate_sft": None, "gate_attn": None}

        # Wrap all 9 UNet stages (down0..3, mid, up0..3) resnets[-1] with SFT
        for i, blk in enumerate(self.unet_full.down_blocks):
            blk.resnets[-1] = SFTWrappedResnet(blk.resnets[-1], f"down{i}", self.struct_ctx)
        self.unet_full.mid_block.resnets[-1] = SFTWrappedResnet(
            self.unet_full.mid_block.resnets[-1], "mid", self.struct_ctx
        )
        for i, blk in enumerate(self.unet_full.up_blocks):
            blk.resnets[-1] = SFTWrappedResnet(blk.resnets[-1], f"up{i}", self.struct_ctx)

        # Install decoupled structural cross-attention on all 16 attn2 layers
        self.struct_attn_modules = nn.ModuleList()
        new_procs = {}
        named_mods = dict(self.unet_full.named_modules())
        for proc_key, old_proc in self.unet_full.attn_processors.items():
            if ".attn2." in proc_key:
                attn_name = proc_key.removesuffix(".processor")
                attn_mod = named_mods[attn_name]
                sp = DecoupledStructAttnV3(
                    query_dim=attn_mod.to_q.in_features,
                    struct_dim=768,
                    rank=attn_rank,
                    ctx_ref=self.struct_ctx,
                )
                self.struct_attn_modules.append(sp)
                new_procs[proc_key] = sp
            else:
                new_procs[proc_key] = old_proc
        self.unet_full.set_attn_processor(new_procs)

    def trainable_named_parameters(self):
        for prefix, mod in (
            ("sft_pyramid", self.sft_pyramid),
            ("token_proj", self.token_proj),
            ("struct_attn_modules", self.struct_attn_modules),
        ):
            for name, p in mod.named_parameters():
                if p.requires_grad:
                    yield f"{prefix}.{name}", p

    def trainable_parameters(self):
        for _, p in self.trainable_named_parameters():
            yield p

    def trainable_state_dict(self) -> dict[str, torch.Tensor]:
        return {
            "sft_pyramid": {k: v.detach().cpu() for k, v in self.sft_pyramid.state_dict().items()},
            "token_proj": {k: v.detach().cpu() for k, v in self.token_proj.state_dict().items()},
            "struct_attn_modules": {k: v.detach().cpu() for k, v in self.struct_attn_modules.state_dict().items()},
        }

    def load_trainable_state_dict(self, sd: dict):
        self.sft_pyramid.load_state_dict(sd["sft_pyramid"], strict=True)
        self.token_proj.load_state_dict(sd["token_proj"], strict=True)
        self.struct_attn_modules.load_state_dict(sd["struct_attn_modules"], strict=True)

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

    def clear_ctx(self):
        self.struct_ctx["sft"] = None
        self.struct_ctx["struct_tokens"] = None
        self.struct_ctx["active_scale"] = 0.0
        self.struct_ctx["gate_sft"] = None
        self.struct_ctx["gate_attn"] = None

    @torch.no_grad()
    def compute_gate(self, base: dict, cfg: dict):
        """Recompute (g_pix, g_lat) from cached Stage-1 priors with a configurable gate."""
        kind = cfg.get("kind", "m")
        thr = float(cfg.get("thr", 0.22))
        width = float(cfg.get("width", 0.45))
        dil = int(cfg.get("dil", 0))
        m_hat = base["m_hat"].float()
        d_ori = base["d_ori_joint"].float()
        if kind == "m":
            src = m_hat
        elif kind == "me":
            src = m_hat * base["edge_hat"].float()
        else:
            raise ValueError(f"Unknown gate kind: {kind}")
        if dil > 0:
            src = F.max_pool2d(src, kernel_size=2 * dil + 1, stride=1, padding=dil)
        raw = torch.maximum(src, 0.85 * d_ori)
        g_pix = ((raw - thr) / width).clamp(0.0, 1.0)
        for _ in range(2):
            g_pix = F.conv2d(F.pad(g_pix, (2, 2, 2, 2), mode="replicate"), self.ms_geo.smooth1).clamp(0.0, 1.0)
        g_lat = F.avg_pool2d(g_pix, kernel_size=8, stride=8)
        return g_pix, g_lat

    @torch.no_grad()
    def extract_base(self, x_up_lanczos: torch.Tensor) -> dict:
        self.clear_ctx()
        device = x_up_lanczos.device
        b = x_up_lanczos.shape[0]
        x_m1_1 = (x_up_lanczos.float() * 2.0 - 1.0).to(self.base_dtype)
        z = self.vae.encode(x_m1_1).latent_dist.mean * self.scale_f
        t_pisa = torch.ones((b,), device=device, dtype=torch.long)
        emb = self.empty_prompt_emb.to(device=device, dtype=self.base_dtype).expand(b, -1, -1)

        pred_pix = self.unet_pix(z, t_pisa, encoder_hidden_states=emb).sample
        pred_sem_base = self.unet_full(z, t_pisa, encoder_hidden_states=emb).sample

        z_f = z.float()
        z_pix = z_f - pred_pix.float()
        z_sem_base = z_f - pred_sem_base.float()
        img_pix = self._decode_no_grad(z_pix, x_up_lanczos)
        img_sem_base = self._decode_no_grad(z_sem_base, x_up_lanczos)

        prior_out = self.prior_net(x_up_lanczos, img_pix, img_sem_base)
        sketch_hr = torch.cat(
            [
                prior_out["m"],
                prior_out["c2"],
                prior_out["s2"],
                prior_out["gx"],
                prior_out["gy"],
                prior_out["edge"],
                prior_out["weights"],
            ],
            dim=1,
        )
        st_pix = extract_hr_struct_targets(self.ms_geo, img_pix)
        st_sem = extract_hr_struct_targets(self.ms_geo, img_sem_base)
        d_crack = (st_sem["m"] - st_pix["m"]).clamp(0.0, 1.0)

        dis_ps = (0.5 * (1.0 - (st_pix["c2"] * st_sem["c2"] + st_pix["s2"] * st_sem["s2"]))).clamp(0.0, 1.0)
        conf_joint = torch.sqrt((st_pix["m"] * st_sem["m"]).clamp_min(0.0))
        d_ori_joint = ((conf_joint * dis_ps) / 0.18).clamp(0.0, 1.0)
        m_hat = prior_out["m"]
        raw_g = torch.maximum(m_hat, 0.85 * d_ori_joint)
        g_pix = ((raw_g - 0.22) / 0.45).clamp(0.0, 1.0)
        for _ in range(2):
            g_pix = F.conv2d(F.pad(g_pix, (2, 2, 2, 2), mode="replicate"), self.ms_geo.smooth1).clamp(0.0, 1.0)
        g_lat = F.avg_pool2d(g_pix, kernel_size=8, stride=8)

        return {
            "z": z_f,
            "z_pix": z_pix,
            "z_sem_base": z_sem_base,
            "img_pix": img_pix,
            "img_sem_base": img_sem_base,
            "sketch_hr": sketch_hr,
            "f4": prior_out["feats"]["f4"],
            "f8": prior_out["feats"]["f8"],
            "dino_hr_pred": prior_out["dino_hr_pred"],
            "d_crack": d_crack,
            "g_pix": g_pix,
            "g_lat": g_lat,
            "m_hat": m_hat,
            "edge_hat": prior_out["edge"],
            "d_ori_joint": d_ori_joint,
        }

    def forward_from_base(
        self,
        base: dict,
        x_up_lanczos: torch.Tensor,
        gamma: float = 1.0,
        beta: float = 1.0,
        use_ckpt: bool = True,
        gate_mode: str = "none",
        use_sft: bool = True,
        use_attn: bool = True,
    ) -> dict:
        assert gate_mode in ("none", "lat", "dual", "dual_attn"), f"Unknown gate_mode: {gate_mode}"
        gamma_f = float(gamma)
        beta_f = float(beta)
        z_pisa = base["z_pix"] + gamma_f * (base["z_sem_base"] - base["z_pix"])

        if gamma_f == 0.0:
            self.clear_ctx()
            return {"sr": base["img_pix"], "z_out": base["z_pix"], "z_pisa": base["z_pix"]}

        active_scale = gamma_f * beta_f
        if active_scale == 0.0:
            self.clear_ctx()
            sr_0 = base["img_sem_base"] if gamma_f == 1.0 else self._decode_no_grad(z_pisa, x_up_lanczos)
            return {"sr": sr_0, "z_out": z_pisa, "z_pisa": z_pisa}

        device = x_up_lanczos.device
        b = x_up_lanczos.shape[0]
        t_pisa = torch.ones((b,), device=device, dtype=torch.long)
        emb = self.empty_prompt_emb.to(device=device, dtype=self.base_dtype).expand(b, -1, -1)

        sft_dict, c8, c32 = self.sft_pyramid(base["sketch_hr"], base["f4"], base["f8"])
        struct_tokens = self.token_proj(base["dino_hr_pred"], c8, c32)

        self.struct_ctx["sft"] = sft_dict if use_sft else None
        self.struct_ctx["struct_tokens"] = struct_tokens if use_attn else None
        self.struct_ctx["active_scale"] = active_scale
        self.struct_ctx["gate_sft"] = base["g_lat"] if gate_mode in ("dual", "dual_attn") else None
        self.struct_ctx["gate_attn"] = base["g_lat"] if gate_mode == "dual_attn" else None
        try:
            z_in = base["z"].detach().to(dtype=self.base_dtype)
            if torch.is_grad_enabled():
                z_in = z_in.requires_grad_(True)
            pred_sem = self.unet_full(z_in, t_pisa, encoder_hidden_states=emb).sample
        finally:
            if not torch.is_grad_enabled():
                self.clear_ctx()

        z_sem_struct = base["z"] - pred_sem.float()
        if gate_mode in ("lat", "dual", "dual_attn"):
            z_sem_final = base["z_sem_base"] + base["g_lat"] * (z_sem_struct - base["z_sem_base"])
        else:
            z_sem_final = z_sem_struct
        z_out = base["z_pix"] + gamma_f * (z_sem_final - base["z_pix"])
        x_out = self._decode_grad(z_out, x_up_lanczos, use_ckpt=use_ckpt)
        return {"sr": x_out, "z_out": z_out, "z_pisa": z_pisa}
