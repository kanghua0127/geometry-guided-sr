from dataclasses import dataclass, field
import math
import torch
from torch import nn
from torch.nn import functional as F
from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
from transformers import AutoTokenizer, CLIPTextModel


@dataclass
class GeoCtrlContext:
    stage: int = 2
    gamma_is_zero: bool = False
    use_geo_attn: bool = True
    gamma_beta_vec: torch.Tensor | None = None
    gates_2d: dict[tuple[int, int], torch.Tensor] = field(default_factory=dict)
    gates_1d: dict[int, torch.Tensor] = field(default_factory=dict)
    geom_by_hw: dict[tuple[int, int], torch.Tensor] = field(default_factory=dict)
    geom_by_n: dict[int, tuple[int, int, torch.Tensor]] = field(default_factory=dict)
    base_gate_2d: torch.Tensor | None = None

    def get_gate_1d(self, seq_len: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        g = self.gates_1d.get(seq_len)
        if g is not None:
            return g.to(device=device, dtype=dtype)
        # Fallback if non-standard square shape appears
        s = int(round(math.sqrt(seq_len)))
        g2 = self.get_gate_2d(s, max(1, seq_len // max(s, 1)), device, dtype)
        return g2.flatten(2).transpose(1, 2)

    def get_gate_2d(self, h: int, w: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        g = self.gates_2d.get((h, w))
        if g is not None:
            return g.to(device=device, dtype=dtype)
        assert self.base_gate_2d is not None
        g = F.interpolate(self.base_gate_2d.float(), size=(h, w), mode="bilinear", align_corners=False)
        return g.to(device=device, dtype=dtype)


class SpatialDualLoRALinear(nn.Module):
    """Frozen nn.Linear augmented with Stage-1 pixel LoRA and Stage-2 spatially-gated semantic LoRA."""

    def __init__(self, base: nn.Linear, ctx: GeoCtrlContext, rank: int = 16):
        super().__init__()
        self.base = base
        self.base.requires_grad_(False)
        self.ctx = ctx
        in_f, out_f = base.in_features, base.out_features

        self.pix_A = nn.Linear(in_f, rank, bias=False)
        self.pix_B = nn.Linear(rank, out_f, bias=False)
        nn.init.kaiming_uniform_(self.pix_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.pix_B.weight)

        self.sem_A = nn.Linear(in_f, rank, bias=False)
        self.sem_B = nn.Linear(rank, out_f, bias=False)
        nn.init.kaiming_uniform_(self.sem_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.sem_B.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x) + self.pix_B(self.pix_A(x))
        if self.ctx.stage == 1 or self.ctx.gamma_is_zero:
            return out
        sem = self.sem_B(self.sem_A(x))
        if x.ndim == 3:
            gate = self.ctx.get_gate_1d(x.shape[1], sem.device, sem.dtype)
            return out + gate * sem
        if x.ndim == 4:
            gate = self.ctx.get_gate_2d(x.shape[1], x.shape[2], sem.device, sem.dtype).permute(0, 2, 3, 1)
            return out + gate * sem
        return out


class SpatialDualLoRAConv2d(nn.Module):
    """Frozen nn.Conv2d augmented with Stage-1 pixel LoRA and Stage-2 spatially-gated semantic LoRA."""

    def __init__(self, base: nn.Conv2d, ctx: GeoCtrlContext, rank: int = 16):
        super().__init__()
        self.base = base
        self.base.requires_grad_(False)
        self.ctx = ctx
        in_c, out_c = base.in_channels, base.out_channels
        k, s, p, d, g = base.kernel_size, base.stride, base.padding, base.dilation, base.groups

        self.pix_A = nn.Conv2d(in_c, rank, k, stride=s, padding=p, dilation=d, groups=g, bias=False)
        self.pix_B = nn.Conv2d(rank, out_c, 1, stride=1, padding=0, bias=False)
        nn.init.kaiming_uniform_(self.pix_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.pix_B.weight)

        self.sem_A = nn.Conv2d(in_c, rank, k, stride=s, padding=p, dilation=d, groups=g, bias=False)
        self.sem_B = nn.Conv2d(rank, out_c, 1, stride=1, padding=0, bias=False)
        nn.init.kaiming_uniform_(self.sem_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.sem_B.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x) + self.pix_B(self.pix_A(x))
        if self.ctx.stage == 1 or self.ctx.gamma_is_zero:
            return out
        sem = self.sem_B(self.sem_A(x))
        gate = self.ctx.get_gate_2d(sem.shape[2], sem.shape[3], sem.device, sem.dtype)
        return out + gate * sem


class GeoAttnProcessor(nn.Module):
    """Self-attention processor adding learnable anisotropic structure-alignment bias at coarse/mid scales."""

    def __init__(self, num_heads: int, ctx: GeoCtrlContext):
        super().__init__()
        self.ctx = ctx
        self.head_scale = nn.Parameter(torch.full((1, num_heads, 1, 1), 0.02))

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
            batch_size, channel, height, width = hidden_states.shape
            hidden_states = hidden_states.view(batch_size, channel, height * width).transpose(1, 2)

        batch_size, sequence_length, _ = (
            hidden_states.shape if encoder_hidden_states is None else encoder_hidden_states.shape
        )

        if attention_mask is not None:
            attention_mask = attn.prepare_attention_mask(attention_mask, sequence_length, batch_size)
            attention_mask = attention_mask.view(batch_size, attn.heads, -1, attention_mask.shape[-1])

        if attn.group_norm is not None:
            hidden_states = attn.group_norm(hidden_states.transpose(1, 2)).transpose(1, 2)

        query = attn.to_q(hidden_states)
        is_self = encoder_hidden_states is None
        if encoder_hidden_states is None:
            encoder_hidden_states = hidden_states
        elif attn.norm_cross:
            encoder_hidden_states = attn.norm_encoder_hidden_states(encoder_hidden_states)

        key = attn.to_k(encoder_hidden_states)
        value = attn.to_v(encoder_hidden_states)

        inner_dim = key.shape[-1]
        head_dim = inner_dim // attn.heads
        query = query.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        key = key.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        value = value.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)

        if attn.norm_q is not None:
            query = attn.norm_q(query)
        if attn.norm_k is not None:
            key = attn.norm_k(key)

        attn_bias = attention_mask
        if (
            is_self
            and self.ctx.stage == 2
            and self.ctx.use_geo_attn
            and not self.ctx.gamma_is_zero
            and sequence_length <= 1024
            and sequence_length in self.ctx.geom_by_n
        ):
            _, _, geom_tok = self.ctx.geom_by_n[sequence_length]
            # geom_tok: [B, N, 3] = [m, cos2theta, sin2theta]
            m_tok = geom_tok[..., 0:1].to(dtype=query.dtype, device=query.device)
            ori_tok = (geom_tok[..., 1:3] * m_tok).to(dtype=query.dtype, device=query.device)
            # (m_i * m_j) * cos(2*(theta_i - theta_j)) = (m_i ori_i) . (m_j ori_j)
            a_geo = torch.bmm(ori_tok, ori_tok.transpose(1, 2)).unsqueeze(1)
            gb = self.ctx.gamma_beta_vec.to(dtype=query.dtype, device=query.device)
            geo_bias = self.head_scale.to(dtype=query.dtype, device=query.device) * gb * a_geo
            attn_bias = geo_bias if attn_bias is None else (attn_bias + geo_bias)

        hidden_states = F.scaled_dot_product_attention(
            query, key, value, attn_mask=attn_bias, dropout_p=0.0, is_causal=False
        )
        hidden_states = hidden_states.transpose(1, 2).reshape(batch_size, -1, attn.heads * head_dim)
        hidden_states = hidden_states.to(query.dtype)
        hidden_states = attn.to_out[0](hidden_states)
        hidden_states = attn.to_out[1](hidden_states)

        if input_ndim == 4:
            hidden_states = hidden_states.transpose(-1, -2).reshape(batch_size, channel, height, width)

        if attn.residual_connection:
            hidden_states = hidden_states + residual
        return hidden_states / attn.rescale_output_factor


class SkipVAEWrapper(nn.Module):
    """Frozen SD VAE augmented with zero-init 1x1 multi-scale encoder->decoder skip connections."""

    def __init__(self, vae: AutoencoderKL):
        super().__init__()
        self.vae = vae
        self.vae.requires_grad_(False)
        self.vae.eval()

        # Encoder: conv_in (128, H), down0 (128, H/2), down1 (256, H/4), down2 (512, H/8)
        # Decoder: mid (512, H/8), up0 (512, H/4), up1 (512, H/2), up2 (256, H), up3 (128, H)
        pairs = [(128, 256), (128, 512), (256, 512), (512, 512)]
        self.skip_convs = nn.ModuleList([nn.Conv2d(c_in, c_out, 1) for c_in, c_out in pairs])
        for conv in self.skip_convs:
            nn.init.zeros_(conv.weight)
            nn.init.zeros_(conv.bias)

    def train(self, mode: bool = True):
        super().train(mode)
        self.vae.eval()
        return self

    def encode_with_skips(self, x_m1_1: torch.Tensor):
        enc = self.vae.encoder
        h = enc.conv_in(x_m1_1)
        f0 = h  # (B, 128, H, W)
        h = enc.down_blocks[0](h)
        f1 = h  # (B, 128, H/2, W/2)
        h = enc.down_blocks[1](h)
        f2 = h  # (B, 256, H/4, W/4)
        h = enc.down_blocks[2](h)
        f3 = h  # (B, 512, H/8, W/8)
        h = enc.down_blocks[3](h)
        h = enc.mid_block(h)
        h = enc.conv_act(enc.conv_norm_out(h))
        moments = self.vae.quant_conv(enc.conv_out(h))
        mean, _ = torch.chunk(moments, 2, dim=1)
        z = mean * self.vae.config.scaling_factor
        return z, (f0, f1, f2, f3)

    def decode_with_skips(self, z: torch.Tensor, skips: tuple[torch.Tensor, ...]) -> torch.Tensor:
        dec = self.vae.decoder
        z_in = self.vae.post_quant_conv(z / self.vae.config.scaling_factor)
        d = dec.conv_in(z_in)
        d = dec.mid_block(d) + self.skip_convs[3](skips[3].to(dtype=d.dtype))
        d = dec.up_blocks[0](d) + self.skip_convs[2](skips[2].to(dtype=d.dtype))
        d = dec.up_blocks[1](d) + self.skip_convs[1](skips[1].to(dtype=d.dtype))
        d = dec.up_blocks[2](d) + self.skip_convs[0](skips[0].to(dtype=d.dtype))
        d = dec.up_blocks[3](d)
        d = dec.conv_out(dec.conv_act(dec.conv_norm_out(d)))
        return d


class _GeoResBlock(nn.Module):
    def __init__(self, ch: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(ch, ch, 3, 1, 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(ch, ch, 3, 1, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + 0.2 * self.net(x)


class LatentGeoPredictor(nn.Module):
    """Predicts 3-channel anisotropic geometry [M_geo, cos2theta, sin2theta] in latent & HR spaces from LR only."""

    def __init__(self, in_lat_ch: int = 4, hidden_ch: int = 64):
        super().__init__()
        self.lr_down = nn.Sequential(
            nn.Conv2d(3, 32, 3, 2, 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 32, 3, 2, 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 32, 3, 2, 1),
            nn.SiLU(inplace=True),
        )
        self.trunk = nn.Sequential(
            nn.Conv2d(32 + in_lat_ch, hidden_ch, 3, 1, 1),
            nn.SiLU(inplace=True),
            *[_GeoResBlock(hidden_ch) for _ in range(4)],
        )
        self.lat_head = nn.Conv2d(hidden_ch, 3, 3, 1, 1)

        def _up_stage(cin: int, cout: int):
            return nn.Sequential(
                nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                nn.Conv2d(cin, cout, 3, 1, 1),
                nn.SiLU(inplace=True),
            )

        self.hr_up = nn.Sequential(
            _up_stage(hidden_ch + 3, 48),
            _up_stage(48, 32),
            _up_stage(32, 24),
            nn.Conv2d(24, 3, 3, 1, 1),
        )

    @staticmethod
    def _activate(raw: torch.Tensor) -> torch.Tensor:
        m = torch.sigmoid(raw[:, 0:1])
        ori = torch.tanh(raw[:, 1:3])
        return torch.cat([m, ori], dim=1)

    def forward(self, x_lr_up_m1_1: torch.Tensor, z_lr: torch.Tensor):
        lr_f = self.lr_down(x_lr_up_m1_1)
        feat = self.trunk(torch.cat([lr_f, z_lr], dim=1))
        geo_lat = self._activate(self.lat_head(feat))
        geo_hr = self._activate(self.hr_up(torch.cat([feat, geo_lat], dim=1)))
        return geo_lat, geo_hr


class GeoMLP(nn.Module):
    """Per-scale spatial geometry-conditioned gate module modulating Stage-2 semantic LoRA inside UNet."""

    def __init__(self, hidden: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(4, hidden, 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, 1, 1),
            nn.Sigmoid(),
        )
        nn.init.zeros_(self.net[2].weight)
        nn.init.zeros_(self.net[2].bias)

    def forward(self, geo_s: torch.Tensor, gamma_vec: torch.Tensor, beta_val: float) -> torch.Tensor:
        b, _, h, w = geo_s.shape
        g_in = geo_s.detach()
        m_s = g_in[:, 0:1]
        beta_map = torch.full((b, 1, h, w), float(beta_val), device=geo_s.device, dtype=geo_s.dtype)
        mlp_out = self.net(torch.cat([g_in, beta_map], dim=1))
        return gamma_vec.to(device=geo_s.device, dtype=geo_s.dtype) * (1.0 - float(beta_val) * m_s) * (0.5 + mlp_out)


def _should_wrap_linear(name: str) -> bool:
    if name.startswith("time_embedding") or "time_emb_proj" in name:
        return False
    if "attn2.to_k" in name or "attn2.to_v" in name:
        return False
    return True


def _inject_unet_dual_lora(unet: UNet2DConditionModel, ctx: GeoCtrlContext, rank: int = 16):
    # Wrap Conv2d and eligible Linear layers in-place
    replacements = []
    for name, mod in unet.named_modules():
        if isinstance(mod, nn.Linear) and _should_wrap_linear(name):
            replacements.append((name, SpatialDualLoRALinear(mod, ctx, rank=rank)))
        elif isinstance(mod, nn.Conv2d):
            replacements.append((name, SpatialDualLoRAConv2d(mod, ctx, rank=rank)))

    for full_name, wrapper in replacements:
        parts = full_name.split(".")
        parent = unet
        for p in parts[:-1]:
            parent = getattr(parent, p)
        setattr(parent, parts[-1], wrapper)

    # Install GeoAttnProcessor on self-attention (attn1) only; cross-attention (attn2) keeps standard AttnProcessor
    new_procs = {}
    geo_procs = []
    for pname, proc in unet.attn_processors.items():
        if ".attn1." in pname:
            block_prefix = pname.removesuffix(".processor")
            attn_mod = unet
            for p in block_prefix.split("."):
                attn_mod = getattr(attn_mod, p)
            gp = GeoAttnProcessor(attn_mod.heads, ctx)
            new_procs[pname] = gp
            geo_procs.append(gp)
        else:
            new_procs[pname] = proc
    unet.set_attn_processor(new_procs)
    return nn.ModuleList(geo_procs)


class GeoCtrlDiff(nn.Module):
    """Anisotropic Geometry-Modulated One-Step Diffusion SR with exact Stage-1 fidelity anchor."""

    def __init__(
        self,
        sd_dir: str = "checkpoints/sd-turbo",
        mode: str = "spatial",
        beta: float = 0.75,
        use_geo_attn: bool = True,
        lora_rank: int = 16,
        gradient_checkpointing: bool = True,
    ):
        super().__init__()
        if mode not in ("spatial", "global"):
            raise ValueError(f"Unsupported mode: {mode}")
        self.mode = mode
        self.beta = float(beta)
        self.use_geo_attn = bool(use_geo_attn)

        vae = AutoencoderKL.from_pretrained(sd_dir, subfolder="vae", variant="fp16")
        unet = UNet2DConditionModel.from_pretrained(sd_dir, subfolder="unet", variant="fp16")
        scheduler = DDPMScheduler.from_pretrained(sd_dir, subfolder="scheduler")

        tok = AutoTokenizer.from_pretrained(sd_dir, subfolder="tokenizer")
        txt = CLIPTextModel.from_pretrained(sd_dir, subfolder="text_encoder", variant="fp16")
        tokens = tok([""], max_length=tok.model_max_length, padding="max_length", truncation=True, return_tensors="pt")
        with torch.no_grad():
            empty_emb = txt(tokens.input_ids)[0].detach().clone()
        del tok, txt
        self.register_buffer("empty_prompt_emb", empty_emb)

        unet.requires_grad_(False)
        unet.eval()
        if gradient_checkpointing:
            unet.enable_gradient_checkpointing()

        self.ctx = GeoCtrlContext(stage=2, use_geo_attn=self.use_geo_attn)
        self.unet = unet
        self.geo_attn_procs = _inject_unet_dual_lora(self.unet, self.ctx, rank=lora_rank)
        self.skip_vae = SkipVAEWrapper(vae)
        self.geo_predictor = LatentGeoPredictor(in_lat_ch=4, hidden_ch=64)
        self.geo_mlps = nn.ModuleList([GeoMLP(hidden=32) for _ in range(4)])

        alphas_cumprod = scheduler.alphas_cumprod.clone()
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.t_step = 199
        self.stage = 2
        self.set_training_stage(2)

    def cast_frozen_dtype(self, dtype: torch.dtype = torch.bfloat16):
        """Cast frozen pretrained backbone parameters to bf16/fp16 while keeping trainable weights fp32."""
        self.empty_prompt_emb.data = self.empty_prompt_emb.data.to(dtype=dtype)
        for mod in (self.unet, self.skip_vae.vae):
            for p in mod.parameters():
                if not p.requires_grad:
                    p.data = p.data.to(dtype=dtype)
        return self

    def train(self, mode: bool = True):
        super().train(mode)
        self.unet.eval()
        self.skip_vae.vae.eval()
        return self

    def set_training_stage(self, stage: int):
        if stage not in (1, 2):
            raise ValueError(f"Stage must be 1 or 2, got {stage}")
        self.stage = stage
        self.ctx.stage = stage
        self.requires_grad_(False)

        if stage == 1:
            for mod in self.unet.modules():
                if isinstance(mod, (SpatialDualLoRALinear, SpatialDualLoRAConv2d)):
                    mod.pix_A.requires_grad_(True)
                    mod.pix_B.requires_grad_(True)
            self.skip_vae.skip_convs.requires_grad_(True)
            self.geo_predictor.requires_grad_(True)
        else:
            for mod in (self.unet.modules()):
                if isinstance(mod, (SpatialDualLoRALinear, SpatialDualLoRAConv2d)):
                    mod.sem_A.requires_grad_(True)
                    mod.sem_B.requires_grad_(True)
            # Freeze distilled geo_predictor in Stage 2 so all arms share identical geometry fields
            self.geo_predictor.requires_grad_(False)
            if self.mode == "spatial":
                self.geo_mlps.requires_grad_(True)
                if self.use_geo_attn:
                    self.geo_attn_procs.requires_grad_(True)

    def load_stage1_anchor(self, anchor_ckpt: str | dict):
        obj = torch.load(anchor_ckpt, map_location="cpu", weights_only=False) if isinstance(anchor_ckpt, str) else anchor_ckpt
        sd = obj.get("model", obj)
        missing, unexpected = self.load_state_dict(sd, strict=False)
        return missing, unexpected

    def _populate_ctx(self, geo_lat: torch.Tensor, gamma_t: torch.Tensor, beta_val: float):
        h_lat, w_lat = geo_lat.shape[-2:]
        self.ctx.stage = self.stage
        self.ctx.use_geo_attn = self.use_geo_attn and (self.mode == "spatial")
        self.ctx.gamma_is_zero = bool((gamma_t == 0).all().item())
        self.ctx.gamma_beta_vec = gamma_t.view(-1, 1, 1, 1) * float(beta_val)

        self.ctx.gates_2d.clear()
        self.ctx.gates_1d.clear()
        self.ctx.geom_by_hw.clear()
        self.ctx.geom_by_n.clear()

        if self.stage == 1 or self.ctx.gamma_is_zero:
            z = torch.zeros(geo_lat.shape[0], 1, h_lat, w_lat, device=geo_lat.device, dtype=geo_lat.dtype)
            self.ctx.base_gate_2d = z
            return

        scales = [
            (h_lat, w_lat),
            (max(1, math.ceil(h_lat / 2)), max(1, math.ceil(w_lat / 2))),
            (max(1, math.ceil(h_lat / 4)), max(1, math.ceil(w_lat / 4))),
            (max(1, math.ceil(h_lat / 8)), max(1, math.ceil(w_lat / 8))),
        ]
        geo_det = geo_lat.detach()
        for idx, (hs, ws) in enumerate(scales):
            gs = geo_det if (hs, ws) == (h_lat, w_lat) else F.interpolate(geo_det, size=(hs, ws), mode="bilinear", align_corners=False)
            self.ctx.geom_by_hw[(hs, ws)] = gs
            self.ctx.geom_by_n[hs * ws] = (hs, ws, gs.flatten(2).transpose(1, 2))
            if self.mode == "spatial":
                gate_s = self.geo_mlps[idx](gs, gamma_t, beta_val)
            else:
                gate_s = gamma_t.view(-1, 1, 1, 1).expand(-1, 1, hs, ws).to(device=gs.device, dtype=gs.dtype)
            self.ctx.gates_2d[(hs, ws)] = gate_s
            self.ctx.gates_1d[hs * ws] = gate_s.flatten(2).transpose(1, 2)
            if idx == 0:
                self.ctx.base_gate_2d = gate_s

    def predict_geo_only(self, lr: torch.Tensor):
        """Run frozen VAE encoder + LatentGeoPredictor only (used for fast Stage 1.5 distillation)."""
        _, _, h_lr, w_lr = lr.shape
        x_up = F.interpolate(lr, size=(h_lr * 4, w_lr * 4), mode="bicubic", align_corners=False).clamp(0.0, 1.0)
        x_m1_1 = x_up * 2.0 - 1.0
        pad_h = (64 - (x_m1_1.shape[-2] % 64)) % 64
        pad_w = (64 - (x_m1_1.shape[-1] % 64)) % 64
        x_m1_1_pad = F.pad(x_m1_1, (0, pad_w, 0, pad_h), mode="reflect") if (pad_h or pad_w) else x_m1_1
        with torch.no_grad():
            z_lr, _ = self.skip_vae.encode_with_skips(x_m1_1_pad.to(dtype=next(self.skip_vae.vae.parameters()).dtype))
            z_lr = z_lr.detach()
        gp_dtype = self.geo_predictor.lat_head.weight.dtype
        geo_lat, geo_hr_pad = self.geo_predictor(x_m1_1_pad.to(dtype=gp_dtype), z_lr.to(dtype=gp_dtype))
        return geo_lat, geo_hr_pad[:, :, : h_lr * 4, : w_lr * 4]

    def forward(
        self,
        lr: torch.Tensor,
        gamma: float | torch.Tensor = 1.0,
        beta: float | None = None,
        return_geo: bool = False,
    ):
        b, _, h_lr, w_lr = lr.shape
        x_up = F.interpolate(lr, size=(h_lr * 4, w_lr * 4), mode="bicubic", align_corners=False).clamp(0.0, 1.0)
        x_m1_1 = x_up * 2.0 - 1.0

        # Pad to multiple of 64 in HR space (8 in latent space) if needed
        pad_h = (64 - (x_m1_1.shape[-2] % 64)) % 64
        pad_w = (64 - (x_m1_1.shape[-1] % 64)) % 64
        if pad_h or pad_w:
            x_m1_1_pad = F.pad(x_m1_1, (0, pad_w, 0, pad_h), mode="reflect")
        else:
            x_m1_1_pad = x_m1_1

        if self.stage == 1:
            z_lr, skips = self.skip_vae.encode_with_skips(x_m1_1_pad.to(dtype=next(self.skip_vae.vae.parameters()).dtype))
        else:
            with torch.no_grad():
                z_lr, skips = self.skip_vae.encode_with_skips(x_m1_1_pad.to(dtype=next(self.skip_vae.vae.parameters()).dtype))
                skips = tuple(s.detach() for s in skips)
                z_lr = z_lr.detach()

        gp_dtype = self.geo_predictor.lat_head.weight.dtype
        geo_lat, geo_hr_pad = self.geo_predictor(x_m1_1_pad.to(dtype=gp_dtype), z_lr.to(dtype=gp_dtype))
        self.last_geo_lat = geo_lat
        geo_hr = geo_hr_pad[:, :, : h_lr * 4, : w_lr * 4]

        gamma_t = torch.as_tensor(gamma, device=lr.device, dtype=torch.float32).view(-1, 1, 1, 1)
        if gamma_t.shape[0] == 1 and b > 1:
            gamma_t = gamma_t.expand(b, 1, 1, 1)
        b_val = self.beta if beta is None else float(beta)
        self._populate_ctx(geo_lat, gamma_t, b_val)

        unet_dtype = next(self.unet.parameters()).dtype
        prompt_emb = self.empty_prompt_emb.to(device=lr.device, dtype=unet_dtype).expand(b, -1, -1)
        t_tensor = torch.full((b,), self.t_step, device=lr.device, dtype=torch.long)
        eps_pred = self.unet(z_lr.to(dtype=unet_dtype), t_tensor, encoder_hidden_states=prompt_emb).sample

        a_bar = self.alphas_cumprod[self.t_step].to(device=z_lr.device, dtype=torch.float32)
        pred_z0 = (z_lr.float() - torch.sqrt(1.0 - a_bar) * eps_pred.float()) / torch.sqrt(a_bar)

        rec_m1_1 = self.skip_vae.decode_with_skips(pred_z0.to(dtype=next(self.skip_vae.vae.parameters()).dtype), skips)
        sr = ((rec_m1_1 + 1.0) * 0.5)[:, :, : h_lr * 4, : w_lr * 4]
        if return_geo:
            return sr, geo_hr
        return sr

    @torch.no_grad()
    def infer_tiled(
        self,
        lr: torch.Tensor,
        gamma: float = 1.0,
        beta: float | None = None,
        tile_lr: int = 128,
        overlap_lr: int = 16,
        return_geo: bool = False,
    ):
        _, _, h_lr, w_lr = lr.shape
        if h_lr <= tile_lr and w_lr <= tile_lr:
            return self.forward(lr, gamma=gamma, beta=beta, return_geo=return_geo)

        # Ensure input is at least tile_lr along both dims if one dim is larger
        pad_h = max(0, tile_lr - h_lr)
        pad_w = max(0, tile_lr - w_lr)
        lr_in = F.pad(lr, (0, pad_w, 0, pad_h), mode="reflect") if (pad_h or pad_w) else lr
        _, _, hp_lr, wp_lr = lr_in.shape

        stride = tile_lr - overlap_lr
        ys = list(range(0, max(1, hp_lr - tile_lr), stride)) + [max(0, hp_lr - tile_lr)]
        xs = list(range(0, max(1, wp_lr - tile_lr), stride)) + [max(0, wp_lr - tile_lr)]
        ys = sorted(set(ys))
        xs = sorted(set(xs))

        tile_hr = tile_lr * 4
        h_hr, w_hr = hp_lr * 4, wp_lr * 4
        acc_sr = torch.zeros(lr.shape[0], 3, h_hr, w_hr, device=lr.device, dtype=torch.float32)
        acc_w = torch.zeros(lr.shape[0], 1, h_hr, w_hr, device=lr.device, dtype=torch.float32)
        acc_geo = torch.zeros(lr.shape[0], 3, h_hr, w_hr, device=lr.device, dtype=torch.float32) if return_geo else None

        # Raised cosine blending window
        wy = torch.hann_window(tile_hr + 2, device=lr.device, dtype=torch.float32)[1:-1].clamp_min(0.05)
        wx = torch.hann_window(tile_hr + 2, device=lr.device, dtype=torch.float32)[1:-1].clamp_min(0.05)
        win = (wy[:, None] * wx[None, :]).view(1, 1, tile_hr, tile_hr)

        for y in ys:
            for x in xs:
                patch = lr_in[:, :, y : y + tile_lr, x : x + tile_lr]
                res = self.forward(patch, gamma=gamma, beta=beta, return_geo=return_geo)
                if return_geo:
                    sr_p, geo_p = res
                    acc_geo[:, :, y * 4 : (y + tile_lr) * 4, x * 4 : (x + tile_lr) * 4] += geo_p.float() * win
                else:
                    sr_p = res
                acc_sr[:, :, y * 4 : (y + tile_lr) * 4, x * 4 : (x + tile_lr) * 4] += sr_p.float() * win
                acc_w[:, :, y * 4 : (y + tile_lr) * 4, x * 4 : (x + tile_lr) * 4] += win

        sr_full = (acc_sr / acc_w.clamp_min(1e-6))[:, :, : h_lr * 4, : w_lr * 4]
        if return_geo:
            geo_full = (acc_geo / acc_w.clamp_min(1e-6))[:, :, : h_lr * 4, : w_lr * 4]
            return sr_full, geo_full
        return sr_full
