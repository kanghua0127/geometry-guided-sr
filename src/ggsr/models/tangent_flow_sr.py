import math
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
    extract_hr_struct_targets,
)


def _pixel_base_grid(h: int, w: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    ys = (2.0 * torch.arange(h, device=device, dtype=dtype) + 1.0) / float(h) - 1.0
    xs = (2.0 * torch.arange(w, device=device, dtype=dtype) + 1.0) / float(w) - 1.0
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([gx, gy], dim=-1)[None]  # [1, H, W, 2]


def _tangent_from_double_angle(c2: torch.Tensor, s2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    theta = 0.5 * torch.atan2(s2.float(), c2.float())
    tx = torch.cos(theta)
    ty = torch.sin(theta)
    norm = torch.sqrt(tx * tx + ty * ty + 1e-8)
    return tx / norm, ty / norm


def propagate_coherent_tensor(
    m: torch.Tensor,
    c2: torch.Tensor,
    s2: torch.Tensor,
    iters: int = 3,
    offsets: tuple[float, ...] = (2.0, 4.0),
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Iteratively bridge gaps strictly along the local edge tangent vector.

    Samples symmetric pairs (+d*t, -d*t) so corners / perpendicular intersections
    are gated by ReLU(cos 2dtheta) and never smeared across orthogonal edges.
    Returns (m_coh, c2_coh, s2_coh, tangent_xy [B,2,H,W]).
    """
    b, _, h, w = m.shape
    device = m.device
    base_g = _pixel_base_grid(h, w, device, torch.float32).expand(b, -1, -1, -1)
    sx = 2.0 / float(w)
    sy = 2.0 / float(h)

    m_cur = m.float()
    c2_cur = c2.float()
    s2_cur = s2.float()

    for _ in range(iters):
        tx, ty = _tangent_from_double_angle(c2_cur, s2_cur)  # [B, 1, H, W]
        mc2 = m_cur * c2_cur
        ms2 = m_cur * s2_cur

        acc_mc2 = torch.zeros_like(mc2)
        acc_ms2 = torch.zeros_like(ms2)
        acc_m = torch.zeros_like(m_cur)
        acc_w = torch.full_like(m_cur, 1e-6)

        for d in offsets:
            for sgn in (-1.0, 1.0):
                dx = (sgn * float(d) * tx[:, 0]) * sx
                dy = (sgn * float(d) * ty[:, 0]) * sy
                grid = torch.stack([base_g[..., 0] + dx, base_g[..., 1] + dy], dim=-1)
                c2_d = F.grid_sample(c2_cur, grid, mode="bilinear", padding_mode="border", align_corners=False)
                s2_d = F.grid_sample(s2_cur, grid, mode="bilinear", padding_mode="border", align_corners=False)
                m_d = F.grid_sample(m_cur, grid, mode="bilinear", padding_mode="border", align_corners=False)
                # Collinear gate: 1 when same angle, 0 when >= 45 deg off
                align = (c2_cur * c2_d + s2_cur * s2_d).clamp(min=0.0)
                w_tap = align * m_d
                acc_mc2 = acc_mc2 + w_tap * (m_d * c2_d)
                acc_ms2 = acc_ms2 + w_tap * (m_d * s2_d)
                acc_m = acc_m + w_tap * m_d
                acc_w = acc_w + w_tap

        mc2_nbr = acc_mc2 / acc_w
        ms2_nbr = acc_ms2 / acc_w
        m_nbr = acc_m / acc_w

        # Bridge gaps: keep high-conf centers steady while pulling low-conf gap pixels along tangent
        blend_w = 0.45 * (1.0 - 0.55 * m_cur).clamp(0.15, 0.45)
        new_mc2 = (1.0 - blend_w) * mc2 + blend_w * mc2_nbr
        new_ms2 = (1.0 - blend_w) * ms2 + blend_w * ms2_nbr
        norm_t = torch.sqrt(new_mc2 * new_mc2 + new_ms2 * new_ms2 + 1e-8)
        c2_cur = new_mc2 / norm_t
        s2_cur = new_ms2 / norm_t
        m_cur = torch.maximum(m_cur, (1.0 - 0.5) * m_cur + 0.5 * m_nbr).clamp(0.0, 1.0)

    tx, ty = _tangent_from_double_angle(c2_cur, s2_cur)
    tangent = torch.cat([tx, ty], dim=1)
    return m_cur, c2_cur, s2_cur, tangent


class TangentContinuationBlock(nn.Module):
    """Symmetric bi-directional attention strictly along the coherent tangent field."""

    def __init__(
        self,
        channels: int,
        ctx_ref: dict,
        d_c: int = 64,
        offsets: tuple[float, ...] = (1.0, 2.0, 4.0),
    ):
        super().__init__()
        self.channels = channels
        self.ctx_ref = ctx_ref
        self.d_c = d_c
        self.offsets = offsets

        self.norm = nn.GroupNorm(min(32, channels), channels)
        self.to_q = nn.Conv2d(channels, d_c, 1, bias=False)
        self.to_k = nn.Conv2d(channels, d_c, 1, bias=False)
        self.to_v = nn.Conv2d(channels, d_c, 1, bias=False)
        self.out_proj = nn.Conv2d(d_c, channels, 1)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        scale = float(self.ctx_ref.get("scale", 0.0))
        tan_src = self.ctx_ref.get("tangent")
        if scale == 0.0 or tan_src is None:
            return h

        b, _, hh, ww = h.shape
        device = h.device
        h_f = self.norm(h.float())
        q = self.to_q(h_f)
        k = self.to_k(h_f)
        v = self.to_v(h_f)

        c2s2_src = self.ctx_ref["c2s2"].float()
        m_src = self.ctx_ref["m_coh"].float()
        r_src = self.ctx_ref["r_mask"].float()

        if tan_src.shape[-2:] != (hh, ww):
            tan = F.interpolate(tan_src.float(), size=(hh, ww), mode="bilinear", align_corners=False)
            tan = tan / torch.sqrt((tan * tan).sum(dim=1, keepdim=True) + 1e-8)
            c2s2 = F.interpolate(c2s2_src, size=(hh, ww), mode="bilinear", align_corners=False)
            c2s2 = c2s2 / torch.sqrt((c2s2 * c2s2).sum(dim=1, keepdim=True) + 1e-8)
            m_coh = F.interpolate(m_src, size=(hh, ww), mode="bilinear", align_corners=False)
            r_mask = F.interpolate(r_src, size=(hh, ww), mode="bilinear", align_corners=False)
        else:
            tan = tan_src.float()
            c2s2 = c2s2_src
            m_coh = m_src
            r_mask = r_src

        base_g = _pixel_base_grid(hh, ww, device, torch.float32).expand(b, -1, -1, -1)
        sx = 2.0 / float(ww)
        sy = 2.0 / float(hh)
        inv_sqrt = 1.0 / math.sqrt(float(self.d_c))

        tx, ty = tan[:, 0], tan[:, 1]
        c2, s2 = c2s2[:, 0:1], c2s2[:, 1:2]

        logits = [(q * k).sum(dim=1, keepdim=True) * inv_sqrt]
        vals = [v]

        kv_pack = torch.cat([k, v, c2s2, m_coh], dim=1)  # [B, 2*d_c + 3, hh, ww]
        for d in self.offsets:
            for sgn in (-1.0, 1.0):
                dx = (sgn * float(d) * tx) * sx
                dy = (sgn * float(d) * ty) * sy
                grid = torch.stack([base_g[..., 0] + dx, base_g[..., 1] + dy], dim=-1)
                samp = F.grid_sample(kv_pack, grid, mode="bilinear", padding_mode="border", align_corners=False)
                k_d = samp[:, : self.d_c]
                v_d = samp[:, self.d_c : 2 * self.d_c]
                c2_d = samp[:, 2 * self.d_c : 2 * self.d_c + 1]
                s2_d = samp[:, 2 * self.d_c + 1 : 2 * self.d_c + 2]
                m_d = samp[:, 2 * self.d_c + 2 : 2 * self.d_c + 3]

                align_d = (c2 * c2_d + s2 * s2_d).clamp(0.0, 1.0)
                logit_d = (q * k_d).sum(dim=1, keepdim=True) * inv_sqrt + 2.0 * (align_d * m_d - 0.5)
                logits.append(logit_d)
                vals.append(v_d)

        attn_w = torch.softmax(torch.cat(logits, dim=1), dim=1)  # [B, 1+2K, hh, ww]
        v_stack = torch.stack(vals, dim=1)  # [B, 1+2K, d_c, hh, ww]
        v_agg = (attn_w.unsqueeze(2) * v_stack).sum(dim=1) - v
        delta = self.out_proj(v_agg)
        return h + (scale * r_mask * delta).to(dtype=h.dtype)


class DirectionalNonLocalBlock(nn.Module):
    """Global orientation-indexed non-local structural retrieval weighted by reliability."""

    def __init__(self, channels: int, ctx_ref: dict, d_c: int = 128, num_heads: int = 4):
        super().__init__()
        self.channels = channels
        self.ctx_ref = ctx_ref
        self.d_c = d_c
        self.num_heads = num_heads

        self.norm = nn.GroupNorm(min(32, channels), channels)
        self.to_q = nn.Conv2d(channels + 4, d_c, 1, bias=False)
        self.to_k = nn.Conv2d(channels + 4, d_c, 1, bias=False)
        self.to_v = nn.Conv2d(channels, d_c, 1, bias=False)
        self.out_proj = nn.Conv2d(d_c, channels, 1)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        scale = float(self.ctx_ref.get("scale", 0.0))
        if scale == 0.0 or self.ctx_ref.get("c2s2") is None:
            return h

        b, _, hh, ww = h.shape
        c2s2 = F.interpolate(self.ctx_ref["c2s2"].float(), size=(hh, ww), mode="bilinear", align_corners=False)
        c2s2 = c2s2 / torch.sqrt((c2s2 * c2s2).sum(dim=1, keepdim=True) + 1e-8)
        m_coh = F.interpolate(self.ctx_ref["m_coh"].float(), size=(hh, ww), mode="bilinear", align_corners=False)
        rel = F.interpolate(self.ctx_ref["rel"].float(), size=(hh, ww), mode="bilinear", align_corners=False)
        r_mask = F.interpolate(self.ctx_ref["r_mask"].float(), size=(hh, ww), mode="bilinear", align_corners=False)

        h_f = self.norm(h.float())
        qk_in = torch.cat([h_f, c2s2, m_coh, rel], dim=1)
        q = self.to_q(qk_in)
        k = self.to_k(qk_in)
        v = self.to_v(h_f)

        hd = self.d_c // self.num_heads
        n_tok = hh * ww
        q_t = q.view(b, self.num_heads, hd, n_tok).transpose(-1, -2)  # [B, H, N, hd]
        k_t = k.view(b, self.num_heads, hd, n_tok).transpose(-1, -2)
        v_t = v.view(b, self.num_heads, hd, n_tok).transpose(-1, -2)

        rel_bias = (2.0 * (rel.view(b, 1, 1, n_tok) - 0.5)).expand(-1, self.num_heads, n_tok, -1)
        out_t = F.scaled_dot_product_attention(q_t, k_t, v_t, attn_mask=rel_bias, dropout_p=0.0, is_causal=False)
        out_f = out_t.transpose(-1, -2).reshape(b, self.d_c, hh, ww)
        delta = self.out_proj(out_f)
        return h + (scale * r_mask * delta).to(dtype=h.dtype)


class _WrappedResnetGeo(nn.Module):
    def __init__(self, resnet: nn.Module, op: nn.Module):
        super().__init__()
        self.resnet = resnet
        self.op = op
        self.in_channels = getattr(resnet, "in_channels", None)
        self.out_channels = getattr(resnet, "out_channels", None)

    def forward(self, input_tensor: torch.Tensor, temb: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        h = self.resnet(input_tensor, temb, *args, **kwargs)
        return self.op(h)


class _WrappedVAEUpGeo(nn.Module):
    def __init__(self, block: nn.Module, op: nn.Module):
        super().__init__()
        self.block = block
        self.op = op

    def forward(self, hidden_states: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        h = self.block(hidden_states, *args, **kwargs)
        return self.op(h)


class TangentFlowSR(nn.Module):
    """Tangent Continuation + Directional Non-Local Routing in unet_full and VAE Decoder."""

    def __init__(
        self,
        sd21_dir: str = "checkpoints/sd21-base",
        pisa_dir: str = "checkpoints/pisa-sr",
        dino_dir: str = "checkpoints/dinov2-small",
        prior_ckpt: str = "runs/phase_f_stage1/struct_prior_v2/last.pth",
        base_dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__()
        self.base_dtype = base_dtype

        tok = AutoTokenizer.from_pretrained(sd21_dir, subfolder="tokenizer")
        te = CLIPTextModel.from_pretrained(sd21_dir, subfolder="text_encoder", variant="fp16")
        ids = tok(
            "",
            max_length=tok.model_max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        ).input_ids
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

        self.unet_ctx = {"tangent": None, "c2s2": None, "m_coh": None, "rel": None, "r_mask": None, "scale": 0.0}
        self.vae_ctx = {"tangent": None, "c2s2": None, "m_coh": None, "rel": None, "r_mask": None, "scale": 0.0}

        # Lightweight trainable geometric routing operators (~1.9M params total)
        op_u_d0 = TangentContinuationBlock(320, self.unet_ctx, d_c=64, offsets=(1.0, 2.0, 4.0))
        op_u_d1 = DirectionalNonLocalBlock(640, self.unet_ctx, d_c=128, num_heads=4)
        op_u_u2 = DirectionalNonLocalBlock(640, self.unet_ctx, d_c=128, num_heads=4)
        op_u_u3 = TangentContinuationBlock(320, self.unet_ctx, d_c=64, offsets=(1.0, 2.0, 4.0))
        op_v_u0 = TangentContinuationBlock(512, self.vae_ctx, d_c=64, offsets=(1.0, 2.0, 4.0))
        op_v_u1 = TangentContinuationBlock(512, self.vae_ctx, d_c=64, offsets=(1.0, 2.0, 4.0))

        self.unet_ops = nn.ModuleList([op_u_d0, op_u_d1, op_u_u2, op_u_u3])
        self.vae_ops = nn.ModuleList([op_v_u0, op_v_u1])

        self.unet_full.down_blocks[0].resnets[-1] = _WrappedResnetGeo(self.unet_full.down_blocks[0].resnets[-1], op_u_d0)
        self.unet_full.down_blocks[1].resnets[-1] = _WrappedResnetGeo(self.unet_full.down_blocks[1].resnets[-1], op_u_d1)
        self.unet_full.up_blocks[2].resnets[-1] = _WrappedResnetGeo(self.unet_full.up_blocks[2].resnets[-1], op_u_u2)
        self.unet_full.up_blocks[3].resnets[-1] = _WrappedResnetGeo(self.unet_full.up_blocks[3].resnets[-1], op_u_u3)
        self.vae.decoder.up_blocks[0] = _WrappedVAEUpGeo(self.vae.decoder.up_blocks[0], op_v_u0)
        self.vae.decoder.up_blocks[1] = _WrappedVAEUpGeo(self.vae.decoder.up_blocks[1], op_v_u1)

    def trainable_named_parameters(self):
        for prefix, mod in (("unet_ops", self.unet_ops), ("vae_ops", self.vae_ops)):
            for name, p in mod.named_parameters():
                if p.requires_grad:
                    yield f"{prefix}.{name}", p

    def trainable_parameters(self):
        for _, p in self.trainable_named_parameters():
            yield p

    def trainable_state_dict(self) -> dict[str, dict[str, torch.Tensor]]:
        return {
            "unet_ops": {k: v.detach().cpu() for k, v in self.unet_ops.state_dict().items()},
            "vae_ops": {k: v.detach().cpu() for k, v in self.vae_ops.state_dict().items()},
        }

    def load_trainable_state_dict(self, sd: dict):
        self.unet_ops.load_state_dict(sd["unet_ops"], strict=True)
        self.vae_ops.load_state_dict(sd["vae_ops"], strict=True)

    def clear_ctx(self):
        for ctx in (self.unet_ctx, self.vae_ctx):
            ctx["tangent"] = None
            ctx["c2s2"] = None
            ctx["m_coh"] = None
            ctx["rel"] = None
            ctx["r_mask"] = None
            ctx["scale"] = 0.0

    def _decode_no_grad(self, z_lat: torch.Tensor, x_up_lanczos: torch.Tensor) -> torch.Tensor:
        out_m1_1 = self.vae.decode((z_lat / self.scale_f).to(self.base_dtype)).sample
        return adain_match((out_m1_1.float() * 0.5 + 0.5).clamp(0.0, 1.0), x_up_lanczos)

    def _decode_grad(self, z_lat: torch.Tensor, x_up_lanczos: torch.Tensor, use_ckpt: bool = True) -> torch.Tensor:
        z_scaled = (z_lat / self.scale_f).to(self.base_dtype)
        if use_ckpt and torch.is_grad_enabled():
            if not z_scaled.requires_grad:
                z_scaled = z_scaled.detach().requires_grad_(True)
            out_m1_1 = checkpoint(lambda z_in: self.vae.decode(z_in).sample, z_scaled, use_reentrant=False)
        else:
            out_m1_1 = self.vae.decode(z_scaled).sample
        return adain_match((out_m1_1.float() * 0.5 + 0.5).clamp(0.0, 1.0), x_up_lanczos)

    @torch.no_grad()
    def compute_gate(self, base: dict, cfg: dict):
        kind = cfg.get("kind", "me")
        thr = float(cfg.get("thr", 0.25))
        width = float(cfg.get("width", 0.30))
        dil = int(cfg.get("dil", 3))
        m_hat = base["m_coh"].float()
        d_ori = base["d_ori_joint"].float()
        src = m_hat if kind == "m" else m_hat * base["edge_hat"].float()
        if dil > 0:
            src = F.max_pool2d(src, kernel_size=2 * dil + 1, stride=1, padding=dil)
        raw = torch.maximum(src, 0.85 * d_ori)
        g_pix = ((raw - thr) / width).clamp(0.0, 1.0)
        for _ in range(2):
            g_pix = F.conv2d(F.pad(g_pix, (2, 2, 2, 2), mode="replicate"), self.ms_geo.smooth1).clamp(0.0, 1.0)
        g_lat = F.avg_pool2d(g_pix, kernel_size=8, stride=8)
        return g_pix, g_lat

    @torch.no_grad()
    def extract_base(self, x_up_lanczos: torch.Tensor, gate_cfg: dict | None = None) -> dict:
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
        st_pix = extract_hr_struct_targets(self.ms_geo, img_pix)
        st_sem = extract_hr_struct_targets(self.ms_geo, img_sem_base)
        dis_ps = (0.5 * (1.0 - (st_pix["c2"] * st_sem["c2"] + st_pix["s2"] * st_sem["s2"]))).clamp(0.0, 1.0)
        conf_joint = torch.sqrt((st_pix["m"] * st_sem["m"]).clamp_min(0.0))
        d_ori_joint = ((conf_joint * dis_ps) / 0.18).clamp(0.0, 1.0)

        m_coh, c2_coh, s2_coh, tangent = propagate_coherent_tensor(
            prior_out["m"], prior_out["c2"], prior_out["s2"], iters=3, offsets=(2.0, 4.0)
        )
        c2s2 = torch.cat([c2_coh, s2_coh], dim=1)
        rel = (m_coh * (1.0 - d_ori_joint)).clamp(0.0, 1.0)

        base = {
            "z": z_f,
            "z_pix": z_pix,
            "z_sem_base": z_sem_base,
            "img_pix": img_pix,
            "img_sem_base": img_sem_base,
            "m_hat": prior_out["m"],
            "edge_hat": prior_out["edge"],
            "m_coh": m_coh,
            "c2s2": c2s2,
            "tangent": tangent,
            "rel": rel,
            "d_ori_joint": d_ori_joint,
        }
        cfg = gate_cfg if gate_cfg is not None else {"kind": "me", "thr": 0.25, "width": 0.30, "dil": 3}
        base["g_pix"], base["g_lat"] = self.compute_gate(base, cfg)
        return base

    def forward_from_base(
        self,
        base: dict,
        x_up_lanczos: torch.Tensor,
        gamma: float = 1.0,
        beta: float | None = 1.0,
        beta_unet: float | None = None,
        beta_vae: float | None = None,
        use_ckpt: bool = True,
    ) -> dict:
        gamma_f = float(gamma)
        bu = float(beta if beta_unet is None else beta_unet)
        bv = float(beta if beta_vae is None else beta_vae)
        z_pisa = base["z_pix"] + gamma_f * (base["z_sem_base"] - base["z_pix"])

        if gamma_f == 0.0:
            self.clear_ctx()
            return {"sr": base["img_pix"], "z_out": base["z_pix"], "z_pisa": base["z_pix"]}

        scale_u = gamma_f * bu
        scale_v = gamma_f * bv
        if scale_u == 0.0 and scale_v == 0.0:
            self.clear_ctx()
            sr_0 = base["img_sem_base"] if gamma_f == 1.0 else self._decode_no_grad(z_pisa, x_up_lanczos)
            return {"sr": sr_0, "z_out": z_pisa, "z_pisa": z_pisa}

        device = x_up_lanczos.device
        b = x_up_lanczos.shape[0]
        t_pisa = torch.ones((b,), device=device, dtype=torch.long)
        emb = self.empty_prompt_emb.to(device=device, dtype=self.base_dtype).expand(b, -1, -1)

        try:
            if scale_u != 0.0:
                self.unet_ctx["tangent"] = base["tangent"]
                self.unet_ctx["c2s2"] = base["c2s2"]
                self.unet_ctx["m_coh"] = base["m_coh"]
                self.unet_ctx["rel"] = base["rel"]
                self.unet_ctx["r_mask"] = base["g_pix"]
                self.unet_ctx["scale"] = scale_u

                z_in = base["z"].detach().to(dtype=self.base_dtype)
                if torch.is_grad_enabled():
                    z_in = z_in.requires_grad_(True)
                pred_sem = self.unet_full(z_in, t_pisa, encoder_hidden_states=emb).sample
                z_sem_struct = base["z"] - pred_sem.float()
                z_sem_final = base["z_sem_base"] + base["g_lat"] * (z_sem_struct - base["z_sem_base"])
                z_out = base["z_pix"] + gamma_f * (z_sem_final - base["z_pix"])
            else:
                self.unet_ctx["scale"] = 0.0
                z_out = z_pisa

            if scale_v != 0.0:
                self.vae_ctx["tangent"] = base["tangent"]
                self.vae_ctx["c2s2"] = base["c2s2"]
                self.vae_ctx["m_coh"] = base["m_coh"]
                self.vae_ctx["rel"] = base["rel"]
                self.vae_ctx["r_mask"] = base["g_pix"]
                self.vae_ctx["scale"] = scale_v
            else:
                self.vae_ctx["scale"] = 0.0

            x_out = self._decode_grad(z_out, x_up_lanczos, use_ckpt=use_ckpt)
        finally:
            if not torch.is_grad_enabled():
                self.clear_ctx()

        return {"sr": x_out, "z_out": z_out, "z_pisa": z_pisa}
