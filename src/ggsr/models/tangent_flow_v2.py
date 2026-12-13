import math
import torch
from diffusers import AutoencoderKL, UNet2DConditionModel
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from transformers import AutoTokenizer, CLIPTextModel

from ggsr.losses.decoupled_gan_loss import MultiScaleGeoLoss
from ggsr.models.struct_diff_sr import adain_match
from ggsr.models.struct_diff_v3 import DecoupledStructAttnV3
from ggsr.models.struct_prior_net import StructPriorPredictorV2, extract_hr_struct_targets
from ggsr.models.tangent_flow_sr import (
    DirectionalNonLocalBlock,
    _WrappedResnetGeo,
    _WrappedVAEUpGeo,
    _pixel_base_grid,
    propagate_coherent_tensor,
)


class FreqSplitTangentContinuationBlock(nn.Module):
    """Frequency-split tangent continuation: propagates low-freq structure along t while keeping high-pass crisp."""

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
        self.hp_scale = nn.Parameter(torch.zeros(1, d_c, 1, 1))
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

        v_low = F.avg_pool2d(F.pad(v, (1, 1, 1, 1), mode="replicate"), 3, stride=1)
        v_high = v - v_low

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
        v_low_taps = [v_low]

        kv_pack = torch.cat([k, v_low, c2s2, m_coh], dim=1)
        for d in self.offsets:
            for sgn in (-1.0, 1.0):
                dx = (sgn * float(d) * tx) * sx
                dy = (sgn * float(d) * ty) * sy
                grid = torch.stack([base_g[..., 0] + dx, base_g[..., 1] + dy], dim=-1)
                samp = F.grid_sample(kv_pack, grid, mode="bilinear", padding_mode="border", align_corners=False)
                k_d = samp[:, : self.d_c]
                vl_d = samp[:, self.d_c : 2 * self.d_c]
                c2_d = samp[:, 2 * self.d_c : 2 * self.d_c + 1]
                s2_d = samp[:, 2 * self.d_c + 1 : 2 * self.d_c + 2]
                m_d = samp[:, 2 * self.d_c + 2 : 2 * self.d_c + 3]

                align_d = (c2 * c2_d + s2 * s2_d).clamp(0.0, 1.0)
                logit_d = (q * k_d).sum(dim=1, keepdim=True) * inv_sqrt + 2.0 * (align_d * m_d - 0.5)
                logits.append(logit_d)
                v_low_taps.append(vl_d)

        attn_w = torch.softmax(torch.cat(logits, dim=1), dim=1)
        vl_stack = torch.stack(v_low_taps, dim=1)
        v_low_agg = (attn_w.unsqueeze(2) * vl_stack).sum(dim=1) - v_low
        v_out = v_low_agg + self.hp_scale * v_high
        delta = self.out_proj(v_out)
        return h + (scale * r_mask * delta).to(dtype=h.dtype)


class LightweightHRDinoProjector(nn.Module):
    """Projects Stage-1 HR-distilled DINOv2 + f8 structure features into 80 unified 384-d tokens."""

    def __init__(self, struct_dim: int = 384):
        super().__init__()
        self.fine_proj = nn.Linear(384 + 192, struct_dim)
        self.coarse_proj = nn.Linear(192, struct_dim)
        self.pos_64 = nn.Parameter(torch.randn(1, 64, struct_dim) * 0.02)
        self.pos_16 = nn.Parameter(torch.randn(1, 16, struct_dim) * 0.02)
        self.norm_in = nn.LayerNorm(struct_dim)
        self.enc = nn.TransformerEncoderLayer(
            d_model=struct_dim,
            nhead=6,
            dim_feedforward=struct_dim * 2,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.norm_out = nn.LayerNorm(struct_dim)

    def forward(self, dino_hr_pred: torch.Tensor, f8: torch.Tensor) -> torch.Tensor:
        fine = torch.cat([dino_hr_pred.float(), f8.float()], dim=1)
        fine = F.adaptive_avg_pool2d(fine, (8, 8)).flatten(2).transpose(1, 2)
        t_fine = self.fine_proj(fine) + self.pos_64

        coarse = F.adaptive_avg_pool2d(f8.float(), (4, 4)).flatten(2).transpose(1, 2)
        t_coarse = self.coarse_proj(coarse) + self.pos_16

        toks = self.norm_in(torch.cat([t_fine, t_coarse], dim=1))
        return self.norm_out(self.enc(toks))


class TangentFlowV2(nn.Module):
    """Frequency-Split TangentFlow + Lightweight HR-DINOv2 Semantic Attn2."""

    def __init__(
        self,
        sd21_dir: str = "checkpoints/sd21-base",
        pisa_dir: str = "checkpoints/pisa-sr",
        dino_dir: str = "checkpoints/dinov2-small",
        prior_ckpt: str = "runs/phase_f_stage1/struct_prior_v2/last.pth",
        base_dtype: torch.dtype = torch.bfloat16,
        attn_rank: int = 32,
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

        self.unet_geo_ctx = {"tangent": None, "c2s2": None, "m_coh": None, "rel": None, "r_mask": None, "scale": 0.0}
        self.vae_ctx = {"tangent": None, "c2s2": None, "m_coh": None, "rel": None, "r_mask": None, "scale": 0.0}
        self.sem_ctx = {"struct_tokens": None, "active_scale": 0.0, "gate_attn": None}

        op_u_d0 = FreqSplitTangentContinuationBlock(320, self.unet_geo_ctx, d_c=64, offsets=(1.0, 2.0, 4.0))
        op_u_d1 = DirectionalNonLocalBlock(640, self.unet_geo_ctx, d_c=128, num_heads=4)
        op_u_u2 = DirectionalNonLocalBlock(640, self.unet_geo_ctx, d_c=128, num_heads=4)
        op_u_u3 = FreqSplitTangentContinuationBlock(320, self.unet_geo_ctx, d_c=64, offsets=(1.0, 2.0, 4.0))
        op_v_u0 = FreqSplitTangentContinuationBlock(512, self.vae_ctx, d_c=64, offsets=(1.0, 2.0, 4.0))
        op_v_u1 = FreqSplitTangentContinuationBlock(512, self.vae_ctx, d_c=64, offsets=(1.0, 2.0, 4.0))

        self.unet_ops = nn.ModuleList([op_u_d0, op_u_d1, op_u_u2, op_u_u3])
        self.vae_ops = nn.ModuleList([op_v_u0, op_v_u1])

        self.unet_full.down_blocks[0].resnets[-1] = _WrappedResnetGeo(self.unet_full.down_blocks[0].resnets[-1], op_u_d0)
        self.unet_full.down_blocks[1].resnets[-1] = _WrappedResnetGeo(self.unet_full.down_blocks[1].resnets[-1], op_u_d1)
        self.unet_full.up_blocks[2].resnets[-1] = _WrappedResnetGeo(self.unet_full.up_blocks[2].resnets[-1], op_u_u2)
        self.unet_full.up_blocks[3].resnets[-1] = _WrappedResnetGeo(self.unet_full.up_blocks[3].resnets[-1], op_u_u3)
        self.vae.decoder.up_blocks[0] = _WrappedVAEUpGeo(self.vae.decoder.up_blocks[0], op_v_u0)
        self.vae.decoder.up_blocks[1] = _WrappedVAEUpGeo(self.vae.decoder.up_blocks[1], op_v_u1)

        # Lightweight HR-DINOv2 semantic cross-attention replacing idle empty-prompt attn2
        self.dino_token_proj = LightweightHRDinoProjector(struct_dim=384)
        self.struct_attn_modules = nn.ModuleList()
        new_procs = {}
        named_mods = dict(self.unet_full.named_modules())
        for proc_key, old_proc in self.unet_full.attn_processors.items():
            if ".attn2." in proc_key:
                attn_name = proc_key.removesuffix(".processor")
                attn_mod = named_mods[attn_name]
                sp = DecoupledStructAttnV3(
                    query_dim=attn_mod.to_q.in_features,
                    struct_dim=384,
                    rank=attn_rank,
                    ctx_ref=self.sem_ctx,
                )
                self.struct_attn_modules.append(sp)
                new_procs[proc_key] = sp
            else:
                new_procs[proc_key] = old_proc
        self.unet_full.set_attn_processor(new_procs)

    def trainable_named_parameters(self):
        for prefix, mod in (
            ("unet_ops", self.unet_ops),
            ("vae_ops", self.vae_ops),
            ("dino_token_proj", self.dino_token_proj),
            ("struct_attn_modules", self.struct_attn_modules),
        ):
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
            "dino_token_proj": {k: v.detach().cpu() for k, v in self.dino_token_proj.state_dict().items()},
            "struct_attn_modules": {k: v.detach().cpu() for k, v in self.struct_attn_modules.state_dict().items()},
        }

    def load_trainable_state_dict(self, sd: dict):
        self.unet_ops.load_state_dict(sd["unet_ops"], strict=True)
        self.vae_ops.load_state_dict(sd["vae_ops"], strict=True)
        self.dino_token_proj.load_state_dict(sd["dino_token_proj"], strict=True)
        self.struct_attn_modules.load_state_dict(sd["struct_attn_modules"], strict=True)

    def clear_ctx(self):
        for ctx in (self.unet_geo_ctx, self.vae_ctx):
            ctx["tangent"] = None
            ctx["c2s2"] = None
            ctx["m_coh"] = None
            ctx["rel"] = None
            ctx["r_mask"] = None
            ctx["scale"] = 0.0
        self.sem_ctx["struct_tokens"] = None
        self.sem_ctx["active_scale"] = 0.0
        self.sem_ctx["gate_attn"] = None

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
            "f8": prior_out["feats"]["f8"],
            "dino_hr_pred": prior_out["dino_hr_pred"],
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
        beta_geo: float | None = None,
        beta_vae: float | None = None,
        beta_sem: float | None = None,
        use_ckpt: bool = True,
    ) -> dict:
        gamma_f = float(gamma)
        bg = float(beta if beta_geo is None else beta_geo)
        bv = float(beta if beta_vae is None else beta_vae)
        bs = float(beta if beta_sem is None else beta_sem)
        z_pisa = base["z_pix"] + gamma_f * (base["z_sem_base"] - base["z_pix"])

        if gamma_f == 0.0:
            self.clear_ctx()
            return {"sr": base["img_pix"], "z_out": base["z_pix"], "z_pisa": base["z_pix"]}

        scale_geo = gamma_f * bg
        scale_vae = gamma_f * bv
        scale_sem = gamma_f * bs
        if scale_geo == 0.0 and scale_vae == 0.0 and scale_sem == 0.0:
            self.clear_ctx()
            sr_0 = base["img_sem_base"] if gamma_f == 1.0 else self._decode_no_grad(z_pisa, x_up_lanczos)
            return {"sr": sr_0, "z_out": z_pisa, "z_pisa": z_pisa}

        device = x_up_lanczos.device
        b = x_up_lanczos.shape[0]
        t_pisa = torch.ones((b,), device=device, dtype=torch.long)
        emb = self.empty_prompt_emb.to(device=device, dtype=self.base_dtype).expand(b, -1, -1)

        try:
            if scale_geo != 0.0 or scale_sem != 0.0:
                if scale_geo != 0.0:
                    self.unet_geo_ctx["tangent"] = base["tangent"]
                    self.unet_geo_ctx["c2s2"] = base["c2s2"]
                    self.unet_geo_ctx["m_coh"] = base["m_coh"]
                    self.unet_geo_ctx["rel"] = base["rel"]
                    self.unet_geo_ctx["r_mask"] = base["g_pix"]
                    self.unet_geo_ctx["scale"] = scale_geo
                else:
                    self.unet_geo_ctx["scale"] = 0.0

                if scale_sem != 0.0:
                    self.sem_ctx["struct_tokens"] = self.dino_token_proj(base["dino_hr_pred"], base["f8"])
                    self.sem_ctx["active_scale"] = scale_sem
                    self.sem_ctx["gate_attn"] = base["g_lat"]
                else:
                    self.sem_ctx["struct_tokens"] = None
                    self.sem_ctx["active_scale"] = 0.0

                z_in = base["z"].detach().to(dtype=self.base_dtype)
                if torch.is_grad_enabled():
                    z_in = z_in.requires_grad_(True)
                pred_sem = self.unet_full(z_in, t_pisa, encoder_hidden_states=emb).sample
                z_sem_struct = base["z"] - pred_sem.float()
                z_sem_final = base["z_sem_base"] + base["g_lat"] * (z_sem_struct - base["z_sem_base"])
                z_out = base["z_pix"] + gamma_f * (z_sem_final - base["z_pix"])
            else:
                self.unet_geo_ctx["scale"] = 0.0
                self.sem_ctx["active_scale"] = 0.0
                z_out = z_pisa

            if scale_vae != 0.0:
                self.vae_ctx["tangent"] = base["tangent"]
                self.vae_ctx["c2s2"] = base["c2s2"]
                self.vae_ctx["m_coh"] = base["m_coh"]
                self.vae_ctx["rel"] = base["rel"]
                self.vae_ctx["r_mask"] = base["g_pix"]
                self.vae_ctx["scale"] = scale_vae
            else:
                self.vae_ctx["scale"] = 0.0

            x_out = self._decode_grad(z_out, x_up_lanczos, use_ckpt=use_ckpt)
        finally:
            if not torch.is_grad_enabled():
                self.clear_ctx()

        return {"sr": x_out, "z_out": z_out, "z_pisa": z_pisa}
