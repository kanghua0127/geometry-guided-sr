import torch
from diffusers import AutoencoderKL, UNet2DConditionModel
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from transformers import AutoTokenizer, CLIPTextModel

from ggsr.losses.decoupled_gan_loss import MultiScaleGeoLoss
from ggsr.models.struct_diff_sr import adain_match
from ggsr.models.struct_diff_v3 import (
    DecoupledStructAttnV3,
    FullUNetSFTPyramid,
    HRStructTokenProjector,
    SFTWrappedResnet,
    extract_differentiable_signed_grad,
)
from ggsr.models.struct_prior_net import (
    StructPriorPredictorV2,
    extract_hr_struct_targets,
)


class StructDiffV5(nn.Module):
    """Stage-2 Decoupled Dual-Branch Structure-Guided Diffusion SR.

    - 9-stage Spatial-SFT operates exclusively on `unet_pix` (geometric fidelity branch).
    - 16-layer DecoupledStructAttnV3 (`attn2`) operates exclusively on `unet_full` (perceptual branch).
    - Output composes `z_out = z_pisa + dz_pix + dz_sem` so fidelity & sharpness do not cancel or blur.
    """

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
        self.unet_pix.enable_gradient_checkpointing()
        self.unet_full.enable_gradient_checkpointing()

        self.ms_geo = MultiScaleGeoLoss()
        self.prior_net = StructPriorPredictorV2(dino_dir=dino_dir, dino_dtype=base_dtype)
        if prior_ckpt:
            sd = torch.load(prior_ckpt, map_location="cpu", weights_only=True)
            self.prior_net.load_trainable_state_dict(sd["ema"])
        self.prior_net.eval()
        for p in self.prior_net.parameters():
            p.requires_grad_(False)

        # Trainable Stage-2 modules (identical param budget ~23.595M to StructDiffV3/V4)
        self.sft_pyramid = FullUNetSFTPyramid()
        self.token_proj = HRStructTokenProjector(struct_dim=768)

        # Two strictly decoupled runtime contexts
        self.pix_ctx = {"sft": None, "active_scale": 0.0, "gate_sft": None}
        self.sem_ctx = {"struct_tokens": None, "active_scale": 0.0, "gate_attn": None}

        # Wrap all 9 unet_pix stages (down0..3, mid, up0..3) resnets[-1] with SFT; keep unet_full ResNets untouched
        for i, blk in enumerate(self.unet_pix.down_blocks):
            blk.resnets[-1] = SFTWrappedResnet(blk.resnets[-1], f"down{i}", self.pix_ctx)
        self.unet_pix.mid_block.resnets[-1] = SFTWrappedResnet(
            self.unet_pix.mid_block.resnets[-1], "mid", self.pix_ctx
        )
        for i, blk in enumerate(self.unet_pix.up_blocks):
            blk.resnets[-1] = SFTWrappedResnet(blk.resnets[-1], f"up{i}", self.pix_ctx)

        # Install decoupled structural cross-attention on all 16 unet_full attn2 layers; keep unet_pix attn untouched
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
                    ctx_ref=self.sem_ctx,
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

    def trainable_state_dict(self) -> dict[str, dict[str, torch.Tensor]]:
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
        self.pix_ctx["sft"] = None
        self.pix_ctx["active_scale"] = 0.0
        self.pix_ctx["gate_sft"] = None
        self.sem_ctx["struct_tokens"] = None
        self.sem_ctx["active_scale"] = 0.0
        self.sem_ctx["gate_attn"] = None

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
        beta: float | None = 1.0,
        beta_pix: float | None = None,
        beta_sem: float | None = None,
        use_ckpt: bool = True,
        gate_mode: str = "dual_attn",
    ) -> dict:
        assert gate_mode in ("none", "lat", "dual", "dual_attn"), f"Unknown gate_mode: {gate_mode}"
        gamma_f = float(gamma)
        bp = float(beta if beta_pix is None else beta_pix)
        bs = float(beta if beta_sem is None else beta_sem)
        z_pisa = base["z_pix"] + gamma_f * (base["z_sem_base"] - base["z_pix"])

        if gamma_f == 0.0:
            self.clear_ctx()
            zeros = torch.zeros_like(base["z_pix"])
            return {
                "sr": base["img_pix"],
                "z_out": base["z_pix"],
                "z_pix_out": base["z_pix"],
                "z_pisa": base["z_pix"],
                "dz_pix": zeros,
                "dz_sem": zeros,
            }

        scale_pix = gamma_f * bp
        scale_sem = gamma_f * bs
        if scale_pix == 0.0 and scale_sem == 0.0:
            self.clear_ctx()
            sr_0 = base["img_sem_base"] if gamma_f == 1.0 else self._decode_no_grad(z_pisa, x_up_lanczos)
            zeros = torch.zeros_like(z_pisa)
            return {
                "sr": sr_0,
                "z_out": z_pisa,
                "z_pix_out": base["z_pix"],
                "z_pisa": z_pisa,
                "dz_pix": zeros,
                "dz_sem": zeros,
            }

        device = x_up_lanczos.device
        b = x_up_lanczos.shape[0]
        t_pisa = torch.ones((b,), device=device, dtype=torch.long)
        emb = self.empty_prompt_emb.to(device=device, dtype=self.base_dtype).expand(b, -1, -1)

        sft_dict, c8, c32 = self.sft_pyramid(base["sketch_hr"], base["f4"], base["f8"])
        struct_tokens = self.token_proj(base["dino_hr_pred"], c8, c32) if scale_sem != 0.0 else None

        g_lat = base["g_lat"]
        use_lat_gate = gate_mode in ("lat", "dual", "dual_attn")
        gate_sft = g_lat if gate_mode in ("dual", "dual_attn") else None
        gate_attn = g_lat if gate_mode == "dual_attn" else None

        try:
            if scale_pix != 0.0:
                self.pix_ctx["sft"] = sft_dict
                self.pix_ctx["active_scale"] = scale_pix
                self.pix_ctx["gate_sft"] = gate_sft
                z_in_p = base["z"].detach().to(dtype=self.base_dtype)
                if torch.is_grad_enabled():
                    z_in_p = z_in_p.requires_grad_(True)
                pred_pix_s = self.unet_pix(z_in_p, t_pisa, encoder_hidden_states=emb).sample
                dz_pix_raw = (base["z"] - pred_pix_s.float()) - base["z_pix"]
                dz_pix = g_lat * dz_pix_raw if use_lat_gate else dz_pix_raw
            else:
                dz_pix = torch.zeros_like(base["z_pix"])

            if scale_sem != 0.0:
                self.sem_ctx["struct_tokens"] = struct_tokens
                self.sem_ctx["active_scale"] = scale_sem
                self.sem_ctx["gate_attn"] = gate_attn
                z_in_s = base["z"].detach().to(dtype=self.base_dtype)
                if torch.is_grad_enabled():
                    z_in_s = z_in_s.requires_grad_(True)
                pred_sem_s = self.unet_full(z_in_s, t_pisa, encoder_hidden_states=emb).sample
                dz_sem_raw = (base["z"] - pred_sem_s.float()) - base["z_sem_base"]
                dz_sem = g_lat * dz_sem_raw if use_lat_gate else dz_sem_raw
            else:
                dz_sem = torch.zeros_like(base["z_sem_base"])
        finally:
            if not torch.is_grad_enabled():
                self.clear_ctx()

        z_pix_out = base["z_pix"] + dz_pix
        z_out = z_pisa + dz_pix + dz_sem
        x_out = self._decode_grad(z_out, x_up_lanczos, use_ckpt=use_ckpt)
        return {
            "sr": x_out,
            "z_out": z_out,
            "z_pix_out": z_pix_out,
            "z_pisa": z_pisa,
            "dz_pix": dz_pix,
            "dz_sem": dz_sem,
        }
