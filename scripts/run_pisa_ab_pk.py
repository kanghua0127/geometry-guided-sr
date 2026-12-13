import time
from pathlib import Path

import numpy as np
import torch
from diffusers import AutoencoderKL, StableDiffusionImg2ImgPipeline, UNet2DConditionModel
from PIL import Image
from torch.nn import functional as F
from transformers import AutoTokenizer, CLIPTextModel

from ggsr.data.paired_sr import pair_files
from ggsr.losses.decoupled_gan_loss import MultiScaleGeoLoss
from ggsr.metrics.image_quality import uint8
from ggsr.models.geo_ctrl_diff import GeoCtrlDiff


def load_rgb_tensor(path: Path) -> torch.Tensor:
    arr = np.array(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr.transpose(2, 0, 1).copy())


def tensor_to_pil(t_01: torch.Tensor) -> Image.Image:
    return Image.fromarray(uint8(t_01[0]))


def adain_match(target_01: torch.Tensor, source_01: torch.Tensor) -> torch.Tensor:
    t = target_01.float()
    s = source_01.float()
    t_mean = t.mean(dim=(2, 3), keepdim=True)
    t_std = t.std(dim=(2, 3), keepdim=True)
    s_mean = s.mean(dim=(2, 3), keepdim=True)
    s_std = s.std(dim=(2, 3), keepdim=True)
    return (((t - t_mean) / (t_std + 1e-5)) * s_std + s_mean).clamp(0.0, 1.0)


def save_png(t_01: torch.Tensor, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(uint8(t_01[0])).save(path)


@torch.no_grad()
def main():
    device = torch.device("cuda")
    out_root = Path("runs/phase_d_pk")
    geo_dir = out_root / "geo_maps"
    geo_dir.mkdir(parents=True, exist_ok=True)

    pairs = pair_files("data/PK16/HR", "data/PK16/LR_x4")
    ms_geo = MultiScaleGeoLoss().to(device)

    # ------------------------------------------------------------------
    # Stage 1: diff_anchor (preserve fidelity space z_anc, skips, sr_anc)
    # ------------------------------------------------------------------
    anchor_model = GeoCtrlDiff(
        sd_dir="checkpoints/sd-turbo",
        mode="spatial",
        beta=0.75,
        use_geo_attn=True,
        gradient_checkpointing=False,
    )
    anchor_model.load_stage1_anchor("runs/phase_c/train/diff_anchor_geo/last.pth")
    anchor_model.set_training_stage(1)
    anchor_model = anchor_model.to(device).cast_frozen_dtype(torch.bfloat16).eval()

    anc_cache = {}
    t_anc_list = []
    for key, _, lr_path in pairs:
        lr = load_rgb_tensor(lr_path)[None].to(device)
        x_up = F.interpolate(lr, size=(512, 512), mode="bicubic", align_corners=False).clamp(0.0, 1.0)
        x_m1_1 = x_up * 2.0 - 1.0
        t0 = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z_lr, skips = anchor_model.skip_vae.encode_with_skips(x_m1_1.to(dtype=torch.bfloat16))
            unet_dtype = next(anchor_model.unet.parameters()).dtype
            anchor_model._populate_ctx(
                torch.zeros(1, 3, 64, 64, device=device, dtype=torch.float32),
                torch.zeros(1, 1, 1, 1, device=device, dtype=torch.float32),
                0.0,
            )
            prompt_emb = anchor_model.empty_prompt_emb.to(device=device, dtype=unet_dtype)
            eps = anchor_model.unet(
                z_lr.to(dtype=unet_dtype),
                torch.tensor([anchor_model.t_step], device=device),
                encoder_hidden_states=prompt_emb,
            ).sample
            a_bar = anchor_model.alphas_cumprod[anchor_model.t_step].to(device=device, dtype=torch.float32)
            z_anc = (z_lr.float() - torch.sqrt(1.0 - a_bar) * eps.float()) / torch.sqrt(a_bar)
            rec_m1_1 = anchor_model.skip_vae.decode_with_skips(z_anc.to(dtype=torch.bfloat16), skips)
            sr_anc = ((rec_m1_1.float() + 1.0) * 0.5).clamp(0.0, 1.0)
        t_anc_list.append((time.perf_counter() - t0) * 1000.0)
        save_png(sr_anc, out_root / "outputs" / "diff_anchor" / f"{key}.png")

        m_anc, _, _ = ms_geo.extract_hr_geometry_field(sr_anc)
        m_anc_n = (m_anc / (torch.quantile(m_anc, 0.98) + 1e-6)).clamp(0.0, 1.0)
        Image.fromarray((m_anc_n[0, 0].cpu().numpy() * 255.0).round().astype(np.uint8)).save(geo_dir / f"{key}_manc.png")
        anc_cache[key] = {
            "z_anc": z_anc.cpu(),
            "skips": tuple(s.cpu() for s in skips),
            "sr_anc": sr_anc.cpu(),
            "m_anc": m_anc_n.cpu(),
        }

    print(f"[Stage 1: diff_anchor] {len(pairs)} images | mean latency={np.mean(t_anc_list):.1f}ms")
    skip_vae = anchor_model.skip_vae
    del anchor_model.unet, anchor_model
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Stage 2: TRUE Mode A — Pure Pretrained T2I SD-Turbo (Zero SR FT)
    # ------------------------------------------------------------------
    pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
        "checkpoints/sd-turbo",
        torch_dtype=torch.float16,
        variant="fp16",
        safety_checker=None,
        requires_safety_checker=False,
    ).to(device)
    pipe.set_progress_bar_config(disable=True)
    t2i_scale = float(pipe.vae.config.scaling_factor)
    prompt = "sharp details, photorealistic, high resolution natural texture"
    print(f"[Stage 2: Pure T2I SD-Turbo] vae scaling_factor={t2i_scale:.5f}")

    t2i_times = []
    for idx, (key, _, lr_path) in enumerate(pairs):
        with Image.open(lr_path) as im:
            up_pil = im.convert("RGB").resize((512, 512), resample=Image.Resampling.LANCZOS)
        x_up_lanczos = torch.from_numpy((np.array(up_pil, dtype=np.float32) / 255.0).transpose(2, 0, 1).copy())[None].to(device)

        ac = anc_cache[key]
        z_anc = ac["z_anc"].to(device)
        skips = tuple(s.to(device=device, dtype=torch.bfloat16) for s in ac["skips"])
        sr_anc = ac["sr_anc"].to(device)
        m_anc = ac["m_anc"].to(device)
        anc_pil = tensor_to_pil(sr_anc)

        t0 = time.perf_counter()
        gen_lr = torch.Generator(device=device).manual_seed(2026)
        z_t2i_lr = pipe(
            prompt=prompt,
            image=up_pil,
            strength=0.5,
            num_inference_steps=4,
            guidance_scale=0.0,
            generator=gen_lr,
            output_type="latent",
        ).images

        gen_anc = torch.Generator(device=device).manual_seed(2026)
        z_t2i_anc = pipe(
            prompt=prompt,
            image=anc_pil,
            strength=0.5,
            num_inference_steps=4,
            guidance_scale=0.0,
            generator=gen_anc,
            output_type="latent",
        ).images
        t2i_times.append((time.perf_counter() - t0) * 1000.0)

        # Verify latent scale on first image
        if idx == 0:
            print(
                f"  [Latent Scale Check @ {key}] "
                f"z_anc mean={z_anc.mean().item():.4f} std={z_anc.std().item():.4f} | "
                f"z_t2i mean={z_t2i_anc.float().mean().item():.4f} std={z_t2i_anc.float().std().item():.4f}"
            )

        dec_lr = pipe.vae.decode((z_t2i_lr / t2i_scale).to(torch.float16)).sample
        img_t2i_lr = adain_match((dec_lr.float() * 0.5 + 0.5).clamp(0.0, 1.0), x_up_lanczos)
        save_png(img_t2i_lr, out_root / "outputs" / "t2i_lr_raw" / f"{key}.png")

        dec_anc = pipe.vae.decode((z_t2i_anc / t2i_scale).to(torch.float16)).sample
        img_t2i_anc = adain_match((dec_anc.float() * 0.5 + 0.5).clamp(0.0, 1.0), x_up_lanczos)
        save_png(img_t2i_anc, out_root / "outputs" / "t2i_anc_raw" / f"{key}.png")

        # Mode A Latent Feedback into diff_anchor fidelity space (direct linear blend, shared SD scale)
        m_lat_anc = F.adaptive_avg_pool2d(m_anc, z_anc.shape[-2:])
        z_mode_a = z_anc + (1.0 - 0.85 * m_lat_anc) * (z_t2i_anc.float() - z_anc)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            rec_a = skip_vae.decode_with_skips(z_mode_a.to(torch.bfloat16), skips)
        img_mode_a_lat = adain_match(((rec_a.float() + 1.0) * 0.5).clamp(0.0, 1.0), x_up_lanczos)
        save_png(img_mode_a_lat, out_root / "outputs" / "mode_a_t2i_lat" / f"{key}.png")

        # Mode A Pixel Feedback
        img_mode_a_pix = (sr_anc + (1.0 - 0.85 * m_anc) * (img_t2i_anc - sr_anc)).clamp(0.0, 1.0)
        save_png(img_mode_a_pix, out_root / "outputs" / "mode_a_t2i_pix" / f"{key}.png")

    print(f"[Stage 2 done] mean T2I pair latency={np.mean(t2i_times):.1f}ms")
    del pipe, skip_vae, anc_cache
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Stage 3: Official CVPR 2025 PiSA-SR + Mode B Spatial Control
    # ------------------------------------------------------------------
    sd21_dir = "checkpoints/sd21-base"
    pisa_dir = "checkpoints/pisa-sr"
    tok = AutoTokenizer.from_pretrained(sd21_dir, subfolder="tokenizer")
    te = CLIPTextModel.from_pretrained(sd21_dir, subfolder="text_encoder", variant="fp16").to(device, torch.float16).eval()
    vae = AutoencoderKL.from_pretrained(sd21_dir, subfolder="vae", variant="fp16").to(device, torch.float16).eval()
    unet_full = UNet2DConditionModel.from_pretrained(pisa_dir, subfolder="unet_full").to(device, torch.float16).eval()
    unet_pix = UNet2DConditionModel.from_pretrained(pisa_dir, subfolder="unet_pix").to(device, torch.float16).eval()

    ids = tok("", max_length=tok.model_max_length, padding="max_length", truncation=True, return_tensors="pt").input_ids.to(device)
    emb = te(ids)[0].to(torch.float16)
    del tok, te
    torch.cuda.empty_cache()

    t_pisa = torch.tensor([1], device=device, dtype=torch.long)
    scale_f = float(vae.config.scaling_factor)

    def decode_pisa(z_lat: torch.Tensor, x_up_01: torch.Tensor) -> torch.Tensor:
        out_m1_1 = vae.decode((z_lat / scale_f).to(torch.float16)).sample
        sr_01 = (out_m1_1.float() * 0.5 + 0.5).clamp(0.0, 1.0)
        return adain_match(sr_01, x_up_01)

    pisa_times = []
    for key, _, lr_path in pairs:
        with Image.open(lr_path) as im:
            up_pil = im.convert("RGB").resize((512, 512), resample=Image.Resampling.LANCZOS)
        x_up_lanczos = torch.from_numpy((np.array(up_pil, dtype=np.float32) / 255.0).transpose(2, 0, 1).copy())[None].to(device)
        x_m1_1 = (x_up_lanczos * 2.0 - 1.0).to(torch.float16)

        t0 = time.perf_counter()
        z = vae.encode(x_m1_1).latent_dist.mean * scale_f
        pred_sem = unet_full(z, t_pisa, encoder_hidden_states=emb).sample
        pred_pix = unet_pix(z, t_pisa, encoder_hidden_states=emb).sample

        z_pix = z - pred_pix
        z_g05 = z - (pred_pix + 0.5 * (pred_sem - pred_pix))
        z_gen = z - pred_sem

        img_pix = decode_pisa(z_pix, x_up_lanczos)
        img_g05 = decode_pisa(z_g05, x_up_lanczos)
        img_gen = decode_pisa(z_gen, x_up_lanczos)

        # Mode B spatial geometry mask from img_pix (zero HR leakage)
        m_pix, _, _ = ms_geo.extract_hr_geometry_field(img_pix)
        m_pix_n = (m_pix / (torch.quantile(m_pix, 0.98) + 1e-6)).clamp(0.0, 1.0)
        Image.fromarray((m_pix_n[0, 0].cpu().numpy() * 255.0).round().astype(np.uint8)).save(geo_dir / f"{key}_mpix.png")
        m_lat = F.adaptive_avg_pool2d(m_pix_n, z.shape[-2:]).to(torch.float16)

        z_mode_b_085 = z - (pred_pix + (1.0 - 0.85 * m_lat) * (pred_sem - pred_pix))
        z_mode_b_100 = z - (pred_pix + (1.0 - 1.00 * m_lat) * (pred_sem - pred_pix))
        z_mode_b_130 = z - (pred_pix + (1.3 * (1.0 - m_lat)) * (pred_sem - pred_pix))

        img_mb_085 = decode_pisa(z_mode_b_085, x_up_lanczos)
        img_mb_100 = decode_pisa(z_mode_b_100, x_up_lanczos)
        img_mb_130 = decode_pisa(z_mode_b_130, x_up_lanczos)
        pisa_times.append((time.perf_counter() - t0) * 1000.0)

        save_png(img_pix, out_root / "outputs" / "pisa_pix" / f"{key}.png")
        save_png(img_g05, out_root / "outputs" / "pisa_global_0.5" / f"{key}.png")
        save_png(img_gen, out_root / "outputs" / "pisa_global_1.0" / f"{key}.png")
        save_png(img_mb_085, out_root / "outputs" / "mode_b_spatial_b0.85" / f"{key}.png")
        save_png(img_mb_100, out_root / "outputs" / "mode_b_spatial_b1.00" / f"{key}.png")
        save_png(img_mb_130, out_root / "outputs" / "mode_b_boost_1.3" / f"{key}.png")

    print(f"[Stage 3 done] 16 images x 11 arms complete | PiSA-SR+ModeB batch={np.mean(pisa_times):.1f}ms/img")


if __name__ == "__main__":
    main()
