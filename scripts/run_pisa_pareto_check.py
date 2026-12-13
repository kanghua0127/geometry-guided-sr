from pathlib import Path

import numpy as np
import torch
from diffusers import AutoencoderKL, UNet2DConditionModel
from PIL import Image
from torch.nn import functional as F
from transformers import AutoTokenizer, CLIPTextModel

from ggsr.data.paired_sr import pair_files
from ggsr.losses.decoupled_gan_loss import MultiScaleGeoLoss
from ggsr.metrics.image_quality import uint8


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
def compute_coh_dori(ms_geo: MultiScaleGeoLoss, img_pix: torch.Tensor, img_gen: torch.Tensor):
    """Confidence-gated D_ori: only fires where anchor pisa_pix itself has genuine structure (conf_p > 0.20)."""
    y_pix = (img_pix.float() * ms_geo.luma).sum(1, keepdim=True)
    y_gen = (img_gen.float() * ms_geo.luma).sum(1, keepdim=True)
    h_full, w_full = y_pix.shape[-2:]

    cur_p, cur_s = y_pix, y_gen
    d_scales = []
    for s_idx in range(3):
        if s_idx > 0:
            cur_p = F.avg_pool2d(cur_p, 2)
            cur_s = F.avg_pool2d(cur_s, 2)
        _, c2_p, s2_p, conf_p = ms_geo._stats_from_luma(cur_p)
        _, c2_s, s2_s, conf_s = ms_geo._stats_from_luma(cur_s)
        anchor_gate = ((conf_p - 0.20) / 0.25).clamp(0.0, 1.0)
        dis_s = (0.5 * (1.0 - (c2_p * c2_s + s2_p * s2_s))).clamp(0.0, 1.0)
        d_s = anchor_gate * conf_s * dis_s
        if d_s.shape[-2:] != (h_full, w_full):
            d_s = F.interpolate(d_s, size=(h_full, w_full), mode="bilinear", align_corners=False)
        d_scales.append(d_s)

    d_coh = torch.maximum(d_scales[0], torch.maximum(0.9 * d_scales[1], 0.75 * d_scales[2]))
    return F.conv2d(F.pad(d_coh, (2, 2, 2, 2), mode="replicate"), ms_geo.smooth1).clamp(0.0, 1.0)


@torch.no_grad()
def main():
    device = torch.device("cuda")
    out_root = Path("runs/phase_d_pk")
    pairs = pair_files("data/PK16/HR", "data/PK16/LR_x4")
    ms_geo = MultiScaleGeoLoss().to(device)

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

    global_lams = {
        "pisa_global_0.70": 0.70,
        "pisa_global_0.76": 0.76,
        "pisa_global_0.84": 0.84,
        "pisa_global_1.15": 1.15,
    }
    coh_lams_1 = []
    coh_lams_2 = []

    for key, _, lr_path in pairs:
        with Image.open(lr_path) as im:
            up_pil = im.convert("RGB").resize((512, 512), resample=Image.Resampling.LANCZOS)
        x_up_lanczos = torch.from_numpy((np.array(up_pil, dtype=np.float32) / 255.0).transpose(2, 0, 1).copy())[None].to(device)
        x_m1_1 = (x_up_lanczos * 2.0 - 1.0).to(torch.float16)

        z = vae.encode(x_m1_1).latent_dist.mean * scale_f
        pred_sem = unet_full(z, t_pisa, encoder_hidden_states=emb).sample
        pred_pix = unet_pix(z, t_pisa, encoder_hidden_states=emb).sample
        delta_sem = pred_sem - pred_pix

        for arm, val in global_lams.items():
            save_png(decode_pisa(z - (pred_pix + val * delta_sem), x_up_lanczos), out_root / "outputs" / arm / f"{key}.png")

        img_pix = decode_pisa(z - pred_pix, x_up_lanczos)
        img_gen = decode_pisa(z - pred_sem, x_up_lanczos)

        d_coh = compute_coh_dori(ms_geo, img_pix, img_gen)
        h_coh = (d_coh / 0.20).clamp(0.0, 1.0)
        pool = F.adaptive_avg_pool2d(h_coh, z.shape[-2:]).to(torch.float16)

        lam_coh = (1.0 - 1.0 * pool).clamp(0.0, 1.0)
        lam_coh_110 = (1.10 * (1.0 - pool)).clamp(0.0, 1.10)
        coh_lams_1.append(float(lam_coh.float().mean().item()))
        coh_lams_2.append(float(lam_coh_110.float().mean().item()))

        save_png(decode_pisa(z - (pred_pix + lam_coh * delta_sem), x_up_lanczos), out_root / "outputs" / "dori_coh" / f"{key}.png")
        save_png(decode_pisa(z - (pred_pix + lam_coh_110 * delta_sem), x_up_lanczos), out_root / "outputs" / "dori_coh_b110" / f"{key}.png")

    print(f"[Pareto check inference done] dori_coh mean_lam={np.mean(coh_lams_1):.4f} | dori_coh_b110 mean_lam={np.mean(coh_lams_2):.4f}")


if __name__ == "__main__":
    main()
