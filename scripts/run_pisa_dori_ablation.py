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


def save_gray_map(m_01: torch.Tensor, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = (m_01[0, 0].clamp(0.0, 1.0).cpu().numpy() * 255.0).round().astype(np.uint8)
    Image.fromarray(arr).save(path)


@torch.no_grad()
def compute_dori_and_crack(ms_geo: MultiScaleGeoLoss, img_pix: torch.Tensor, img_gen: torch.Tensor):
    y_pix = (img_pix.float() * ms_geo.luma).sum(1, keepdim=True)
    y_gen = (img_gen.float() * ms_geo.luma).sum(1, keepdim=True)
    h_full, w_full = y_pix.shape[-2:]

    cur_p, cur_s = y_pix, y_gen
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

    m_pix, _, _ = ms_geo.extract_hr_geometry_field(img_pix)
    y_diff = (y_gen - y_pix).abs()
    d_crack = ((1.0 - m_pix).clamp(0.0, 1.0) * conf_s_0 * (y_diff / 0.15).clamp(0.0, 1.0)).clamp(0.0, 1.0)
    d_crack = F.conv2d(F.pad(d_crack, (2, 2, 2, 2), mode="replicate"), ms_geo.smooth1).clamp(0.0, 1.0)
    return d_ori, d_crack


@torch.no_grad()
def main():
    device = torch.device("cuda")
    out_root = Path("runs/phase_d_pk")
    geo_dir = out_root / "geo_maps"
    geo_dir.mkdir(parents=True, exist_ok=True)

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

    arm_names = ["dori_pure", "dori_strong", "dori_plus_crack", "dori_crack_soft", "dori_boost_1.15"]
    lam_means = {a: [] for a in arm_names}
    dori_means, dcrack_means = [], []

    for key, _, lr_path in pairs:
        with Image.open(lr_path) as im:
            up_pil = im.convert("RGB").resize((512, 512), resample=Image.Resampling.LANCZOS)
        x_up_lanczos = torch.from_numpy((np.array(up_pil, dtype=np.float32) / 255.0).transpose(2, 0, 1).copy())[None].to(device)
        x_m1_1 = (x_up_lanczos * 2.0 - 1.0).to(torch.float16)

        z = vae.encode(x_m1_1).latent_dist.mean * scale_f
        pred_sem = unet_full(z, t_pisa, encoder_hidden_states=emb).sample
        pred_pix = unet_pix(z, t_pisa, encoder_hidden_states=emb).sample
        delta_sem = pred_sem - pred_pix

        img_pix = decode_pisa(z - pred_pix, x_up_lanczos)
        img_gen = decode_pisa(z - pred_sem, x_up_lanczos)

        d_ori, d_crack = compute_dori_and_crack(ms_geo, img_pix, img_gen)
        dori_means.append(float(d_ori.mean().item()))
        dcrack_means.append(float(d_crack.mean().item()))

        d_ori_vis = (d_ori / 0.18).clamp(0.0, 1.0)
        d_hall_vis = torch.maximum(d_ori_vis, d_crack).clamp(0.0, 1.0)
        save_gray_map(d_ori_vis, geo_dir / f"{key}_dori.png")
        save_gray_map(d_hall_vis, geo_dir / f"{key}_dhall.png")

        def pool64(h_map: torch.Tensor) -> torch.Tensor:
            return F.adaptive_avg_pool2d(h_map, z.shape[-2:]).to(torch.float16)

        h_pure = (d_ori / 0.25).clamp(0.0, 1.0)
        h_strong = (d_ori / 0.15).clamp(0.0, 1.0)
        h_hall = d_hall_vis

        lam_maps = {
            "dori_pure": (1.0 - 0.90 * pool64(h_pure)).clamp(0.10, 1.0),
            "dori_strong": (1.0 - 1.00 * pool64(h_strong)).clamp(0.0, 1.0),
            "dori_plus_crack": (1.0 - 1.00 * pool64(h_hall)).clamp(0.0, 1.0),
            "dori_crack_soft": (1.0 - 0.75 * pool64(h_hall)).clamp(0.25, 1.0),
            "dori_boost_1.15": (1.15 * (1.0 - pool64(h_hall))).clamp(0.0, 1.15),
        }

        for arm in arm_names:
            lam = lam_maps[arm]
            lam_means[arm].append(float(lam.float().mean().item()))
            z_out = z - (pred_pix + lam * delta_sem)
            save_png(decode_pisa(z_out, x_up_lanczos), out_root / "outputs" / arm / f"{key}.png")

    print(f"[D_ori stats] mean d_ori={np.mean(dori_means):.4f} | mean d_crack={np.mean(dcrack_means):.4f}")
    for arm in arm_names:
        print(f"  [{arm}] mean active lambda_map = {np.mean(lam_means[arm]):.4f}")


if __name__ == "__main__":
    main()
