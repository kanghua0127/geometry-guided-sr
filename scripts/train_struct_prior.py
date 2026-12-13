import argparse
import json
import math
import random
import time
from pathlib import Path

import cv2
cv2.setNumThreads(0)
try:
    cv2.ocl.setUseOpenCL(False)
except Exception:
    pass

import numpy as np
import torch
from diffusers import AutoencoderKL, UNet2DConditionModel
from PIL import Image
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, CLIPTextModel

from ggsr.data.real_degradation import degrade_hr_to_lr
from ggsr.models.struct_diff_sr import adain_match
from ggsr.models.struct_prior_net import StructPriorPredictorV2, extract_hr_struct_targets
from train_pisa_geo_rectifier import mild_dslr_degrade


def _worker_init(worker_id: int):
    cv2.setNumThreads(0)
    try:
        cv2.ocl.setUseOpenCL(False)
    except Exception:
        pass
    seed = torch.initial_seed() % (2**31 - 1)
    random.seed(seed + worker_id)
    np.random.seed(seed + worker_id)


def _fast_grad_energy(rgb_u8: np.ndarray) -> float:
    g = rgb_u8.astype(np.float32).mean(axis=2)
    dx = np.abs(g[:, 1:] - g[:, :-1]).mean()
    dy = np.abs(g[1:, :] - g[:-1, :]).mean()
    return float(dx + dy)


def _inject_periodic_or_text(hr_patch: np.ndarray) -> np.ndarray:
    """Inject crisp HR periodic architectural grid or anti-aliased typography prior to degradation."""
    out = hr_patch.copy()
    p = out.shape[0]
    if random.random() < 0.5:
        rw = random.randint(64, 160)
        rh = random.randint(64, 160)
        x0 = random.randint(0, p - rw)
        y0 = random.randint(0, p - rh)
        canvas = out[y0 : y0 + rh, x0 : x0 + rw].copy()
        period = random.randint(6, 16)
        thick = random.choice([1, 1, 2])
        ortho = random.random() < 0.55
        angle = random.choice([0, 30, 45, 90])

        mean_luma = float(canvas.mean())
        if mean_luma > 128.0:
            fg = tuple(int(v) for v in np.random.randint(15, 75, size=3))
        else:
            fg = tuple(int(v) for v in np.random.randint(185, 245, size=3))

        diag = int(math.hypot(rw, rh)) + 16
        overlay = np.zeros((diag, diag, 3), dtype=np.uint8)
        mask = np.zeros((diag, diag), dtype=np.uint8)
        for pos in range(0, diag, period):
            cv2.line(overlay, (0, pos), (diag - 1, pos), fg, thickness=thick, lineType=cv2.LINE_AA)
            cv2.line(mask, (0, pos), (diag - 1, pos), 255, thickness=thick, lineType=cv2.LINE_AA)
            if ortho:
                cv2.line(overlay, (pos, 0), (pos, diag - 1), fg, thickness=thick, lineType=cv2.LINE_AA)
                cv2.line(mask, (pos, 0), (pos, diag - 1), 255, thickness=thick, lineType=cv2.LINE_AA)

        m_rot = cv2.getRotationMatrix2D((diag * 0.5, diag * 0.5), float(angle), 1.0)
        ov_rot = cv2.warpAffine(overlay, m_rot, (diag, diag), flags=cv2.INTER_LINEAR)
        mk_rot = cv2.warpAffine(mask, m_rot, (diag, diag), flags=cv2.INTER_LINEAR)
        sx = (diag - rw) // 2
        sy = (diag - rh) // 2
        alpha = (mk_rot[sy : sy + rh, sx : sx + rw, None].astype(np.float32) / 255.0) * random.uniform(0.75, 0.98)
        blended = canvas.astype(np.float32) * (1.0 - alpha) + ov_rot[sy : sy + rh, sx : sx + rw].astype(np.float32) * alpha
        out[y0 : y0 + rh, x0 : x0 + rw] = np.clip(np.round(blended), 0, 255).astype(np.uint8)
    else:
        fonts = [
            cv2.FONT_HERSHEY_SIMPLEX,
            cv2.FONT_HERSHEY_DUPLEX,
            cv2.FONT_HERSHEY_COMPLEX,
            cv2.FONT_HERSHEY_TRIPLEX,
        ]
        words = ["CVPR 2026", "EXIT 402", "FLOOR B2", "SECTOR 8A", "NO. 739", "STRUCT SR", "GATE 15"]
        n_lines = random.randint(1, 3)
        x0 = random.randint(12, max(16, p - 140))
        y_cur = random.randint(28, max(32, p - 24 * n_lines))
        local_mean = float(out[max(0, y_cur - 24) : min(p, y_cur + 40), x0 : min(p, x0 + 130)].mean())
        if local_mean > 128.0:
            fg = tuple(int(v) for v in np.random.randint(10, 60, size=3))
        else:
            fg = tuple(int(v) for v in np.random.randint(200, 252, size=3))
        for _ in range(n_lines):
            txt = random.choice(words)
            font = random.choice(fonts)
            sc = random.uniform(0.45, 0.95)
            th = random.choice([1, 1, 2])
            cv2.putText(out, txt, (x0, min(p - 6, y_cur)), font, sc, fg, thickness=th, lineType=cv2.LINE_AA)
            y_cur += int(26 * sc) + 10
            if y_cur >= p - 8:
                break
    return out


class StructureAwareDiv2KDataset(Dataset):
    """65% hard-structure crop mining + 15% periodic-grid/text augmentation -> Real/DSLR LR."""

    def __init__(self, hr_dir: str | Path, patch_hr: int = 256, scale: int = 4):
        assert patch_hr % 16 == 0
        self.hr_files = sorted(Path(hr_dir).glob("*.png"))
        if not self.hr_files:
            raise FileNotFoundError(f"No PNGs in {hr_dir}")
        self.patch_hr = int(patch_hr)
        self.scale = int(scale)

    def __len__(self) -> int:
        return len(self.hr_files) * 4

    def __getitem__(self, idx: int):
        path = self.hr_files[idx % len(self.hr_files)]
        with Image.open(path) as im:
            rgb = np.array(im.convert("RGB"), dtype=np.uint8)

        h, w, _ = rgb.shape
        p = self.patch_hr
        if h < p or w < p:
            rgb = cv2.resize(rgb, (max(w, p), max(h, p)), interpolation=cv2.INTER_CUBIC)
            h, w, _ = rgb.shape

        if random.random() < 0.65:
            best_patch, best_e = None, -1.0
            for _ in range(4):
                y = random.randrange(h - p + 1)
                x = random.randrange(w - p + 1)
                cand = rgb[y : y + p, x : x + p]
                e = _fast_grad_energy(cand)
                if e > best_e:
                    best_e = e
                    best_patch = cand
            hr_patch = best_patch
        else:
            y = random.randrange(h - p + 1)
            x = random.randrange(w - p + 1)
            hr_patch = rgb[y : y + p, x : x + p]

        if random.random() < 0.5:
            hr_patch = np.ascontiguousarray(hr_patch[:, ::-1])
        if random.random() < 0.5:
            hr_patch = np.ascontiguousarray(hr_patch[::-1, :])
        k_rot = random.randrange(4)
        if k_rot:
            hr_patch = np.ascontiguousarray(np.rot90(hr_patch, k_rot))

        if random.random() < 0.15:
            hr_patch = _inject_periodic_or_text(hr_patch)

        rng = np.random.default_rng(int(np.random.randint(0, 2**31 - 1)))
        if rng.random() < 0.70:
            lr_u8 = degrade_hr_to_lr(hr_patch, rng=rng, scale=self.scale)
        else:
            lr_u8 = mild_dslr_degrade(hr_patch, rng=rng, scale=self.scale)

        up_pil = Image.fromarray(lr_u8).resize((p, p), resample=Image.Resampling.LANCZOS)
        hr_t = torch.from_numpy(hr_patch.astype(np.float32).transpose(2, 0, 1).copy()) / 255.0
        up_t = torch.from_numpy(np.array(up_pil, dtype=np.float32).transpose(2, 0, 1).copy()) / 255.0
        return {"hr": hr_t, "x_up": up_t}


class FrozenPiSABase(nn.Module):
    """Frozen official CVPR'25 PiSA-SR base producing paired (img_pix, img_sem) in one batched VAE decode."""

    def __init__(
        self,
        sd21_dir: str = "checkpoints/sd21-base",
        pisa_dir: str = "checkpoints/pisa-sr",
        dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__()
        self.dtype = dtype
        tok = AutoTokenizer.from_pretrained(sd21_dir, subfolder="tokenizer")
        te = CLIPTextModel.from_pretrained(sd21_dir, subfolder="text_encoder", variant="fp16")
        ids = tok("", max_length=tok.model_max_length, padding="max_length", truncation=True, return_tensors="pt").input_ids
        with torch.no_grad():
            emb = te(ids)[0].to(dtype=dtype)
        self.register_buffer("empty_prompt_emb", emb)
        del tok, te

        self.vae = AutoencoderKL.from_pretrained(sd21_dir, subfolder="vae", variant="fp16").to(dtype=dtype)
        self.unet_pix = UNet2DConditionModel.from_pretrained(pisa_dir, subfolder="unet_pix").to(dtype=dtype)
        self.unet_full = UNet2DConditionModel.from_pretrained(pisa_dir, subfolder="unet_full").to(dtype=dtype)
        self.scale_f = float(self.vae.config.scaling_factor)

        for mod in (self.vae, self.unet_pix, self.unet_full):
            mod.eval()
            for p in mod.parameters():
                p.requires_grad_(False)

    @torch.no_grad()
    def forward(self, x_up: torch.Tensor):
        device = x_up.device
        b = x_up.shape[0]
        x_m1_1 = (x_up.float() * 2.0 - 1.0).to(self.dtype)
        z = self.vae.encode(x_m1_1).latent_dist.mean * self.scale_f
        t_pisa = torch.ones((b,), device=device, dtype=torch.long)
        emb = self.empty_prompt_emb.to(device=device, dtype=self.dtype).expand(b, -1, -1)

        pred_pix = self.unet_pix(z, t_pisa, encoder_hidden_states=emb).sample
        pred_sem = self.unet_full(z, t_pisa, encoder_hidden_states=emb).sample

        z_f = z.float()
        z_pix = z_f - pred_pix.float()
        z_sem = z_f - pred_sem.float()

        dec_in = (torch.cat([z_pix, z_sem], dim=0) / self.scale_f).to(self.dtype)
        out_m1_1 = self.vae.decode(dec_in).sample
        p_pix, p_sem = out_m1_1.chunk(2, dim=0)
        img_pix = adain_match((p_pix.float() * 0.5 + 0.5).clamp(0.0, 1.0), x_up)
        img_sem = adain_match((p_sem.float() * 0.5 + 0.5).clamp(0.0, 1.0), x_up)
        return img_pix, img_sem


def soft_dice_loss(pred_01: torch.Tensor, target_01: torch.Tensor) -> torch.Tensor:
    num = 2.0 * (pred_01 * target_01).sum(dim=(1, 2, 3)) + 1e-4
    den = pred_01.sum(dim=(1, 2, 3)) + target_01.sum(dim=(1, 2, 3)) + 1e-4
    return (1.0 - num / den).mean()


def multi_scale_struct_ori_loss(
    c2_pred: torch.Tensor,
    s2_pred: torch.Tensor,
    c2_gt: torch.Tensor,
    s2_gt: torch.Tensor,
    m_gt: torch.Tensor,
) -> torch.Tensor:
    weights = (0.5, 0.3, 0.2)
    loss = c2_pred.new_zeros(())
    cp, sp, cg, sg, mg = c2_pred, s2_pred, c2_gt, s2_gt, m_gt
    for idx, w in enumerate(weights):
        if idx > 0:
            cp = F.avg_pool2d(cp, 2)
            sp = F.avg_pool2d(sp, 2)
            np_ = torch.sqrt(cp * cp + sp * sp + 1e-8)
            cp, sp = cp / np_, sp / np_

            cg = F.avg_pool2d(cg, 2)
            sg = F.avg_pool2d(sg, 2)
            ng_ = torch.sqrt(cg * cg + sg * sg + 1e-8)
            cg, sg = cg / ng_, sg / ng_

            mg = F.avg_pool2d(mg, 2)
        dis = 1.0 - (cp * cg + sp * sg)
        loss = loss + w * ((mg * dis).sum() / (mg.sum() + 1e-4))
    return loss


def log_fft_mag_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    with torch.amp.autocast("cuda", enabled=False):
        zp = torch.fft.rfft2(pred.float(), norm="ortho")
        zt = torch.fft.rfft2(target.float(), norm="ortho")
        ap = torch.log1p(torch.sqrt(zp.real.pow(2) + zp.imag.pow(2) + 1e-8))
        at = torch.log1p(torch.sqrt(zt.real.pow(2) + zt.imag.pow(2) + 1e-8))
        return (ap - at).abs().mean()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="struct_prior_v2")
    p.add_argument("--hr-dir", default="data/DIV2K_full/DIV2K_train_HR")
    p.add_argument("--patch-hr", type=int, default=256)
    p.add_argument("--steps", type=int, default=5000)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--ema-decay", type=float, default=0.998)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--resume", default="")
    args = p.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda")
    out_dir = Path("runs/phase_f_stage1") / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(vars(args), indent=2))

    pisa_base = FrozenPiSABase(dtype=torch.bfloat16).to(device)
    model = StructPriorPredictorV2(dino_dir="checkpoints/dinov2-small", dino_dtype=torch.bfloat16).to(device)
    ds = StructureAwareDiv2KDataset(args.hr_dir, patch_hr=args.patch_hr, scale=4)
    dl = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        drop_last=True,
        worker_init_fn=_worker_init,
    )
    it = iter(dl)

    opt = torch.optim.AdamW(model.trainable_parameters(), lr=args.lr, weight_decay=1e-4)
    warmup = 200

    def lr_lambda(step_idx: int) -> float:
        if step_idx < warmup:
            return float(step_idx + 1) / float(warmup)
        prog = float(step_idx - warmup) / max(1, args.steps - warmup)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    ema_sd = {k: v.clone() for k, v in model.trainable_state_dict().items()}
    start_step = 1

    if args.resume and Path(args.resume).exists():
        ck = torch.load(args.resume, map_location="cpu", weights_only=True)
        model.load_trainable_state_dict(ck["model"])
        ema_sd = {k: v.clone() for k, v in ck["ema"].items()}
        if "opt" in ck:
            opt.load_state_dict(ck["opt"])
        if "sched" in ck:
            sched.load_state_dict(ck["sched"])
        start_step = int(ck.get("step", 0)) + 1
        print(f"[{args.name}] Resumed from {args.resume} at step {start_step}", flush=True)

    t0 = time.perf_counter()
    model.train()
    for step in range(start_step, args.steps + 1):
        try:
            batch = next(it)
        except StopIteration:
            it = iter(dl)
            batch = next(it)

        hr = batch["hr"].to(device, non_blocking=True)
        x_up = batch["x_up"].to(device, non_blocking=True)
        h, w = hr.shape[-2:]

        with torch.no_grad():
            img_pix, img_sem = pisa_base(x_up)
            gt = extract_hr_struct_targets(model.ms_geo, hr)
            dino_hr = model.dino_extractor(hr, (h // 8, w // 8))
            dino_pix = model.dino_extractor(img_pix, (h // 8, w // 8))
            dino_sem = model.dino_extractor(img_sem, (h // 8, w // 8))

        opt.zero_grad(set_to_none=True)
        out = model(x_up, img_pix, img_sem, dino_pix=dino_pix, dino_sem=dino_sem)

        l_m = (
            F.binary_cross_entropy_with_logits(out["logit_m"], gt["m"])
            + 0.5 * soft_dice_loss(out["m"], gt["m"])
            + 0.5 * (out["m"] - gt["m"]).abs().mean()
        )
        l_ori = multi_scale_struct_ori_loss(out["c2"], out["s2"], gt["c2"], gt["s2"], gt["m"])
        l_grad = ((1.0 + 3.0 * gt["m"]) * ((out["gx"] - gt["gx"]).abs() + (out["gy"] - gt["gy"]).abs())).mean()
        l_fft = log_fft_mag_loss(
            torch.cat([out["m"], out["gx"], out["gy"]], dim=1),
            torch.cat([gt["m"], gt["gx"], gt["gy"]], dim=1),
        )
        l_dino = (
            (1.0 - F.cosine_similarity(out["dino_hr_pred"], dino_hr, dim=1)).mean()
            + 0.25 * (out["dino_hr_pred"] - dino_hr).abs().mean()
        )

        loss = 1.0 * l_m + 0.8 * l_ori + 1.0 * l_grad + 0.25 * l_fft + 0.8 * l_dino
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.trainable_parameters(), 1.0)
        opt.step()
        sched.step()

        with torch.no_grad():
            cur_sd = model.trainable_state_dict()
            for k, v in ema_sd.items():
                v.mul_(args.ema_decay).add_(cur_sd[k], alpha=1.0 - args.ema_decay)

        if step == 1 or step % 200 == 0 or step == args.steps:
            with torch.no_grad():
                st_sem = extract_hr_struct_targets(model.ms_geo, img_sem)
                ang_pred = 0.5 * torch.rad2deg(
                    torch.acos((out["c2"] * gt["c2"] + out["s2"] * gt["s2"]).clamp(-1.0, 1.0))
                )
                ang_sem = 0.5 * torch.rad2deg(
                    torch.acos((st_sem["c2"] * gt["c2"] + st_sem["s2"] * gt["s2"]).clamp(-1.0, 1.0))
                )
                ori_pred = float((gt["m"] * ang_pred).sum() / (gt["m"].sum() + 1e-6))
                ori_sem = float((gt["m"] * ang_sem).sum() / (gt["m"].sum() + 1e-6))

                gp = torch.sqrt(out["gx"] ** 2 + out["gy"] ** 2 + 1e-8)
                gs = torch.sqrt(st_sem["gx"] ** 2 + st_sem["gy"] ** 2 + 1e-8)
                gg = torch.sqrt(gt["gx"] ** 2 + gt["gy"] ** 2 + 1e-8)
                gcos_pred = float(
                    (gt["m"] * ((out["gx"] * gt["gx"] + out["gy"] * gt["gy"]) / (gp * gg))).sum()
                    / (gt["m"].sum() + 1e-6)
                )
                gcos_sem = float(
                    (gt["m"] * ((st_sem["gx"] * gt["gx"] + st_sem["gy"] * gt["gy"]) / (gs * gg))).sum()
                    / (gt["m"].sum() + 1e-6)
                )

                cos_pred = float(F.cosine_similarity(out["dino_hr_pred"], dino_hr, dim=1).mean())
                cos_sem = float(F.cosine_similarity(dino_sem, dino_hr, dim=1).mean())
            dt = time.perf_counter() - t0
            print(
                f"[{args.name} | step {step:4d}/{args.steps}] loss={float(loss):.4f} "
                f"m={float(l_m):.3f} ori={float(l_ori):.3f} grad={float(l_grad):.3f} "
                f"fft={float(l_fft):.3f} dino={float(l_dino):.3f} | "
                f"Ori°: {ori_sem:.2f}->{ori_pred:.2f} | "
                f"GradCos: {gcos_sem:.3f}->{gcos_pred:.3f} | "
                f"DINOcos: {cos_sem:.3f}->{cos_pred:.3f} ({dt:.1f}s)",
                flush=True,
            )

        if step % 1000 == 0 or step == args.steps:
            torch.save(
                {
                    "model": model.trainable_state_dict(),
                    "ema": ema_sd,
                    "opt": opt.state_dict(),
                    "sched": sched.state_dict(),
                    "step": step,
                },
                out_dir / "last.pth",
            )

    print(f"[{args.name}] Finished {args.steps} steps in {(time.perf_counter() - t0) / 60.0:.2f} min", flush=True)


if __name__ == "__main__":
    main()
