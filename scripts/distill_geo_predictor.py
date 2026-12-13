import argparse
import random
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from ggsr.data.real_degradation import RealDegradSRDataset
from ggsr.losses.decoupled_gan_loss import MultiScaleGeoLoss
from ggsr.models.geo_ctrl_diff import GeoCtrlDiff
from ggsr.utils.seed import seed_all


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--anchor", default="runs/phase_c/train/diff_anchor/last.pth")
    p.add_argument("--out", default="runs/phase_c/train/diff_anchor_geo/last.pth")
    p.add_argument("--hr-dir", default="data/DIV2K_full/DIV2K_train_HR")
    p.add_argument("--steps", type=int, default=800)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--patch-hr", type=int, default=384)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--seed", type=int, default=2026)
    args = p.parse_args()

    seed_all(args.seed)
    device = torch.device("cuda")

    model = GeoCtrlDiff(sd_dir="checkpoints/sd-turbo", mode="spatial", use_geo_attn=True, gradient_checkpointing=False)
    model.load_stage1_anchor(args.anchor)
    model.set_training_stage(1)
    model.requires_grad_(False)
    model.geo_predictor.requires_grad_(True)
    model = model.to(device)
    model.cast_frozen_dtype(torch.bfloat16)
    model.train()

    ms_geo = MultiScaleGeoLoss().to(device)
    params = list(model.geo_predictor.parameters())
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=1e-5)

    ds = RealDegradSRDataset(args.hr_dir, patch_hr=args.patch_hr, scale=4, augment=True)
    gen = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(
        ds, batch_size=args.batch, shuffle=True, num_workers=4, pin_memory=True, drop_last=True, worker_init_fn=seed_worker, generator=gen, persistent_workers=True
    )
    it = iter(loader)

    t0_all = time.perf_counter()
    for step in range(1, args.steps + 1):
        try:
            batch = next(it)
        except StopIteration:
            it = iter(loader)
            batch = next(it)

        lr = batch["lr"].to(device, non_blocking=True)
        hr = batch["hr"].to(device, non_blocking=True)

        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            geo_lat, geo_hr = model.predict_geo_only(lr)
        gl_f = geo_lat.float()
        gh_f = geo_hr.float()

        m_lat, c2_lat, s2_lat = ms_geo.extract_scale_space_geometry_field(hr, scale=8)
        m_hr, c2_hr, s2_hr = ms_geo.extract_hr_geometry_field(hr)

        l_m_lat = (gl_f[:, 0:1] - m_lat).abs().mean()
        ori_l1_lat = (m_lat * ((gl_f[:, 1:2] - c2_lat).abs() + (gl_f[:, 2:3] - s2_lat).abs())).sum() / (m_lat.sum() + 1e-6)
        ori_cos_lat = (m_lat * (1.0 - (gl_f[:, 1:2] * c2_lat + gl_f[:, 2:3] * s2_lat))).sum() / (m_lat.sum() + 1e-6)

        l_m_hr = (gh_f[:, 0:1] - m_hr).abs().mean()
        ori_l1_hr = (m_hr * ((gh_f[:, 1:2] - c2_hr).abs() + (gh_f[:, 2:3] - s2_hr).abs())).sum() / (m_hr.sum() + 1e-6)

        loss = (l_m_lat + 0.5 * ori_l1_lat + 0.5 * ori_cos_lat) + 0.5 * (l_m_hr + 0.3 * ori_l1_hr)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()

        if step % 100 == 0 or step == 1:
            align = float((m_lat * (gl_f[:, 1:2] * c2_lat + gl_f[:, 2:3] * s2_lat)).sum() / (m_lat.sum() + 1e-6))
            print(
                f"[distill] step {step}/{args.steps} l_m_lat={float(l_m_lat):.4f} ori_cos_align={align:.4f} "
                f"c2_std={float(gl_f[:,1].std()):.4f} l_m_hr={float(l_m_hr):.4f}",
                flush=True,
            )

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    added_sd = {}
    for n, p_val in model.state_dict().items():
        if any(k in n for k in ("pix_A", "pix_B", "sem_A", "sem_B", "skip_convs", "geo_predictor", "geo_mlps", "head_scale")):
            added_sd[n] = p_val.detach().cpu()
    torch.save({"step": args.steps, "stage": 1, "mode": "spatial", "beta": 0.75, "use_geo_attn": True, "lora_rank": 16, "model": added_sd}, out_p)
    print(f"Saved {out_p} in {time.perf_counter() - t0_all:.1f}s", flush=True)

    # Diagnostic on Urban100_RealDeg img_001
    model.eval()
    hr_i = torch.from_numpy(np.array(Image.open("data/Urban100_RealDeg/HR/img_001.png").convert("RGB"), dtype=np.float32).transpose(2, 0, 1))[None].to(device) / 255.0
    lr_i = torch.from_numpy(np.array(Image.open("data/Urban100_RealDeg/LR_x4/img_001x4.png").convert("RGB"), dtype=np.float32).transpose(2, 0, 1))[None].to(device) / 255.0
    hr_i, lr_i = hr_i[:, :, :384, :384], lr_i[:, :, :96, :96]
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        gl, gh = model.predict_geo_only(lr_i)
    gl = gl.float()
    m_lat, c2_lat, s2_lat = ms_geo.extract_scale_space_geometry_field(hr_i, scale=8)
    l_m_lat = float((gl[:, 0:1] - m_lat).abs().mean())
    c2_std = float(gl[:, 1].std())
    align = float((m_lat * (gl[:, 1:2] * c2_lat + gl[:, 2:3] * s2_lat)).sum() / (m_lat.sum() + 1e-6))
    print(f"[DIAG Urban100_RealDeg img_001] l_m_lat={l_m_lat:.4f} c2_std={c2_std:.4f} ori_align={align:.4f}", flush=True)
    assert l_m_lat < 0.14 and c2_std > 0.25 and align > 0.45, f"Distill gate failed: {l_m_lat}, {c2_std}, {align}"


if __name__ == "__main__":
    main()
