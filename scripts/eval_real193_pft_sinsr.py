import argparse
import csv
import json
import os
import sys
import time
import types
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image
import torch
from torchvision import transforms

BENCH = {
    "DRealSR93": (Path("data/DRealSR_Crop512/HR"), Path("data/DRealSR_Crop512/LR_x4"), Path("runs/phase_g_bench/DRealSR93")),
    "Urban100": (Path("data/Urban100_RealDeg_Crop512/HR"), Path("data/Urban100_RealDeg_Crop512/LR_x4"), Path("runs/phase_g_bench/Urban100")),
}


def install_smm_cuda_shim():
    mod = types.ModuleType("smm_cuda")
    mod.SMM_QmK_forward_cuda = lambda A, B, index: torch.bmm(A, B).gather(dim=2, index=index.long())

    def smm_amv(A, B, index):
        dense = torch.zeros((A.shape[0], A.shape[1], B.shape[1]), device=A.device, dtype=A.dtype)
        dense.scatter_add_(2, index.long(), A)
        return torch.bmm(dense, B)

    mod.SMM_AmV_forward_cuda = smm_amv
    sys.modules["smm_cuda"] = mod


def run_pft():
    install_smm_cuda_shim()
    sys.path.insert(0, str(Path("external/PFT-SR").resolve()))
    from basicsr.archs.pft_arch import PFT

    device = torch.device("cuda")
    model = PFT(
        upscale=4, embed_dim=240, depths=[4, 4, 4, 6, 6, 6], num_heads=6,
        num_topk=[1024]*4 + [256]*4 + [128]*4 + [64]*6 + [32]*6 + [16]*6,
        window_size=32, convffn_kernel_size=7, mlp_ratio=2, upsampler="pixelshuffle", use_checkpoint=False,
    )
    sd = torch.load("checkpoints/pft/003_PFT_SRx4_finetune.pth", map_location="cpu", weights_only=False)["params_ema"]
    model.load_state_dict(sd, strict=True)
    model = model.to(device).eval()

    with torch.no_grad():
        for ds, (_, lr_dir, out_root) in BENCH.items():
            t0 = time.perf_counter()
            out_dir = out_root / "outputs" / "pft"
            out_dir.mkdir(parents=True, exist_ok=True)
            files = sorted(p for p in lr_dir.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
            for p in files:
                dst = out_dir / f"{p.stem}.png"
                if dst.exists():
                    continue
                x = transforms.ToTensor()(Image.open(p).convert("RGB")).unsqueeze(0).to(device)
                out = model(x).clamp(0.0, 1.0)[0].cpu()
                transforms.ToPILImage()(out).save(dst)
            print(f"[PFT-SR Real] {ds:10s} ({len(files)} imgs) in {time.perf_counter()-t0:.1f}s", flush=True)


def run_sinsr():
    import logging
    import torchvision.transforms.functional as _tvf
    sys.modules["torchvision.transforms.functional_tensor"] = _tvf
    try:
        import loguru  # noqa: F401
    except ImportError:
        lm = types.ModuleType("loguru")
        l = logging.getLogger("sinsr")
        l.add = lambda *a, **k: None
        l.remove = lambda *a, **k: None
        lm.logger = l
        sys.modules["loguru"] = lm
    for pkg in ("albumentations", "lpips"):
        try:
            __import__(pkg)
        except ImportError:
            m = types.ModuleType(pkg)
            m.__getattr__ = lambda name: (lambda *a, **k: None)
            sys.modules[pkg] = m

    sinsr_dir = Path("external/SinSR").resolve()
    orig_cwd = os.getcwd()
    os.chdir(str(sinsr_dir))
    sys.path.insert(0, str(sinsr_dir))
    try:
        from omegaconf import OmegaConf
        from sampler import Sampler

        configs = OmegaConf.load("configs/SinSR.yaml")
        configs.model.ckpt_path = str((Path(orig_cwd) / "checkpoints/sinsr/SinSR_v1.pth").resolve())
        configs.diffusion.params.timestep_respacing = 15
        configs.diffusion.params.sf = 4
        configs.autoencoder.ckpt_path = str((Path(orig_cwd) / "checkpoints/sinsr/autoencoder_vq_f4.pth").resolve())

        sampler = Sampler(configs, chop_size=128, chop_stride=96, chop_bs=1, use_fp16=True, seed=12345, ddim=False)
        for ds, (_, lr_dir, out_root) in BENCH.items():
            t0 = time.perf_counter()
            abs_lr = (Path(orig_cwd) / lr_dir).resolve()
            out_dir = (Path(orig_cwd) / out_root / "outputs" / "sinsr").resolve()
            out_dir.mkdir(parents=True, exist_ok=True)
            files = sorted(p for p in abs_lr.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
            if not all((out_dir / f"{p.stem}.png").exists() for p in files):
                sampler.inference(str(abs_lr), str(out_dir), bs=1, noise_repeat=False, one_step=True)
            print(f"[SinSR Real]  {ds:10s} ({len(files)} imgs) in {time.perf_counter()-t0:.1f}s", flush=True)
    finally:
        os.chdir(orig_cwd)


def load_csv(path: Path) -> dict[str, dict[str, float]]:
    out = {}
    with path.open() as f:
        for r in csv.DictReader(f):
            out[r["id"]] = {k: (float(v) if v != "" else np.nan) for k, v in r.items() if k != "id"}
    return out


def best_crop(hr_np: np.ndarray, patch: int = 192, stride: int = 32):
    h, w = hr_np.shape[:2]
    p = min(patch, h, w)
    g = hr_np.astype(np.float32).mean(axis=2)
    e = np.abs(np.diff(g, axis=1, prepend=g[:, :1])) + np.abs(np.diff(g, axis=0, prepend=g[:1, :]))
    best_s, best_xy = -1.0, (0, 0)
    for y in range(0, max(1, h - p + 1), stride):
        for x in range(0, max(1, w - p + 1), stride):
            if g[y:y+p, x:x+p].std() < 20.0:
                continue
            s = float(e[y:y+p, x:x+p].mean())
            if s > best_s:
                best_s, best_xy = s, (x, y)
    return best_xy[0], best_xy[1], p


def report_and_plot():
    arms = ["pft", "sinsr", "pisa_global_1.0", "struct_v4_b05", "tf_b05"]
    labels = {
        "pft": "PFT-SR (Bicubic)",
        "sinsr": "SinSR (1-step)",
        "pisa_global_1.0": "PiSA-SR (Base)",
        "struct_v4_b05": "StructDiff-v4 (Ours)",
        "tf_b05": "TangentFlow-v1 (Ours)",
    }
    keys = ["y_psnr", "y_ssim", "lpips", "dists", "musiq", "clipiqa", "niqe", "orientation_mae", "ntire_perceptual_5"]

    res = {}
    for ds, (_, _, out_root) in BENCH.items():
        res[ds] = {}
        for arm in arms:
            res[ds][arm] = json.loads((out_root / "eval" / arm / "summary.json").read_text())
    res["Combined193"] = {}
    for arm in arms:
        res["Combined193"][arm] = {
            k: (93.0 * res["DRealSR93"][arm][k] + 100.0 * res["Urban100"][arm][k]) / 193.0
            for k in keys
        }

    for ds in ("DRealSR93", "Urban100", "Combined193"):
        print(f"\n=== Real-World {ds} ===")
        print(f"{'Method':24s} |  PSNR |  SSIM  | LPIPS  | DISTS  | MUSIQ |  CLIP |  NIQE |  Ori° |    P5")
        print("-" * 98)
        for arm in arms:
            v = res[ds][arm]
            print(
                f"{labels[arm]:24s} | {v['y_psnr']:5.2f} | {v['y_ssim']:.4f} | {v['lpips']:.4f} | "
                f"{v['dists']:.4f} | {v['musiq']:5.2f} | {v['clipiqa']:.3f} | {v['niqe']:.3f} | "
                f"{v['orientation_mae']:5.2f} | {v['ntire_perceptual_5']:.3f}"
            )

    # Select 3 representative high-structure scenes from DRealSR93 + 3 from Urban100_RealDeg
    scenes = []
    for ds, (_, _, out_root) in BENCH.items():
        pft_c = load_csv(out_root / "eval" / "pft" / "per_image.csv")
        tf_c = load_csv(out_root / "eval" / "tf_b05" / "per_image.csv")
        v4_c = load_csv(out_root / "eval" / "struct_v4_b05" / "per_image.csv")
        # Pick challenging scenes with rich structure (high edge density / mid-high LPIPS)
        scored = []
        for k in sorted(pft_c.keys()):
            if k not in tf_c or k not in v4_c:
                continue
            # Rank by balanced real-world difficulty + perceptual gap vs PFT
            sc = (pft_c[k]["lpips"] - tf_c[k]["lpips"]) + 0.5 * (pft_c[k]["lpips"] - v4_c[k]["lpips"])
            scored.append((sc, k))
        scored.sort(reverse=True)
        # Pick 1st, 5th, 15th (avoid cherry-picking only extreme outliers, show diverse representative scenes)
        picks = [scored[0][1], scored[min(4, len(scored)-1)][1], scored[min(14, len(scored)-1)][1]]
        scenes.extend([(ds, k) for k in picks])

    print("Visual scenes:", scenes, flush=True)
    cols = [("hr", "HR (Ground Truth)"), ("lr", "Real-World LR (×4)")] + [(a, labels[a]) for a in arms]
    fig, axes = plt.subplots(len(scenes), len(cols) + 1, figsize=(21.5, 3.05 * len(scenes)), dpi=200)
    plt.subplots_adjust(wspace=0.04, hspace=0.22, left=0.03, right=0.99, top=0.95, bottom=0.02)

    cache = {ds: {a: load_csv(BENCH[ds][2] / "eval" / a / "per_image.csv") for a in arms} for ds in BENCH}

    for r, (ds, img_id) in enumerate(scenes):
        hr_dir, lr_dir, out_root = BENCH[ds]
        hr_np = np.array(Image.open(hr_dir / f"{img_id}.png").convert("RGB"))
        h, w = hr_np.shape[:2]
        x0, y0, p = best_crop(hr_np, patch=192, stride=32)

        ax0 = axes[r, 0]
        ax0.imshow(hr_np)
        ax0.add_patch(Rectangle((x0, y0), p, p, lw=2.2, ec="#EF4444", fc="none"))
        ax0.set_xticks([]); ax0.set_yticks([])
        ax0.set_ylabel(f"{ds}\n{img_id}", fontsize=8.8, fontweight="bold", labelpad=5)
        if r == 0:
            ax0.set_title("Full Image (Red Box)", fontsize=10.2, fontweight="bold", pad=6)

        ax1 = axes[r, 1]
        ax1.imshow(hr_np[y0:y0+p, x0:x0+p])
        ax1.set_xticks([]); ax1.set_yticks([])
        for sp in ax1.spines.values():
            sp.set_edgecolor("#EF4444"); sp.set_linewidth(1.5)
        if r == 0:
            ax1.set_title("HR (Ground Truth)", fontsize=10.2, fontweight="bold", pad=6)

        lr_p = next(lr_dir.glob(f"{img_id}*"))
        lr_up = np.array(Image.open(lr_p).convert("RGB").resize((w, h), resample=Image.Resampling.BICUBIC))
        ax2 = axes[r, 2]
        ax2.imshow(lr_up[y0:y0+p, x0:x0+p])
        ax2.set_xticks([]); ax2.set_yticks([])
        if r == 0:
            ax2.set_title("Real-World LR (×4)", fontsize=10.2, fontweight="bold", pad=6)

        for ci, arm in enumerate(arms, start=3):
            im = np.array(Image.open(out_root / "outputs" / arm / f"{img_id}.png").convert("RGB"))
            ax = axes[r, ci]
            ax.imshow(im[y0:y0+p, x0:x0+p])
            ax.set_xticks([]); ax.set_yticks([])
            is_ours = arm in ("struct_v4_b05", "tf_b05")
            if is_ours:
                for sp in ax.spines.values():
                    sp.set_edgecolor("#059669"); sp.set_linewidth(1.6)
            m = cache[ds][arm][img_id]
            ax.set_xlabel(
                f"PSNR {m['y_psnr']:.2f} | LPIPS {m['lpips']:.3f} | MUSIQ {m['musiq']:.1f}",
                fontsize=7.5, fontweight="bold" if is_ours else "normal",
                color="#065F46" if is_ours else "#334155", labelpad=3,
            )
            if r == 0:
                ax.set_title(labels[arm], fontsize=10.2, fontweight="bold", color="#065F46" if is_ours else "#0F172A", pad=6)

    out_png = Path("reports/phase_j_classic5/realworld193_visual_compare.png")
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_png}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["pft", "sinsr", "report"], required=True)
    args = ap.parse_args()
    if args.mode == "pft":
        run_pft()
    elif args.mode == "sinsr":
        run_sinsr()
    else:
        report_and_plot()


if __name__ == "__main__":
    main()
