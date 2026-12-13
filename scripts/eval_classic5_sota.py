import argparse
import os
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from torchvision import transforms

DATASETS = ("Set5", "Set14", "B100", "Urban100", "Manga109")


def install_smm_cuda_shim():
    """Exact vectorized cuBLAS-backed PyTorch shim for PFT-SR's smm_cuda ops."""
    mod = types.ModuleType("smm_cuda")

    def smm_qmk_forward(A: torch.Tensor, B: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
        # A: [B, N, C], B: [B, C, M], index: [B, N, K] -> [B, N, K]
        return torch.bmm(A, B).gather(dim=2, index=index.long())

    def smm_amv_forward(A: torch.Tensor, B: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
        # A: [B, M, K], B: [B, N, C], index: [B, M, K] -> [B, M, C]
        dense = torch.zeros((A.shape[0], A.shape[1], B.shape[1]), device=A.device, dtype=A.dtype)
        dense.scatter_add_(2, index.long(), A)
        return torch.bmm(dense, B)

    mod.SMM_QmK_forward_cuda = smm_qmk_forward
    mod.SMM_AmV_forward_cuda = smm_amv_forward
    sys.modules["smm_cuda"] = mod


def pft_tile_forward(model, x: torch.Tensor, scale: int = 4, tile: int = 192, overlap: int = 32) -> torch.Tensor:
    _, _, h, w = x.shape
    if max(h, w) <= tile:
        return model(x).clamp(0.0, 1.0)

    stride = tile - overlap
    ys = list(range(0, max(1, h - tile + 1), stride))
    if ys[-1] + tile < h:
        ys.append(max(0, h - tile))
    xs = list(range(0, max(1, w - tile + 1), stride))
    if xs[-1] + tile < w:
        xs.append(max(0, w - tile))

    oh, ow = h * scale, w * scale
    acc = torch.zeros((1, 3, oh, ow), device=x.device, dtype=torch.float32)
    wgt = torch.zeros((1, 1, oh, ow), device=x.device, dtype=torch.float32)

    for y0 in ys:
        y1 = min(h, y0 + tile)
        for x0 in xs:
            x1 = min(w, x0 + tile)
            patch = x[:, :, y0:y1, x0:x1]
            out_p = model(patch).float().clamp(0.0, 1.0)
            ph, pw = out_p.shape[-2:]
            wy = torch.ones((ph,), device=x.device, dtype=torch.float32)
            wx = torch.ones((pw,), device=x.device, dtype=torch.float32)
            ry = min((overlap * scale) // 2, ph // 4)
            rx = min((overlap * scale) // 2, pw // 4)
            if ry > 0:
                r = torch.linspace(0.1, 1.0, ry, device=x.device)
                if y0 > 0:
                    wy[:ry] = r
                if y1 < h:
                    wy[-ry:] = r.flip(0)
            if rx > 0:
                r = torch.linspace(0.1, 1.0, rx, device=x.device)
                if x0 > 0:
                    wx[:rx] = r
                if x1 < w:
                    wx[-rx:] = r.flip(0)
            w2d = (wy[:, None] * wx[None, :])[None, None]
            acc[:, :, y0 * scale : y1 * scale, x0 * scale : x1 * scale] += out_p * w2d
            wgt[:, :, y0 * scale : y1 * scale, x0 * scale : x1 * scale] += w2d

    return (acc / wgt.clamp_min(1e-6)).clamp(0.0, 1.0)


def run_pft(datasets: list[str], data_root: Path, out_root: Path, skip_existing: bool):
    install_smm_cuda_shim()
    pft_dir = Path("external/PFT-SR").resolve()
    sys.path.insert(0, str(pft_dir))
    from basicsr.archs.pft_arch import PFT

    device = torch.device("cuda")
    model = PFT(
        upscale=4,
        embed_dim=240,
        depths=[4, 4, 4, 6, 6, 6],
        num_heads=6,
        num_topk=[
            1024, 1024, 1024, 1024,
            256, 256, 256, 256,
            128, 128, 128, 128,
            64, 64, 64, 64, 64, 64,
            32, 32, 32, 32, 32, 32,
            16, 16, 16, 16, 16, 16,
        ],
        window_size=32,
        convffn_kernel_size=7,
        mlp_ratio=2,
        upsampler="pixelshuffle",
        use_checkpoint=False,
    )
    sd = torch.load("checkpoints/pft/003_PFT_SRx4_finetune.pth", map_location="cpu")["params_ema"]
    model.load_state_dict(sd, strict=True)
    model = model.to(device).eval()

    with torch.no_grad():
        for ds in datasets:
            t0 = time.perf_counter()
            lr_dir = data_root / ds / "LR_x4"
            out_dir = out_root / ds / "outputs" / "pft"
            out_dir.mkdir(parents=True, exist_ok=True)
            files = sorted(p for p in lr_dir.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
            for p in files:
                dst = out_dir / f"{p.stem}.png"
                if skip_existing and dst.exists():
                    continue
                im = Image.open(p).convert("RGB")
                x = transforms.ToTensor()(im).unsqueeze(0).to(device)
                out = pft_tile_forward(model, x, scale=4, tile=192, overlap=32)[0].cpu()
                transforms.ToPILImage()(out).save(dst)
            print(f"[PFT-SR] {ds:10s} ({len(files)} imgs) in {time.perf_counter() - t0:.1f}s", flush=True)


def run_sinsr(datasets: list[str], data_root: Path, out_root: Path, skip_existing: bool):
    # Lightweight stub if loguru is not installed
    try:
        import loguru  # noqa: F401
    except ImportError:
        import logging
        log_mod = types.ModuleType("loguru")
        _l = logging.getLogger("sinsr")
        _l.add = lambda *a, **k: None
        _l.remove = lambda *a, **k: None
        log_mod.logger = _l
        sys.modules["loguru"] = log_mod

    for pkg in ("albumentations", "lpips"):
        try:
            __import__(pkg)
        except ImportError:
            m = types.ModuleType(pkg)
            m.__getattr__ = lambda name: (lambda *a, **k: None)
            sys.modules[pkg] = m

    import torchvision.transforms.functional as _tvf
    sys.modules["torchvision.transforms.functional_tensor"] = _tvf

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

        sampler = Sampler(
            configs,
            chop_size=128,
            chop_stride=96,
            chop_bs=1,
            use_fp16=True,
            seed=12345,
            ddim=False,
        )

        for ds in datasets:
            t0 = time.perf_counter()
            lr_dir = (Path(orig_cwd) / data_root / ds / "LR_x4").resolve()
            out_dir = (Path(orig_cwd) / out_root / ds / "outputs" / "sinsr").resolve()
            out_dir.mkdir(parents=True, exist_ok=True)
            files = sorted(p for p in lr_dir.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
            if skip_existing and all((out_dir / f"{p.stem}.png").exists() for p in files):
                print(f"[SinSR]  {ds:10s} ({len(files)} imgs) skipped (exists)", flush=True)
                continue
            sampler.inference(str(lr_dir), str(out_dir), bs=1, noise_repeat=False, one_step=True)
            print(f"[SinSR]  {ds:10s} ({len(files)} imgs) in {time.perf_counter() - t0:.1f}s", flush=True)
    finally:
        os.chdir(orig_cwd)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--which", choices=["pft", "sinsr", "all"], default="all")
    p.add_argument("--datasets", nargs="+", default=list(DATASETS))
    p.add_argument("--data-root", default="data/classic_sr")
    p.add_argument("--out-root", default="runs/phase_j_classic5")
    p.add_argument("--skip-existing", action="store_true", default=True)
    args = p.parse_args()

    data_root = Path(args.data_root)
    out_root = Path(args.out_root)
    if args.which in ("pft", "all"):
        run_pft(args.datasets, data_root, out_root, args.skip_existing)
    if args.which in ("sinsr", "all"):
        run_sinsr(args.datasets, data_root, out_root, args.skip_existing)


if __name__ == "__main__":
    main()
