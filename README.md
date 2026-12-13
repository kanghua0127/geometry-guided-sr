# Structure-Guided One-Step Diffusion for Real-World ×4 Super-Resolution

Course project (COMPSCI 302 — *Image Super-Resolution ×4: Fidelity vs. Perceptual Quality*).

We keep the one-step diffusion SR model **PiSA-SR** (CVPR'25, SD-2.1-base) **frozen** and add small, zero-initialised plug-ins
that tell the network *where the edges are and which way they run*, so that thin structures (building lines, text strokes)
are continued instead of being "hallucinated" into broken or bent lines.

| Model | Trainable params | Idea | Strongest on |
| :-- | :--: | :-- | :-- |
| **StructDiff-v4** (Route A) | 23.6 M | 9-stage SFT pyramid + 16 rank-96 cross-attention adapters that re-use PiSA-SR's idle empty-prompt `attn2` layers with HR-distilled DINOv2 tokens | perceptual / composite metrics |
| **TangentFlow-v1** (Route B) | 1.09 M | parameter-free 3-step coherent-tensor propagation + tangent-continuation blocks (UNet **and** VAE decoder) + directional non-local blocks | fidelity and orientation accuracy |

Both share a **Stage-1 structure prior** (`StructPriorPredictorV2`) that looks at the two PiSA-SR drafts (pixel branch vs. semantic branch) plus a frozen DINOv2-small and predicts HR-level edge orientation, a structure mask and a spatial soft gate.
A single inference-time scalar **β∈[0,1]** scales every injected residual (β=0 → exactly PiSA-SR). All results below use **β=0.5**.

Architecture figures: [`docs/figures/`](docs/figures). Full write-up: [`docs/research_report.md`](docs/research_report.md).

---

## 1. Repository layout

```
src/ggsr/              library code
  models/              struct_prior_net.py (Stage 1) · struct_diff_v3.py (Route A, used for v3/v4) ·
                       tangent_flow_sr.py (Route B, TF-v1) · pisa_geo_rectifier.py (NoGeo baseline)
  data/                real_degradation.py (online Real-ESRGAN-style degradation) · paired_sr.py
  losses/ metrics/ geometry/ utils/
scripts/               train_*.py · eval_*.py · data / weight preparation
tests/                 unit tests (CPU)
runs/                  released small weights (Stage-1 prior, TangentFlow-v1) + gate configs
checkpoints/pisa-sr/lora   PiSA-SR LoRA adapters (16 MB each)
data/                  Real-ISR benchmarks (Combined-193) and classic Set5/Set14/B100, already prepared
third_party/SwinIR     only the official PSNR/SSIM utilities (Apache-2.0)
docs/                  report, figures, result tables
```

## 2. Environment

Tested on Ubuntu, Python 3.10, CUDA 12.1, one RTX 3090 (24 GB). Measured peak VRAM at inference (512×512 output): 4.3–4.5 GB.

```bash
conda create -n ggsr python=3.10 -y && conda activate ggsr
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
pip install -e .
pytest -q tests          # optional sanity check (CPU)
```

## 3. Weights

Third-party weights are **not** stored in the repository. One script downloads SD-2.1-base, DINOv2-small and builds the merged PiSA-SR UNets from the LoRA files shipped in `checkpoints/pisa-sr/lora`:

```bash
bash scripts/download_weights.sh
# behind the GFW:  HF_ENDPOINT=https://hf-mirror.com bash scripts/download_weights.sh
```

Result: `checkpoints/{sd21-base,dinov2-small,pisa-sr/{unet_pix,unet_full}}`.

Our own weights:

| File | Size | Where |
| :-- | :--: | :-- |
| `runs/phase_f_stage1/struct_prior_v2/last.pth` (Stage 1) | 90 MB | in the repo |
| `runs/phase_i_tangent/tangent_flow_sr/last.pth` (TangentFlow-v1) | 17 MB | in the repo |
| `runs/phase_d_rect/pisa_rect_v2_nogeo/last.pth` (NoGeo baseline) | 9.5 MB | in the repo |
| `runs/phase_f_stage2/struct_diff_v4/last.pth` (StructDiff-v4) | 361 MB | **GitHub Release** `v1.0` (`struct_diff_v4_last.pth`, too large for git) — save to that path |

## 4. Data

Everything needed to **test** is already in `data/` (no download):

| Folder | Content |
| :-- | :-- |
| `data/DRealSR_Crop512/{HR,LR_x4}` | 93 real-camera 512×512 crops of DRealSR |
| `data/Urban100_RealDeg_Crop512/{HR,LR_x4}` | 100 Urban100 images with our synthetic real-world degradation (seed 2026) |
| `data/DIV2K_Val24_Crop512/{HR,LR_x4}` | 24 DIV2K-valid crops (model selection only) |
| `data/classic_sr/{Set5,Set14,B100}/{HR,LR_x4}` | classic bicubic ×4 sets |

*Combined-193 = DRealSR93 + Urban100_RealDeg (100).* Urban100 and Manga109 (classic, bicubic) are not redistributed; get them from the
[SwinIR test-set folder](https://drive.google.com/drive/folders/1B3DJGQKB6eNdwuQIhdskA64qUuVKLZ9u) and place them as `data/classic_sr/<name>/{HR,LR_x4}` (file names are matched by stem, an `x4` suffix on LR files is allowed).
`scripts/prepare_realdeg_benchmarks.py` regenerates `Urban100_RealDeg` from `data/Urban100/HR` with the same seed.

**Training data** (not in the repo): the 800 DIV2K training images.

```bash
mkdir -p data/DIV2K_full && cd data/DIV2K_full
wget http://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_train_HR.zip && unzip DIV2K_train_HR.zip   # -> DIV2K_train_HR/
cd ../..
```

LR images are **not** pre-generated: `ggsr/data/real_degradation.py` degrades random 384×384 HR patches on the fly
(Real-ESRGAN-style second-order degradation: Gaussian blur → random down-scaling → Gaussian/Poisson noise → JPEG, the whole chain repeated with probability 0.5, ending at the ×4 LR size), so no data-processing step is needed before training.

## 5. Testing / reproducing the tables

All commands are run from the repo root. Our models run at β=0.5.

**a) Our models on Combined-193**

```bash
python scripts/eval_tangent_flow_sr.py --mode test_full --arms tf_b05          # TangentFlow-v1 -> runs/phase_g_bench/{DRealSR93,Urban100}/outputs/tf_b05
python scripts/eval_full_benchmarks.py --mode infer_full                       # PiSA-SR, StructDiff-v3/v4, NoGeo -> same folder
```

**b) Baselines (SinSR, PFT-SR)** — third-party code goes into `external/`:

```bash
git clone https://github.com/LabShuHangGU/PFT-SR external/PFT-SR    # weights 003_PFT_SRx4_finetune.pth -> checkpoints/pft/
git clone https://github.com/wyf0912/SinSR      external/SinSR        # weights SinSR_v1.pth, autoencoder_vq_f4.pth -> checkpoints/sinsr/
python scripts/eval_real193_pft_sinsr.py --mode sinsr
python scripts/eval_real193_pft_sinsr.py --mode pft
```
(Follow each project's README for its own dependencies; we ran them with the same environment plus a small compatibility shim documented at the top of those scripts.)

**c) Metrics.** Each method folder `runs/phase_g_bench/<bench>/outputs/<method>` is scored with LPIPS, DISTS, MUSIQ, CLIPIQA, NIQE (pyiqa), Y-channel PSNR/SSIM (border 4, official SwinIR code), orientation error and the NTIRE perceptual score P5:

```bash
for m in sinsr pisa_global_1.0 nogeo_b05 struct_v4_b05 tf_b05; do
  python scripts/eval_saved_sr_dir.py --name $m \
     --hr-dir data/DRealSR_Crop512/HR --lr-dir data/DRealSR_Crop512/LR_x4 --out-dir runs/phase_g_bench/DRealSR93
  python scripts/eval_saved_sr_dir.py --name $m \
     --hr-dir data/Urban100_RealDeg_Crop512/HR --lr-dir data/Urban100_RealDeg_Crop512/LR_x4 --out-dir runs/phase_g_bench/Urban100
done
python scripts/eval_full_benchmarks.py --mode report_full      # tables + paired statistics
```

**d) Classic bicubic ×4 (Set5/Set14/B100/Urban100/Manga109)**

```bash
python scripts/eval_classic5_ours.py --which all     # PiSA-SR, StructDiff-v4, TangentFlow-v1
python scripts/eval_classic5_sota.py --which all     # PFT-SR, SinSR
python scripts/summarize_classic5.py
```

**e) Quick single-image demo / timing** — see `scripts/eval_classic5_ours.py::run_tf1` for the three-line inference recipe
(`extract_base` → `forward_from_base(base, x_up, gamma=1.0, beta=0.5)`).

### Main results (Combined-193, β=0.5, RTX 3090)

| Method | Y-PSNR↑ | Y-SSIM↑ | LPIPS↓ | DISTS↓ | MUSIQ↑ | CLIPIQA↑ | NIQE↓ | Ori°↓ | P5↑ |
| :-- | :--: | :--: | :--: | :--: | :--: | :--: | :--: | :--: | :--: |
| SinSR (CVPR'24) | 24.65 | 0.6388 | 0.3403 | 0.2391 | 61.26 | 0.637 | 6.392 | 19.86 | 3.031 |
| PiSA-SR (CVPR'25) | 24.60 | 0.6686 | 0.2712 | 0.2040 | **68.86** | 0.680 | 5.854 | 15.88 | 3.308 |
| NoGeo baseline (see note) | 25.11 | 0.6779 | 0.2647 | 0.2016 | 67.32 | 0.659 | 6.028 | 15.94 | 3.263 |
| **StructDiff-v4** (+23.6 M) | 24.81 | 0.6631 | 0.2643 | **0.2014** | 68.51 | **0.693** | **5.806** | 15.84 | **3.332** |
| **TangentFlow-v1** (+1.09 M) | **25.16** | **0.6781** | **0.2554** | 0.2048 | 66.62 | 0.645 | 5.882 | **15.67** | 3.262 |

Both of our models beat SinSR on all 9 metrics. The two models are complementary rather than one dominating: TangentFlow-v1 is best on fidelity/orientation, StructDiff-v4 on perceptual metrics, and PiSA-SR keeps the best MUSIQ.
The per-dataset tables, the classic-bicubic comparison and the efficiency benchmark are in [`docs/research_report.md`](docs/research_report.md).

> **Note on the NoGeo baseline.** `NoGeo` is the earlier `GeoLatentRectifier` (FiLM latent rectifier in `pisa_geo_rectifier.py`) trained with `--no-geo` (800 steps, no geometric loss or geometric input). It is *not* a copy of Routes A/B with the geometry removed, so it is only a rough control: it shows that a plain fine-tuned adapter gains PSNR but not perceptual quality / structure, but it does **not** isolate the effect of the geometry modules. A matched ablation (same architecture and schedule, geometry inputs removed) is future work.
>
> **Other limitations.** Trained on DIV2K only (800 images); inference is ≈0.40 s per 512×512 image (PiSA-SR alone: 0.12 s) because Stage 1 runs both PiSA-SR drafts; DRealSR93 is a crop subset and Urban100_RealDeg uses synthetic degradation.

## 6. Training from scratch

Stage-1 prior (≈5 k steps) → Stage-2 injector. Each script writes `runs/<phase>/<name>/{last.pth,config.json}`; add `--resume <ckpt>` to continue.

```bash
# Stage 1: structure prior (shared by both routes), 5000 steps, patch 256, bs 4, lr 3e-4
python scripts/train_struct_prior.py --name struct_prior_v2

# Route B: TangentFlow-v1 (2400 steps: 1400 UNet-only + 1000 joint with VAE decoder blocks, lr 3e-4)
python scripts/train_tangent_flow_sr.py --name tangent_flow_sr

# Route A: StructDiff-v4 = v3 (4000 steps) then v4 fine-tune (1500 steps, lr 1e-4)
python scripts/train_struct_diff_v3.py --name struct_diff_v3
python scripts/train_struct_diff_v4.py --name struct_diff_v4 --init-ckpt runs/phase_f_stage2/struct_diff_v3/last.pth

# NoGeo baseline
python scripts/train_pisa_geo_rectifier.py --name pisa_rect_v2_nogeo --no-geo --w-geo 0.0
```

Common settings: PiSA-SR, SD-VAE and DINOv2 frozen; AdamW; EMA of the trainable weights (used at test time); loss = structure-weighted L1 + LPIPS + geometry terms (multi-scale orientation, signed gradient, high-frequency RMS/FFT) + background-preservation regulariser; TangentFlow-v1 samples β during training (mostly 1.0 and 0.65, sometimes UNet-only / VAE-only); StructDiff-v4 trains at β=1.0; both are evaluated at β=0.5. The exact weights of every loss term are the argparse defaults of each script and are stored in each run's `config.json`.
`runs/phase_f_stage2/gate_cfg_selected.json` and `runs/phase_i_tangent/tangent_flow_sr/gate_cfg.json` hold the soft-gate configuration used at training and test time.
Training was done on a single RTX 3090 with bf16 base weights and gradient checkpointing.

## 7. Acknowledgements and licences

Built on [PiSA-SR](https://github.com/csslc/PiSA-SR), [Stable Diffusion 2.1](https://huggingface.co/stabilityai/stable-diffusion-2-1-base), [DINOv2](https://github.com/facebookresearch/dinov2), [SwinIR](https://github.com/JingyunLiang/SwinIR) (metric utilities, Apache-2.0), and compares against [SinSR](https://github.com/wyf0912/SinSR) and [PFT-SR](https://github.com/LabShuHangGU/PFT-SR). Datasets: DIV2K, DRealSR, Urban100, Set5/Set14/B100 — please follow their original licences. The PiSA-SR LoRA files in `checkpoints/pisa-sr/lora` are redistributed unchanged from the official release.
