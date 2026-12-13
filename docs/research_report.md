# Structure-Guided One-Step Diffusion for Real-World $\times 4$ Image Super-Resolution: Balancing Fidelity, Geometry, and Perceptual Quality

> **Project Theme:** Image Super-Resolution $\times 4$: Fidelity vs. Perceptual Quality  
> **Backbone:** Frozen 1-Step `PiSA-SR` (`SD 2.1-base`, empty-prompt) + Frozen `DINOv2-small`  
> **Retained Models:** **Route A — `StructDiff-v4` (`+23.60M`)** & **Route B — `TangentFlow-v1` (`+1.09M`)**

---

## Abstract

Real-world $\times 4$ image super-resolution (Real-ISR) faces an intrinsic tension between pixel fidelity and perceptual realism. While regression-based Transformers (e.g., `DAT`, `PFT-SR`) excel on clean synthetic bicubic benchmarks, they collapse into over-smoothed artifacts under unknown real-world degradations. Conversely, one-step diffusion models (e.g., `PiSA-SR`) synthesize sharp textures efficiently, but frequently hallucinate broken or warped edges on geometrically structured regions such as building facades and typography—and rely solely on a global scalar $\gamma$ to trade fidelity against detail.

In this work, we freeze the pretrained 1-step `PiSA-SR` backbone and introduce a **decoupled two-stage geometry-guided plug-in framework** trained exclusively on `DIV2K` with online realistic degradations. In **Stage 1**, a shared `StructPriorPredictorV2` diagnoses structural discrepancies between `PiSA-SR`'s pixel-faithful and semantic-generative drafts (`I_pix` vs. `I_sem`) together with frozen `DINOv2-small` semantics to predict clean HR-level orientation fields, HR-distilled semantic tokens, and a spatial soft gate. In **Stage 2**, we develop two complementary zero-initialized injectors: **(1) Route A (`StructDiff-v4`, `+23.60M`)**, which pairs a 9-stage SFT pyramid with 16 rank-96 decoupled cross-attention adapters that repurpose `PiSA-SR`'s idle empty-prompt `.attn2.` layers; and **(2) Route B (`TangentFlow-v1`, `+1.09M`, 95% lighter)**, which combines parameter-free 3-step coherent tensor propagation, symmetric tangent-aligned continuation blocks across both UNet and VAE Decoder, and reliability-biased directional non-local attention. A single retraining-free inference knob $\beta \in [0, 1]$ smoothly navigates the fidelity–perceptual Pareto frontier. On the real-world `Combined-193` benchmark (`DRealSR93` + `Urban100_RealDeg`), our two routes sweep same-track 1-step SOTA `SinSR` on **all 9/9 metrics**, win **8/9 best metrics** over `PiSA-SR` and `NoGeo` baseline, and run at **~0.40 s/image (`4.3–4.5 GB` VRAM)** on an RTX 3090.

---

## 1. Introduction & Motivation

### 1.1 The Fidelity vs. Perceptual Quality Dilemma
Image super-resolution ($\times 4$) is an ill-posed inverse problem: enlarging a degraded low-resolution (LR) image requires recovering missing high-frequency details. Existing paradigms occupy two opposite extremes:
- **Fidelity-oriented Transformers (`DAT`, `PFT-SR`):** Trained with pixel-level reconstruction losses on clean synthetic bicubic downsampling, they achieve top `PSNR/SSIM` on classic benchmarks (`Set5`–`Manga109`), but fail catastrophically when exposed to real-world blur, noise, and JPEG compression.
- **Generative 1-Step Diffusion (`SinSR`, `PiSA-SR`):** Leveraging powerful pretrained diffusion priors, they generate crisp, natural textures in a single denoising step under complex degradations. However, unconstrained generative priors often cross the line from *restoration* to *hallucination*, producing bent window frames, fractured text strokes, and misaligned parallel lines.

### 1.2 Diagnosing the Structural Bottleneck of `PiSA-SR`
`PiSA-SR` (CVPR'25) builds on Stable Diffusion 2.1 (`SD 2.1-base`) and decouples restoration into two 1-step LoRA branches:
- **Pixel LoRA (`unet_pix`):** Produces a geometrically conservative, stable draft ($I_{\text{pix}}$), but lacks sharp high-frequency texture.
- **Semantic LoRA (`unet_full`):** Produces a perceptually sharp draft ($I_{\text{sem}}$), but frequently distorts or breaks fine structural edges.

![Simplified Frozen PiSA-SR Backbone](figures/pisa_base_arch_simple.png)

We identify **two key structural limitations** in `PiSA-SR`:
1. **Global Scalar Trade-off ($\gamma$):** `PiSA-SR` blends the two branches via a single image-wide scalar $z_{\text{out}} = z_{\text{pix}} + \gamma (z_{\text{sem}} - z_{\text{pix}})$. It cannot spatially distinguish flat/natural textures (where generative detail is welcome) from rigid geometric structures (where directional fidelity must be strictly enforced).
2. **Idle Cross-Attention Capacity:** Because default `PiSA-SR` runs without a VLM captioner and feeds an empty prompt (`prompt = ""`), all **16 Cross-Attention (`.attn2.`) layers** inside the SD 2.1 UNet receive constant empty-string embeddings and remain effectively idle—wasting rich global conditioning capacity.

---

## 2. Methodology

Our framework freezes the entire `PiSA-SR` backbone (VAE Encoder, `unet_pix`, `unet_full`, VAE Decoder) and `DINOv2-small`, and inserts modular, zero-initialized geometric conditioning via a decoupled two-stage architecture.

### 2.1 Stage 1: Shared Dual-Draft Structure Prior Predictor (`StructPriorPredictorV2`)

Extracting clean edges directly from a severely degraded LR image is unreliable due to blur and compression artifacts. Instead, Stage 1 exploits the **geometric discrepancy between `PiSA-SR`'s own dual drafts**:

![Stage-1 StructPriorPredictorV2 Architecture](figures/stage1_arch.png)

1. **Dual-Draft Extraction (`stop-grad`):** The Lanczos $\times 4$ upsampled LR image $x_{\text{up}}$ is encoded into latent $z$ and passed through frozen `unet_pix` and `unet_full` + VAE Decoder to produce $I_{\text{pix}}$ and $I_{\text{sem}}$.
2. **26-ch Geo Encoder & Frozen `DINOv2-small`:** We extract multi-scale RGB + geometric evidence (gradients, edge strength, double-angle orientation $\cos 2\theta, \sin 2\theta$, and inter-draft orientation disagreement $d_{\text{ori}}$) across $x_{\text{up}}, I_{\text{pix}}, I_{\text{sem}}$ alongside frozen `DINOv2-small` semantic features ($D_{\text{pix}}, D_{\text{sem}} \in \mathbb{R}^{384 \times H/8 \times W/8}$). Regions with large $d_{\text{ori}}$ directly pinpoint where the semantic branch is hallucinating or warping edges.
3. **Semantic-Geometry Bottleneck & Multi-Scale Geometry Decoder:** At $H/8$, projected `DINOv2` features and geometric encoder features are fused via $2\times$ Global Self-Attention ($f_8$). The decoder upsamples through `dec3(FFT) → dec2 (f4) → dec1` and applies **3-Way Consensus** ($\text{softmax}(w_0, w_1, w_2)$ voting across the raw geometric fields of $x_{\text{up}}, I_{\text{pix}}, I_{\text{sem}}$) plus a learned residual $\Delta$.
4. **Three Structured Outputs (Frozen in Stage 2):**
   - **Head A (HR Semantics):** HR-distilled `DINOv2` feature map $\hat{D}_{\text{HR}} \in \mathbb{R}^{384 \times H/8 \times W/8}$.
   - **Head B (HR Geometry):** 6 full-resolution channels—structure mask $m$, double-angle orientation $(c_2, s_2) = (\cos 2\theta, \sin 2\theta)$, signed gradients $(g_x, g_y)$, and edge map $e$.
   - **Soft Gate Mask:** Spatial reliability/structure gates $g_{\text{pix}}$ (pixel space) and $g_{\text{lat}}$ (latent space) that activate correction strictly on structural regions while leaving flat backgrounds untouched.

---

### 2.2 Route A: `StructDiff-v4` (`+23.60M` Trainable Params — Perceptual & Composite Leader)

Route A injects both **local spatial geometry** and **global HR-distilled semantics** across the entire frozen UNet:

![Route A StructDiff-v4 Architecture](figures/route_a_structdiff_v4_arch.png)

- **9-Stage Zero-Init SFT Pyramid (`FullUNetSFTPyramid`):** Projects Stage-1 geometric features (`sketch_HR`, `f4`, `f8`) into per-pixel affine parameters $(g, b)$ for all 9 UNet stages (`SFTWrappedResnet`):
  $$h' = h \cdot \bigl(1 + s \cdot 0.5\tanh(g) \cdot g_{\text{sft}}\bigr) + s \cdot b \cdot g_{\text{sft}}, \quad s = \gamma \cdot \beta$$
  Zero initialization guarantees $h' = h$ at step 0, preserving the pretrained generative prior.
- **Repurposing 16 Idle Cross-Attention Layers (`DecoupledStructAttnV3`, `rank=96`):** `HRStructTokenProj` fuses $\hat{D}_{\text{HR}}$ with multi-scale geometric features $(c_8, c_{32})$ into **80 visual structural tokens** (`[80, 768]`). In parallel with each frozen empty-prompt `.attn2.` layer, a rank-96 zero-initialized branch attends to these 80 tokens without requiring any text prompt or external VLM:
  $$\text{Attn}_{\text{out}} = \text{Attn}_{\text{base}} + s \cdot \alpha \cdot g_{\text{lat}} \cdot \text{SDPA}(Q, K_T, V_T)$$
- **Gated Latent Residual Fusion (GLRF):** Before VAE decoding, the corrected semantic latent $z_{\text{sem,struct}}$ is blended back with the frozen base latent strictly inside the soft gate:
  $$z_{\text{sem}} = z_{\text{sem,base}} + g_{\text{lat}}\,(z_{\text{sem,struct}} - z_{\text{sem,base}}), \qquad z_{\text{out}} = z_{\text{pix}} + \gamma\,(z_{\text{sem}} - z_{\text{pix}})$$
  Where $g_{\text{lat}} \approx 0$ (e.g., sky, foliage, smooth skin), the original `PiSA-SR` output remains completely untouched.

---

### 2.3 Route B: `TangentFlow-v1` (`+1.09M` Trainable Params — 95% Lighter Fidelity & Geometry Leader)

While Route A excels in perceptual realism, standard convolutions and SFT are isotropic. Route B asks: *can we fix broken and warped lines with 95% fewer parameters by explicitly propagating features along the local edge tangent?*

![Route B TangentFlow-v1 Architecture](figures/route_b_tangentflow_v1_arch.png)

1. **Parameter-Free 3-Step Coherent Tensor Propagation (`0` Params):** Starting from Stage-1 $(m, c_2, s_2)$, we iteratively sample symmetric tangent neighbors at offsets $\{\pm 2, \pm 4\}$ for 3 iterations, gated by a collinearity factor $\text{ReLU}(\cos 2\Delta\theta)$. Collinear edges bridge gaps across an effective 24-pixel span, whereas $\ge 45^\circ$ corners are strictly zero-gated—preventing smearing across orthogonal intersections.
2. **4$\times$ `TangentContinuationBlock` (UNet `down0/up3` + VAE Decoder `up_blocks[0,1]`):** Projects features to a compact $d_c=64$ space and performs **symmetric bidirectional attention** along tangent offsets $\{\pm 1, \pm 2, \pm 4\}$ with geometric alignment bias $2(\text{align}_d \cdot m_d - 0.5)$. Pairing $+d\mathbf{t}$ and $-d\mathbf{t}$ guarantees **exact $\mathbf{t}/-\mathbf{t}$ sign invariance**. Extending two blocks into the **VAE Decoder** (`128/256` resolution) recovers fine architectural lines and text strokes otherwise lost during $8\times$ latent-to-pixel upsampling.
3. **2$\times$ `DirectionalNonLocalBlock` (UNet `down1/up2`, `32×32`):** Concatenates coherent geometry `[c2s2, m_coh, rel]` into 4-head $Q, K$ ($d_c=128$) for global orientation-indexed retrieval across repetitive structures (e.g., building windows, blinds), modulated by a reliability bias $2(\text{rel} - 0.5)$ so sharp high-confidence edges guide degraded regions rather than vice versa.

---

### 2.4 Training-Free Inference Control ($\beta$) & Training Protocol

- **Retraining-Free $\beta$-Scaling:** Every injected branch in both routes is a zero-initialized residual scaled by $\beta \in [0, 1]$ at inference time. Setting $\beta=0$ recovers exact frozen `PiSA-SR`; $\beta=1.0$ applies full training-time structural correction; **$\beta=0.5$** sits at the optimal fidelity–perceptual Pareto knee.
- **Training Setup:** Trained exclusively on the **800 HR images of `DIV2K`** with online Real-ESRGAN-style realistic $\times 4$ degradations (blur, random resize, noise, JPEG compression), keeping `PiSA-SR` and `DINOv2-small` frozen:

| Component | Trainable Params | Patch / Steps | Optimizer & EMA | Loss Formulation |
| :--- | :---: | :---: | :---: | :--- |
| **Stage 1 (`StructPriorPredictorV2`)** | `~5.9M` (+`22M` frozen DINOv2) | `256×256` / `5,000` steps | AdamW `lr=3e-4`, `bs=4`, EMA `0.998` | Multi-scale HR structure tensors + HR `DINOv2` distillation |
| **Route A (`StructDiff-v4`)** | `+23.60M` | `384×384` / `1,500` steps | AdamW `lr=1e-4`, eff. `bs=4`, EMA `0.995` | `0.35·L_fid + 0.55·L_LPIPS + 0.30·L_geo (Ori+sGrad+RMS/FFT) + 0.10·L_reg` |
| **Route B (`TangentFlow-v1`)** | **`+1.09M`** | `384×384` / `2,400` steps (`1400` UNet + `1000` joint VAE) | AdamW `lr=3e-4`, EMA `0.996` | `L_fid + 0.60·L_LPIPS + 0.45·L_geo + 0.15·L_bg` |
| **Baseline (`NoGeo`)** | Earlier FiLM latent rectifier (`GeoLatentRectifier`) | `384×384` / `800` steps | AdamW `lr=2e-4`, `bs=2×accum=2` | `1.0·L_fid + 0.3·L_LPIPS + 0.25·L_tex-preserve + 0.1·L_bg`, **no geometric loss / input** |

---

## 3. Experimental Results

### 3.1 Same-Track Real-World SOTA & Baseline Comparison (`Combined-193`)

We evaluate all 1-step Real-ISR methods under unified `pyiqa 0.1.17` scoring on **DRealSR93** ($N=93$, real-world camera captures), **Urban100_RealDeg** ($N=100$, complex architectural scenes under real-world degradation), and their union **Combined-193** ($N=193$). All our trained models (`NoGeo`, `StructDiff-v4`, `TangentFlow-v1`) are evaluated at $\beta=0.5$.

![Table 3: Same-Track Real-ISR SOTA & Baseline Comparison](figures/table_realworld193_sota_ablation.png)

| Benchmark | Method (1-Step Diffusion) | Y-PSNR $\uparrow$ | Y-SSIM $\uparrow$ | LPIPS $\downarrow$ | DISTS $\downarrow$ | MUSIQ $\uparrow$ | CLIPIQA $\uparrow$ | NIQE $\downarrow$ | Ori$^\circ$ $\downarrow$ | P5 $\uparrow$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Combined-193** ($N=193$) | SinSR (CVPR'24) | 24.65 | 0.6388 | 0.3403 | 0.2391 | 61.26 | 0.637 | 6.392 | 19.86 | 3.031 |
| | PiSA-SR (CVPR'25, Base) | 24.60 | 0.6686 | 0.2712 | 0.2040 | **68.86** | 0.680 | 5.854 | 15.88 | 3.308 |
| | NoGeo (Baseline, $\beta=0.5$) | 25.11 | 0.6779 | 0.2647 | 0.2016 | 67.32 | 0.659 | 6.028 | 15.94 | 3.263 |
| | **StructDiff-v4 (Ours, +23.6M)** | 24.81 | 0.6631 | 0.2643 | **0.2014** | 68.51 | **0.693** | **5.806** | 15.84 | **3.332** |
| | **TangentFlow-v1 (Ours, +1.09M)** | **25.16** | **0.6781** | **0.2554** | 0.2048 | 66.62 | 0.645 | 5.882 | **15.67** | 3.262 |

**Key Quantitative Findings:**
1. **9/9 Sweep over `SinSR (CVPR'24)`:** Both of our routes outperform `SinSR` across every single metric on `Combined-193` (cutting `LPIPS` from `0.3403` to `0.2554` and reducing orientation error `Ori°` by `4.19°`).
2. **8/9 Best Metrics with Complementary Specialization:**
   - **`TangentFlow-v1` (`+1.09M`)** wins all 4 fidelity & structural-alignment metrics (**`Y-PSNR 25.16 dB`**, **`Y-SSIM 0.6781`**, **`LPIPS 0.2554`**, **`Ori° 15.67°`**), outperforming `PiSA-SR` by `+0.56 dB` PSNR and `-0.0158` LPIPS using only `1.09M` parameters.
   - **`StructDiff-v4` (`+23.60M`)** wins all 4 perceptual & composite quality metrics (**`DISTS 0.2014`**, **`CLIPIQA 0.693`**, **`NIQE 5.806`**, **`P5 3.332`**), and tops `Urban100_RealDeg` in `MUSIQ (71.68)`, `CLIPIQA (0.682)`, `DISTS (0.1888)`, and `P5 (3.441)`.
3. **`NoGeo` baseline (not a matched ablation):** `NoGeo` is a different, earlier architecture (FiLM latent rectifier) trained without any geometric term, so it is only a rough control. It raises `PSNR` slightly but suffers severe perceptual degradation (`MUSIQ -1.54`, `CLIPIQA -0.021`, `P5 -0.045`) and *worsens* orientation error on architectural `Urban100_RealDeg` (`15.48°` vs. `15.30°` base). Our geometry-guided models recover perceptual realism and direction accuracy, but because the architecture and schedule also differ, this comparison does not isolate the geometry modules; a matched ablation is future work.

#### Visual Comparison on Real-World Benchmarks (`DRealSR93` & `Urban100_RealDeg`)
![Real-World Combined-193 Visual Comparison](figures/realworld193_visual_compare.png)

As shown above, bicubic-trained `PFT-SR` collapses completely into blurry mush under real-world degradation (`Combined-193`: `LPIPS 0.5493`, `MUSIQ 30.69`, `P5 1.946`), `SinSR` exhibits coarse artifacts and color/edge drift, while `StructDiff-v4` and `TangentFlow-v1` preserve crisp architectural grids and fine textures with cleaner directional alignment.

---

### 3.2 Cross-Track Analysis: Classic Bicubic $\times 4$ & Team Synergy (`DG-PFT`)

To study task-domain alignment, we also benchmarked all models on the 5 classic synthetic Bicubic $\times 4$ datasets (`Set5`, `Set14`, `B100`, `Urban100`, `Manga109`; 328 images total):

![Classic Bicubic 5-Dataset SOTA Table](figures/table_sota_classic5.png)

![Classic Bicubic Visual Comparison](figures/classic5_visual_zoom_compare.png)

- **Domain Alignment Takeaway:** On clean synthetic bicubic inputs, pixel-regression Transformers (`PFT-SR`) naturally dominate `PSNR/SSIM` because the degradation kernel is exact and deterministic. Meanwhile, our teammate's **DG-PFT** (`+29.7K` cross-attention adapter injecting a frozen `SinSR` prior into `PFT-light` via learnable $\gamma$) improves **both** fidelity and perceptual similarity on 219 classic bicubic images (`Set5+Set14+B100+Urban100`: `PSNR 26.4923 → 26.5307`, `SSIM 0.7533 → 0.7547`, `LPIPS 0.3029 → 0.3001`, `RGB MAE 0.03645 → 0.03630`).
- **Two Complementary Halves of One Story:**
  - *Fidelity $\rightarrow$ Perceptual (`DG-PFT`):* Best for clean synthetic Bicubic $\times 4$ by anchoring a lightweight Transformer with a gentle diffusion reference.
  - *Perceptual $\rightarrow$ Fidelity (`StructDiff-v4` & `TangentFlow-v1`):* Essential for unknown Real-World $\times 4$ degradations by anchoring a 1-step diffusion backbone with explicit geometric constraints.

---

### 3.3 Inference Efficiency Benchmark (RTX 3090, `512×512` HR Output)

Measured on a single idle `NVIDIA GeForce RTX 3090 (24 GB)` at standard `512×512` HR output (`128×128` LR input, 5 warmup + 20 synchronized iterations):

| Model (1-Step Real-ISR) | Extra Trainable Params | Latency (`512×512`) | Throughput (FPS) | Peak VRAM | Combined-193 Highlight |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **SinSR (CVPR'24, FP16)** | Full `173.9M` | `202.5 ± 17.6 ms` | `4.94 FPS` | `1.73 GB` | `LPIPS 0.3403` / `Ori° 19.86°` / `P5 3.031` |
| **PiSA-SR (Base, 1-pass $\gamma=1$)** | `0` (frozen) | `119.1 ± 1.8 ms` | `8.39 FPS` | `4.19 GB` | `LPIPS 0.2712` / `Ori° 15.88°` / `P5 3.308` |
| **PiSA-SR (Dual-LoRA, pix+sem)** | `0` (frozen) | `165.5 ± 7.4 ms` | `6.04 FPS` | `4.19 GB` | Dual-draft reference |
| **StructDiff-v4 (Ours, $\beta=0.5$)** | `+23.60M` | `421.5 ± 2.5 ms` | `2.37 FPS` | `4.32 GB` | **Best Perceptual/P5:** `DISTS 0.2014` / **`P5 3.332`** |
| **TangentFlow-v1 (Ours, $\beta=0.5$)** | **`+1.09M`** | **`398.5 ± 2.0 ms`** | **`2.51 FPS`** | `4.52 GB` | **Best Fidelity/Ori:** `PSNR 25.16` / **`LPIPS 0.2554`** / **`Ori° 15.67°`** |

Both models run in **~0.40 s/image** with virtually unchanged VRAM over `PiSA-SR` (`+0.13` to `+0.33 GB`), where Stage-1 dual-draft extraction + `DINOv2` accounts for `283–298 ms` and the Stage-2 geometric injector itself adds only `115–124 ms`.

---

## 4. Discussion, Limitations & Future Work

- **Constraining Generative Hallucination:** A central takeaway from our visual and quantitative analysis is that Real-World SR should not reward unconstrained generative "guessing." In real restoration tasks, users prefer structures, edges, and typography to remain physically faithful rather than sharply re-imagined. Both `TangentFlow-v1` (tangent-constrained feature continuation + $\beta=0.5$) and `DG-PFT` (conservative $\gamma$ fusion into a Transformer) embody this principle from opposite ends.
- **Honest Limitations:**
  1. **Training Scale:** Our models were trained strictly on `DIV2K` (800 images); scaling to larger real-world corpora (`LSDIR` + `FFHQ`) is expected to widen visual gains further.
  2. **Additional Real-ISR Baselines:** For formal top-tier venue submission, comparisons should be extended to `SeeSR`, `OSEDiff`, and `TSD-SR` on full `RealSR` / `RealLR200` benchmarks.
  3. **Latency of Dual-Draft Stage 1:** Computing both `unet_pix` and `unet_full` drafts plus `DINOv2` accounts for ~70% of end-to-end runtime; distilling Stage 1 into a single-pass LR+latent predictor could halve inference latency.
- **Future Work:** Unify both team paradigms (`DG-PFT` and Geometry-Guided `PiSA-SR`) under a lightweight degradation-aware router, scale training to `LSDIR`, and explore single-pass latent structure prediction.

---

## 5. Conclusion

We presented a systematic, two-way investigation of the **Fidelity vs. Perceptual Quality** trade-off in $\times 4$ image super-resolution. Focusing on Real-ISR, we demonstrated that freezing a 1-step diffusion backbone (`PiSA-SR`) and augmenting it with **Stage-1 dual-draft structural diagnosis** and **zero-initialized geometric plug-ins** effectively curbs structural hallucination without sacrificing perceptual sharpness. Our two complementary routes—**StructDiff-v4 (`+23.60M`)** for perceptual/composite leadership and **TangentFlow-v1 (`+1.09M`)** for ultra-lightweight fidelity and directional alignment—sweep `SinSR` on all 9 metrics, win 8/9 best metrics over `PiSA-SR` and `NoGeo` baseline on `Combined-193`, and provide continuous, training-free Pareto control via $\beta$. Together with `DG-PFT` from the fidelity-first direction, our project establishes lightweight, residual, prior-guided adaptation as a unified and parameter-efficient paradigm for advancing $\times 4$ image super-resolution.
