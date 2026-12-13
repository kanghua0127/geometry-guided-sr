#!/usr/bin/env bash
# Download / build every third-party weight needed by this repo into ./checkpoints.
# Usage:  bash scripts/download_weights.sh            (uses https://huggingface.co)
#         HF_ENDPOINT=https://hf-mirror.com bash scripts/download_weights.sh   (mirror)
set -euo pipefail
cd "$(dirname "$0")/.."

python - <<'EOF'
from huggingface_hub import snapshot_download

# 1) Stable Diffusion 2.1-base: tokenizer + fp16 text encoder + fp16 VAE (used at inference),
#    plus the fp32 UNet that is only needed once to build PiSA-SR (step 3).
snapshot_download(
    "sd2-community/stable-diffusion-2-1-base",
    local_dir="checkpoints/sd21-base",
    allow_patterns=[
        "model_index.json",
        "tokenizer/*",
        "text_encoder/config.json", "text_encoder/model.fp16.safetensors",
        "vae/config.json", "vae/diffusion_pytorch_model.fp16.safetensors",
        "unet/config.json", "unet/diffusion_pytorch_model.safetensors",
    ],
)
# 2) DINOv2-small (frozen semantic encoder of Stage 1)
snapshot_download(
    "facebook/dinov2-small",
    local_dir="checkpoints/dinov2-small",
    allow_patterns=["config.json", "model.safetensors", "preprocessor_config.json"],
)
EOF

# 3) PiSA-SR: the two LoRA adapters (checkpoints/pisa-sr/lora, shipped in this repo) are merged into the
#    SD-2.1 UNet -> checkpoints/pisa-sr/{unet_pix,unet_full}
python scripts/build_pisa_checkpoint.py --sd21 checkpoints/sd21-base --lora-dir checkpoints/pisa-sr/lora --out checkpoints/pisa-sr

# The fp32 UNet is no longer needed once PiSA-SR is built.
rm -rf checkpoints/sd21-base/unet
echo "Done. checkpoints/ now contains sd21-base, dinov2-small and pisa-sr."
