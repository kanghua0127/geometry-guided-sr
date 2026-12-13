"""Build the diffusers-format PiSA-SR checkpoint used by this repo.

PiSA-SR (CVPR'25, https://github.com/csslc/PiSA-SR) ships as SD-2.1-base + two LoRA adapters
(pixel-level and semantic-level). We merge the adapters into plain UNets so that the rest of the
code can treat them as frozen ordinary ``UNet2DConditionModel`` s:

    unet_pix  = W0 + s * B_pix @ A_pix
    unet_full = W0 + s * B_pix @ A_pix + s * B_sem @ A_sem        (s = lora_alpha / r = 2.0)

Merge is done in fp32 on CPU and cast to fp16 once at the end.

Usage:
    python scripts/build_pisa_checkpoint.py \
        --sd21 checkpoints/sd21-base --lora-dir checkpoints/pisa-sr/lora --out checkpoints/pisa-sr
"""
import argparse
import json
from pathlib import Path

import torch
from diffusers import UNet2DConditionModel
from safetensors import safe_open


def load_lora(path: Path) -> dict:
    out = {}
    with safe_open(str(path), "pt") as f:
        for k in f.keys():
            out[k] = f.get_tensor(k).float()
    return out


@torch.no_grad()
def merge_into(unet: UNet2DConditionModel, lora: dict, scale: float) -> int:
    sd = unet.state_dict()
    n = 0
    for k in list(lora.keys()):
        if not k.endswith(".lora_A.weight"):
            continue
        mod = k[: -len(".lora_A.weight")]
        a = lora[k]
        b = lora[mod + ".lora_B.weight"]
        w_key = mod + ".weight"
        w = sd[w_key]
        # linear: A [r, in], B [out, r]; conv: A [r, in, kh, kw], B [out, r, 1, 1]
        delta = (b.flatten(1) @ a.flatten(1)).reshape(w.shape)
        w.copy_((w.float() + scale * delta).to(w.dtype))
        n += 1
    return n


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sd21", default="checkpoints/sd21-base")
    p.add_argument("--lora-dir", default="checkpoints/pisa-sr/lora")
    p.add_argument("--out", default="checkpoints/pisa-sr")
    args = p.parse_args()

    lora_dir, out = Path(args.lora_dir), Path(args.out)
    cfg_pix = json.loads((lora_dir / "pisa_pix.config.json").read_text())
    cfg_sem = json.loads((lora_dir / "pisa_sem.config.json").read_text())
    s_pix = cfg_pix["lora_alpha"] / cfg_pix["r"]
    s_sem = cfg_sem["lora_alpha"] / cfg_sem["r"]
    lora_pix = load_lora(lora_dir / "pisa_pix.safetensors")
    lora_sem = load_lora(lora_dir / "pisa_sem.safetensors")

    unet_pix = UNet2DConditionModel.from_pretrained(args.sd21, subfolder="unet", torch_dtype=torch.float32)
    print("merged pix modules:", merge_into(unet_pix, lora_pix, s_pix))
    unet_full = UNet2DConditionModel.from_pretrained(args.sd21, subfolder="unet", torch_dtype=torch.float32)
    merge_into(unet_full, lora_pix, s_pix)
    print("merged sem modules:", merge_into(unet_full, lora_sem, s_sem))

    unet_pix.to(torch.float16).save_pretrained(out / "unet_pix")
    unet_full.to(torch.float16).save_pretrained(out / "unet_full")
    print("saved to", out)


if __name__ == "__main__":
    main()
