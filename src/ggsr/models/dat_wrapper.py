from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
from safetensors.torch import load_file
from .dat_arch import DAT


def pad_to_multiple(x: torch.Tensor, multiple: int = 32):
    _, _, h, w = x.shape
    pad_h = (multiple - h % multiple) % multiple
    pad_w = (multiple - w % multiple) % multiple
    if pad_h or pad_w:
        x = F.pad(x, (0, pad_w, 0, pad_h), mode='reflect')
    return x, h, w


class DATWrapper(nn.Module):
    def __init__(self, checkpoint: str | Path | None = None, tile: int | None = None, tile_overlap: int = 32):
        super().__init__()
        self.model = DAT(
            upscale=4,
            in_chans=3,
            img_size=64,
            img_range=1.0,
            split_size=[8, 32],
            depth=[6, 6, 6, 6, 6, 6],
            embed_dim=180,
            num_heads=[6, 6, 6, 6, 6, 6],
            expansion_factor=4,
            resi_connection='1conv',
            upsampler='pixelshuffle',
        )
        self.upscale = 4
        self.tile = tile
        self.tile_overlap = tile_overlap
        if checkpoint is not None:
            ckpt = str(checkpoint)
            if ckpt.endswith('.safetensors'):
                state = load_file(ckpt, device='cpu')
            else:
                obj = torch.load(ckpt, map_location='cpu', weights_only=False)
                if 'params_ema' in obj:
                    state = obj['params_ema']
                elif 'params' in obj:
                    state = obj['params']
                elif 'model' in obj:
                    state = obj['model']
                else:
                    state = obj
            if any(k.startswith('model.') for k in state):
                state = {k.removeprefix('model.'): v for k, v in state.items()}
            self.model.load_state_dict(state, strict=True)

    def _forward_padded(self, x: torch.Tensor) -> torch.Tensor:
        x_pad, h, w = pad_to_multiple(x, 32)
        out = self.model(x_pad)
        return out[:, :, :h * self.upscale, :w * self.upscale]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training or self.tile is None:
            return self._forward_padded(x)
        b, c, h, w = x.shape
        if h <= self.tile and w <= self.tile:
            return self._forward_padded(x)
        return self._tile_forward(x, self.tile, self.tile_overlap)

    def _tile_forward(self, x: torch.Tensor, tile: int, tile_overlap: int) -> torch.Tensor:
        b, c, h, w = x.shape
        tile = max(32, (tile // 32) * 32)
        stride = tile - tile_overlap
        h_idx_list = list(range(0, max(1, h - tile), stride)) + [max(0, h - tile)]
        w_idx_list = list(range(0, max(1, w - tile), stride)) + [max(0, w - tile)]
        E = torch.zeros(b, c, h * self.upscale, w * self.upscale, device=x.device, dtype=x.dtype)
        W = torch.zeros_like(E)
        for h_idx in h_idx_list:
            for w_idx in w_idx_list:
                in_patch = x[..., h_idx:min(h_idx + tile, h), w_idx:min(w_idx + tile, w)]
                out_patch = self._forward_padded(in_patch)
                out_mask = torch.ones_like(out_patch)
                E[..., h_idx * 4:(h_idx + in_patch.shape[-2]) * 4, w_idx * 4:(w_idx + in_patch.shape[-1]) * 4].add_(out_patch)
                W[..., h_idx * 4:(h_idx + in_patch.shape[-2]) * 4, w_idx * 4:(w_idx + in_patch.shape[-1]) * 4].add_(out_mask)
        return E / W
