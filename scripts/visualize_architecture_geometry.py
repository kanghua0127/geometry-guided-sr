"""Visualize the actual E4/Sobel LR fields on the four fixed validation ROIs."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np
import torch

from ggsr.data.paired_sr import tensor
from ggsr.geometry.sobel_orientation import SobelOrientation


def official_pad(lr):
    """Mirror-pad using the external SwinIR evaluation convention."""
    height, width = lr.shape[-2:]
    padded_height = (height // 8 + 1) * 8
    padded_width = (width // 8 + 1) * 8
    lr = torch.cat((lr, lr.flip(2)), dim=2)[:, :, :padded_height, :]
    return torch.cat((lr, lr.flip(3)), dim=3)[:, :, :, :padded_width]


def draw_tangents(ax, image, tangent, confidence):
    luminance = image @ np.array([0.299, 0.587, 0.114])
    ax.imshow(luminance * 0.43, cmap="gray", vmin=0, vmax=1,
              interpolation="nearest")
    height, width = confidence.shape
    y, x = np.mgrid[1:height:3, 1:width:3]
    confidence_sample = confidence[y, x]
    visible = confidence_sample >= 0.15
    center = np.stack((x[visible], y[visible]), axis=-1)
    direction = tangent[:, y[visible], x[visible]].T
    half_length = 1 + 0.65 * confidence_sample[visible, None]
    offsets = half_length * direction
    segments = np.stack((center - offsets, center + offsets), axis=1)
    colors = np.tile([0.25, 0.93, 1.0, 1.0], (len(segments), 1))
    colors[:, 3] = 0.35 + 0.65 * confidence_sample[visible]
    ax.add_collection(LineCollection(segments, colors=colors, linewidths=1.1))


def main():
    reports = Path("reports")
    selection = json.loads((reports / "architecture_selection.json").read_text())
    labels = {
        "0808": "0808 · Rooftops",
        "0812": "0812 · Columns",
        "0814": "0814 · Night windows",
        "0820": "0820 · Overhead wires",
    }
    extractor = SobelOrientation().eval()
    data = []
    with torch.inference_mode():
        for sample in selection["images"]:
            image_id = sample["id"]
            lr = tensor(Path("data/Architecture_valid/LR") / f"{image_id}x4.png")[None]
            geometry = extractor(official_pad(lr))
            x, y, width, height = sample["roi_lr_xywh"]
            roi = np.s_[y:y + height, x:x + width]
            image = lr[0].permute(1, 2, 0).numpy()[roi]
            edge = geometry["edge"][0, 0].numpy()[roi]
            tangent = geometry["tangent"][0].numpy()[(slice(None), *roi)]
            confidence = geometry["confidence"][0, 0].numpy()[roi]
            data.append((image_id, image, edge, tangent, confidence))

    edge_max = np.quantile(np.concatenate([row[2].ravel() for row in data]), 0.99)
    fig, axes = plt.subplots(len(data), 4, figsize=(10.8, 10), layout="constrained")
    for ax, title in zip(axes[0], ["Official LR crop", "Sobel strength",
                                  "Local tangent", "Direction confidence"]):
        ax.set_title(title, fontsize=11)
    stats = []
    for ax, (image_id, image, edge, tangent, confidence) in zip(axes, data):
        ax[0].imshow(image, interpolation="nearest")
        ax[0].set_ylabel(labels[image_id], fontsize=10)
        edge_plot = ax[1].imshow(edge, cmap="magma", vmin=0, vmax=edge_max,
                                 interpolation="nearest")
        draw_tangents(ax[2], image, tangent, confidence)
        conf_plot = ax[3].imshow(confidence, cmap="viridis", vmin=0, vmax=1,
                                 interpolation="nearest")
        for panel in ax:
            panel.set_xticks([])
            panel.set_yticks([])
            for spine in panel.spines.values():
                spine.set_visible(False)
        stats.append({
            "id": image_id,
            "roi_lr_pixels": confidence.size,
            "edge_p90": float(np.quantile(edge, 0.9)),
            "confidence_median": float(np.median(confidence)),
            "confidence_p90": float(np.quantile(confidence, 0.9)),
            "fraction_confidence_ge_0_5": float(np.mean(confidence >= 0.5)),
        })
    fig.colorbar(edge_plot, ax=axes[:, 1], location="bottom", shrink=0.86,
                 pad=0.015, extend="max")
    fig.colorbar(conf_plot, ax=axes[:, 3], location="bottom", shrink=0.86,
                 pad=0.015)
    fig.supxlabel("Tangent overlay samples every 3 LR pixels and shows confidence ≥ 0.15.",
                  fontsize=9)
    out = reports / "figures" / "architecture_lr_geometry.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    with (reports / "architecture_lr_geometry.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(stats[0]))
        writer.writeheader()
        writer.writerows(stats)
    print(out)


if __name__ == "__main__":
    main()
