"""Overlay HAWPv3 predictions saved by the official CLI on fixed LR ROIs."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np
from PIL import Image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--threshold", type=float, default=0.05)
    args = parser.parse_args()
    reports = Path("reports")
    items = json.loads((reports / "architecture_selection.json").read_text())["images"]
    fig, axes = plt.subplots(2, 4, figsize=(13, 6.1), layout="constrained")
    rows = []
    titles = ("0808 · Rooftops", "0812 · Columns", "0814 · Night windows",
              "0820 · Overhead wires")
    for item, title, (original, overlay) in zip(items, titles, axes.T):
        image_id = item["id"]
        stem = f"{image_id}x4"
        graph = json.loads((args.predictions / f"{stem}.json").read_text())
        with Image.open(Path("data/Architecture_valid/LR") / f"{stem}.png") as image:
            if image.size != (graph["width"], graph["height"]):
                raise ValueError(f"{image_id}: graph dimensions differ from original LR")
            x, y, width, height = item["roi_lr_xywh"]
            crop = np.array(image.convert("RGB").crop((x, y, x + width, y + height)))
        vertices = np.asarray(graph["vertices"], dtype=float).reshape(-1, 2)
        edges = np.asarray(graph["edges"], dtype=int).reshape(-1, 2)
        scores = np.asarray(graph["edges-weights"])
        if len(edges) != len(scores):
            raise ValueError(f"{image_id}: line scores and edges have different lengths")
        active = scores > args.threshold
        selected_edges = edges[active]
        points = vertices - [x, y]
        segments = points[selected_edges]
        original.set_title(title, fontsize=11)
        original.imshow(crop, interpolation="nearest")
        overlay.imshow(crop * (0.60 / 255), interpolation="nearest")
        overlay.add_collection(LineCollection(segments, colors="#ffba41", linewidths=1.4))
        endpoints = points[np.unique(selected_edges)]
        overlay.scatter(endpoints[:, 0], endpoints[:, 1], s=6,
                        color="#3ee6ff", linewidths=0)
        for ax in (original, overlay):
            ax.set_xlim(-0.5, width - 0.5)
            ax.set_ylim(height - 0.5, -0.5)
            ax.set_axis_off()
        rows.append({
            "id": image_id,
            "lr_width": graph["width"],
            "lr_height": graph["height"],
            "line_score_threshold": args.threshold,
            "retained_lines_full_lr": int(active.sum()),
            "retained_endpoints_full_lr": len(endpoints),
        })
    fig.suptitle(f"HAWPv3 on original LR · line score > {args.threshold:g}", fontsize=13)
    fig.supxlabel("Top: LR crop    Bottom: detected segments (orange) and endpoints (cyan)",
                  fontsize=10)
    figure_path = reports / "figures" / "architecture_hawp_lr.png"
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure_path, dpi=150)
    plt.close(fig)
    with (reports / "architecture_hawp_lr.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(figure_path)


if __name__ == "__main__":
    main()
