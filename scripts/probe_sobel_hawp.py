"""Prepare Sobel inputs and compare the HAWPv3 wireframes on fixed LR ROIs."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image


LR_ROOT = Path("data/Architecture_valid/LR")
SELECTION = Path("reports/architecture_selection.json")
SOBEL_SCALE = 0.25
LINE_THRESHOLD = 0.05
BLEND_EDGE_WEIGHT = 0.20
LABELS = {"0808": "Rooftops", "0812": "Columns", "0814": "Night windows",
          "0820": "Overhead wires"}


def prepare(items, destination, blend=False):
    import cv2
    import torch

    from ggsr.data.paired_sr import tensor
    from ggsr.geometry.sobel_orientation import SobelOrientation

    destination.mkdir(parents=True, exist_ok=True)
    extractor = SobelOrientation().eval()
    with torch.inference_mode():
        for item in items:
            filename = f"{item['id']}x4.png"
            lr = tensor(LR_ROOT / filename)[None]
            magnitude = extractor(lr)["edge"][0, 0]
            intensity = magnitude.div(SOBEL_SCALE).clamp(0, 1)
            if blend:
                original_gray = cv2.imread(str(LR_ROOT / filename), cv2.IMREAD_GRAYSCALE)
                if original_gray is None or original_gray.shape != tuple(intensity.shape):
                    raise ValueError(f"{filename}: invalid grayscale LR input")
                original = torch.from_numpy(original_gray).float() / 255
                intensity = torch.lerp(original, intensity, BLEND_EDGE_WEIGHT)
            gray = (intensity * 255).round().byte()
            Image.fromarray(gray.numpy()).save(destination / filename)


def read_graph(path, image_size):
    graph = json.loads(path.read_text())
    if (graph["width"], graph["height"]) != image_size:
        raise ValueError(f"{path}: unexpected graph dimensions")
    vertices = np.asarray(graph["vertices"], dtype=float).reshape(-1, 2)
    edges = np.asarray(graph["edges"], dtype=int).reshape(-1, 2)
    scores = np.asarray(graph["edges-weights"], dtype=float)
    if len(edges) != len(scores):
        raise ValueError(f"{path}: mismatched edge and score counts")
    return vertices, edges, scores


def compare(items, sobel_images, raw_graphs, sobel_graphs, output, blend_graphs=None):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection

    (output / "figures").mkdir(parents=True, exist_ok=True)
    variants = [("raw_lr", "HAWP on original LR", raw_graphs),
                ("sobel_magnitude", "HAWP on Sobel", sobel_graphs)]
    if blend_graphs is not None:
        variants.append(("gray_sobel_blend", "HAWP on gray + Sobel", blend_graphs))
    columns = 2 + len(variants)
    fig, axes = plt.subplots(len(items), columns, figsize=(2.7 * columns, 9.5),
                             layout="constrained")
    headers = ["Original LR", "Sobel input"] + [title for _, title, _ in variants]
    for axis, header in zip(axes[0], headers):
        axis.set_title(header, fontsize=11)
    rows = []
    for item, panels in zip(items, axes):
        image_id = item["id"]
        stem = f"{image_id}x4"
        x, y, width, height = item["roi_lr_xywh"]
        box = (x, y, x + width, y + height)
        with Image.open(LR_ROOT / f"{stem}.png") as lr:
            image_size = lr.size
            crop = np.array(lr.convert("RGB").crop(box))
        with Image.open(sobel_images / f"{stem}.png") as sobel:
            if sobel.size != image_size:
                raise ValueError(f"{stem}: Sobel image size differs from LR")
            sobel_crop = np.array(sobel.crop(box))
        panels[0].imshow(crop, interpolation="nearest")
        panels[0].set_ylabel(f"{image_id} · {LABELS[image_id]}", fontsize=9)
        panels[1].imshow(sobel_crop, cmap="gray", vmin=0, vmax=255,
                         interpolation="nearest")
        for axis, (source, _, graph_dir) in zip(panels[2:], variants):
            vertices, edges, scores = read_graph(graph_dir / f"{stem}.json", image_size)
            selected_edges = edges[scores > LINE_THRESHOLD]
            points = vertices - [x, y]
            axis.imshow(crop * (0.60 / 255), interpolation="nearest")
            axis.add_collection(LineCollection(points[selected_edges], colors="#ffba41",
                                               linewidths=1.05))
            endpoints = points[np.unique(selected_edges)]
            axis.scatter(endpoints[:, 0], endpoints[:, 1], s=6,
                         color="#3ee6ff", linewidths=0)
            rows.append({"id": image_id, "input": source,
                         "lines_score_gt_0_05": int(np.sum(scores > 0.05)),
                         "lines_score_gt_0_25": int(np.sum(scores > 0.25)),
                         "lines_score_gt_0_50": int(np.sum(scores > 0.50))})
        for axis in panels:
            axis.set(xlim=(-0.5, width - 0.5), ylim=(height - 0.5, -0.5),
                     xticks=[], yticks=[])
            for spine in axis.spines.values():
                spine.set_visible(False)
    fig.supxlabel("Fixed LR regions · orange: segments with score > 0.05 · cyan: endpoints",
                  fontsize=9)
    stem = "architecture_sobel_hawp_blend" if blend_graphs else "architecture_sobel_hawp"
    fig.savefig(output / "figures" / f"{stem}.png", dpi=150)
    plt.close(fig)
    with (output / f"{stem}.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare_command = commands.add_parser("prepare")
    prepare_command.add_argument("sobel_images", type=Path)
    prepare_command.add_argument("--blend", action="store_true")
    compare_command = commands.add_parser("compare")
    for name in ("sobel_images", "raw_graphs", "sobel_graphs"):
        compare_command.add_argument(name, type=Path)
    compare_command.add_argument("--out", type=Path, default=Path("reports"))
    compare_command.add_argument("--blend-graphs", type=Path)
    args = parser.parse_args()
    items = json.loads(SELECTION.read_text())["images"]
    if args.command == "prepare":
        prepare(items, args.sobel_images, blend=args.blend)
    else:
        compare(items, args.sobel_images, args.raw_graphs, args.sobel_graphs, args.out,
                blend_graphs=args.blend_graphs)


if __name__ == "__main__":
    main()
