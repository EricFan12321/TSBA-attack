"""Generate a Figure 4 style qualitative comparison from saved attack outputs.

The runner must have been called with --image-artifacts to save adversarial arrays.
This script only loads the clean examples and saved arrays; it does not run attacks.
"""
from __future__ import annotations

import argparse
import csv
import importlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

ATTACK_ORDER = [
    "boundary_attack", "hsja", "qeba", "qeba_s", "geoda", "surfree",
    "triangle_attack", "tsba", "tsba_e",
]
LABELS = {
    "boundary_attack": "Boundary", "hsja": "HSJA", "qeba": "QEBA",
    "qeba_s": "QEBA-S", "geoda": "GeoDA", "surfree": "SurFree",
    "triangle_attack": "Triangle", "tsba": "TSBA",
    "tsba_e": "TSBA",
}
NAVY = (23, 54, 93)
BLUE = (36, 87, 166)
RED = (162, 59, 59)
INK = (39, 54, 74)
MUTED = (83, 98, 115)
PALE = (240, 244, 248)
GRID = (194, 205, 217)


def import_symbol(spec: str):
    module_name, sep, name = spec.partition(":")
    if not sep:
        raise ValueError("factory must be module:function")
    return getattr(importlib.import_module(module_name), name)


def font(size: int, bold: bool = False):
    paths = (["/System/Library/Fonts/Supplemental/Arial Bold.ttf",
              "/Library/Fonts/Arial Bold.ttf",
              "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"] if bold else
             ["/System/Library/Fonts/Supplemental/Arial.ttf",
              "/Library/Fonts/Arial.ttf",
              "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"])
    for path in paths:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def image_id(row: dict[str, str]) -> str:
    for key in ("filename", "dataset_index", "test_index", "rank"):  # same rule as experiment_runner
        value = row.get(key)
        if value not in (None, ""):
            return str(value)
    raise ValueError(f"manifest row has no filename, dataset_index, or rank: {row}")


def load_adversarial(path: str | None, shape: tuple[int, ...]) -> np.ndarray | None:
    if not path:
        return None
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"adversarial artifact is missing: {p}")
    with np.load(p, allow_pickle=False) as item:
        adv = np.asarray(item["adversarial"], dtype=np.float32)
    if adv.shape != shape:
        raise ValueError(f"artifact {p} has shape {adv.shape}; expected {shape}")
    return np.clip(adv, 0.0, 1.0)


def choose_crop(clean: np.ndarray, adversarials: list[np.ndarray | None], size: int):
    _, height, width = clean.shape
    size = max(1, min(size, height, width))
    deltas = [np.mean(np.abs(a - clean), axis=0) for a in adversarials if a is not None]
    if not deltas or size == height == width:
        y0, x0 = (height - size) // 2, (width - size) // 2
        return x0, y0, x0 + size, y0 + size
    energy = np.mean(deltas, axis=0)
    # Integral image gives the crop with the largest shared perturbation energy.
    integral = np.pad(energy, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    sums = (integral[size:, size:] - integral[:-size, size:]
            - integral[size:, :-size] + integral[:-size, :-size])
    y0, x0 = np.unravel_index(int(np.argmax(sums)), sums.shape)
    return int(x0), int(y0), int(x0 + size), int(y0 + size)


def to_rgb_image(array: np.ndarray, tile_size: tuple[int, int], crop=None,
                 crop_box=None, rectangle=False) -> Image.Image:
    x = np.asarray(array, dtype=np.float32)
    if crop is not None:
        x = x[:, crop[1]:crop[3], crop[0]:crop[2]]
    x = np.clip(x, 0, 1)
    if x.shape[0] == 1:
        x = np.repeat(x, 3, axis=0)
    image = Image.fromarray(np.round(x.transpose(1, 2, 0) * 255).astype(np.uint8), "RGB")
    interpolation = Image.Resampling.NEAREST if max(image.size) <= 64 else Image.Resampling.LANCZOS
    image = ImageOps.contain(image, tile_size, method=interpolation)
    canvas = Image.new("RGB", tile_size, (30, 36, 45))
    canvas.paste(image, ((tile_size[0] - image.width) // 2,
                         (tile_size[1] - image.height) // 2))
    if rectangle and crop_box:
        # The original panel indicates the matching crop used in panel (c).
        x0, y0, x1, y1 = crop_box
        h, w = array.shape[-2:]
        scale = min(tile_size[0] / w, tile_size[1] / h)
        dx = (tile_size[0] - w * scale) / 2
        dy = (tile_size[1] - h * scale) / 2
        box = (dx + x0 * scale, dy + y0 * scale,
               dx + x1 * scale, dy + y1 * scale)
        ImageDraw.Draw(canvas).rectangle(box, outline=(255, 220, 80), width=3)
    return canvas


def draw_panel(canvas: Image.Image, y: int, label: str, examples: list[dict],
               methods: list[str], mode: str, crop_boxes: list[tuple[int, int, int, int]],
               budget: int, threshold: float, tile_w: int, tile_h: int,
               left: int, label_w: int, gap: int, row_h: int):
    draw = ImageDraw.Draw(canvas)
    draw.text((left, y), label, font=font(27, True), fill=NAVY)
    y += 44
    col_w = tile_w + 2 * gap
    x0 = left + label_w
    headers = ["Original"] + [LABELS.get(m, m) for m in methods]
    for j, name in enumerate(headers):
        x = x0 + j * col_w
        fill = BLUE if name.startswith("TSBA") else NAVY
        draw.rounded_rectangle((x, y, x + tile_w, y + 38), radius=5, fill=fill)
        bbox = draw.textbbox((0, 0), name, font=font(17, True))
        draw.text((x + (tile_w - bbox[2]) / 2, y + 9), name, font=font(17, True), fill="white")
    y += 47
    for i, example in enumerate(examples):
        row_y = y + i * row_h
        draw.text((left, row_y + 5), f"Example {i + 1}", font=font(17, True), fill=INK)
        short_id = Path(example["image_id"]).stem.replace("ILSVRC2012_", "")
        draw.text((left, row_y + 29), short_id[:16], font=font(13), fill=MUTED)
        clean = example["clean"]
        crop_box = crop_boxes[i]
        clean_display = clean
        advs = example["adversarials"]
        for j, method in enumerate([None] + methods):
            x = x0 + j * col_w
            cell = Image.new("RGB", (tile_w, row_h - 3), PALE)
            d = ImageDraw.Draw(cell)
            d.rectangle((0, 0, tile_w - 1, row_h - 4), outline=GRID, width=2)
            if method is None:
                if mode == "perturbation":
                    d.text((tile_w // 2 - 8, 30), "—", font=font(28), fill=MUTED)
                else:
                    picture = to_rgb_image(clean_display, (tile_w - 12, 110),
                                           crop=crop_box if mode == "zoom" else None,
                                           crop_box=crop_box if mode == "original" else None,
                                           rectangle=(mode == "original"))
                    cell.paste(picture, (6, 6))
                    d = ImageDraw.Draw(cell)
                    d.text((8, 120), f"label {example['clean_label']}", font=font(13), fill=INK)
            else:
                adv = advs.get(method)
                record = example["records"].get(method)
                if adv is None or record is None:
                    d.text((12, 36), "No saved adversarial", font=font(13, True), fill=RED)
                    d.text((12, 58), f"budget {budget:,}", font=font(13), fill=MUTED)
                else:
                    shown = adv
                    if mode == "perturbation":
                        shown = np.clip(0.5 + 10.0 * (adv - clean), 0.0, 1.0)
                    picture = to_rgb_image(shown, (tile_w - 12, 110),
                                           crop=crop_box if mode == "zoom" else None)
                    cell.paste(picture, (6, 6))
                    d = ImageDraw.Draw(cell)
                    success = bool(record.get("success_by_rmse_threshold", {}).get(str(threshold), False))
                    if success:
                        q = record.get("reported_queries_to_outcome_by_threshold", {}).get(str(threshold), "—")
                        qtext = f"Q {int(q):,}"
                    else:
                        qtext = f"Not ≤{threshold:g}; cap {budget:,}"
                    rm = record.get("final_rmse")
                    l2 = record.get("final_l2")
                    metric = f"RMSE {float(rm):.3f}" if rm is not None else "RMSE —"
                    metric += f"   L2 {float(l2):.2f}" if l2 is not None else "   L2 —"
                    d.text((8, 120), qtext, font=font(12, True), fill=INK)
                    d.text((8, 139), metric, font=font(11), fill=INK)
            canvas.paste(cell, (x, row_y))
    return y + len(examples) * row_h


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True, help="combined per-image attack JSONL")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--dataset", choices=["imagenet", "cifar10"], required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--model-factory", required=True, help="module:function target factory")
    parser.add_argument("--output", type=Path, required=True, help="output PNG path")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--budget", type=int, default=1000)
    parser.add_argument("--examples", type=int, default=3)
    parser.add_argument("--image-ids", nargs="*", help="optional fixed IDs; otherwise use the first manifest examples")
    parser.add_argument("--crop-size", type=int, default=56)
    parser.add_argument("--rmse-threshold", type=float, default=0.05)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--attacks", nargs="+", help="attacks to show, in order (default: all)")
    args = parser.parse_args()

    rows = list(csv.DictReader(args.manifest.open(newline="")))
    by_id = {image_id(row): row for row in rows}
    if args.image_ids:
        selected_ids = [str(x) for x in args.image_ids]
        missing = [x for x in selected_ids if x not in by_id]
        if missing:
            parser.error(f"image IDs are absent from the manifest: {missing}")
    else:
        selected_ids = [image_id(r) for r in rows[:args.examples]]
    if not selected_ids:
        parser.error("the manifest contains no examples")

    records = [json.loads(line) for line in args.results.read_text().splitlines() if line.strip()]
    records = [r for r in records if r.get("dataset") == args.dataset
               and r.get("target") == args.target and int(r.get("seed", -1)) == args.seed
               and int(r.get("budget", -1)) == args.budget]
    available = sorted({str(r.get("attack")) for r in records})
    methods = [m for m in ATTACK_ORDER if m in available]
    methods.extend(m for m in available if m not in methods)
    if args.attacks:
        methods = [m for m in args.attacks if m in available]
    if not methods:
        parser.error("no matching attack records found")
    records_by_key = {}
    for r in records:
        key = (str(r.get("image_id")), str(r.get("attack")))
        if key in records_by_key:
            parser.error(f"duplicate result row for image/attack: {key}")
        records_by_key[key] = r

    target = import_symbol(args.model_factory)(args.target, args.device)
    load_example = target[3]
    examples: list[dict[str, Any]] = []
    saved_artifact_count = 0
    for image_key in selected_ids:
        manifest_row = by_id[image_key]
        clean, label = load_example(manifest_row, args.data_root)
        clean = np.asarray(clean, dtype=np.float32)
        item = {"image_id": image_key, "clean": clean, "clean_label": int(label),
                "records": {}, "adversarials": {}}
        for method in methods:
            record = records_by_key.get((image_key, method))
            if record is None:
                continue
            item["records"][method] = record
            item["adversarials"][method] = load_adversarial(record.get("adversarial_artifact"), clean.shape)
            saved_artifact_count += item["adversarials"][method] is not None
        examples.append(item)
    if saved_artifact_count == 0:
        parser.error("no adversarial arrays were found; rerun experiment_runner.py with --image-artifacts")

    crop_boxes = [choose_crop(item["clean"], list(item["adversarials"].values()), args.crop_size)
                  for item in examples]
    left, label_w, tile_w, tile_h, gap, row_h = 55, 125, 230, 110, 8, 164
    width = left * 2 + label_w + (len(methods) + 1) * (tile_w + 2 * gap)
    panel_height = 44 + 47 + len(examples) * row_h
    height = 155 + 3 * panel_height + 30
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    title = f"Qualitative comparison: {args.target}"
    draw.text((left, 24), title, font=font(31, True), fill=NAVY)
    draw.text((left, 67),
              f"Illustrative figure generated from saved outputs | seed {args.seed} | budget {args.budget:,} | RMSE ≤ {args.rmse_threshold:g}",
              font=font(18), fill=RED)
    y = 110
    y = draw_panel(canvas, y, "(a) Adversarial examples", examples, methods, "original",
                   crop_boxes, args.budget, args.rmse_threshold, tile_w, tile_h, left, label_w, gap, row_h)
    y += 8
    y = draw_panel(canvas, y, "(b) Perturbations amplified ×10", examples, methods, "perturbation",
                   crop_boxes, args.budget, args.rmse_threshold, tile_w, tile_h, left, label_w, gap, row_h)
    y += 8
    y = draw_panel(canvas, y, "(c) Shared zoom crops", examples, methods, "zoom",
                   crop_boxes, args.budget, args.rmse_threshold, tile_w, tile_h, left, label_w, gap, row_h)
    ImageDraw.Draw(canvas).text((left, height - 24),
        "Crop region is selected per example by maximum mean perturbation energy across available attacks. Missing artifacts are shown explicitly.",
        font=font(15), fill=MUTED)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(args.output, dpi=(300, 300))
    metadata = {
        "dataset": args.dataset, "target": args.target, "seed": args.seed,
        "budget": args.budget, "rmse_threshold": args.rmse_threshold,
        "manifest": str(args.manifest), "results": str(args.results),
        "examples": [{"image_id": item["image_id"],
                      "crop_xyxy": list(crop_boxes[i]),
                      "attacks": {m: {"artifact": item["records"].get(m, {}).get("adversarial_artifact"),
                                      "success": item["records"].get(m, {}).get("success_by_rmse_threshold", {}).get(str(args.rmse_threshold)),
                                      "rmse": item["records"].get(m, {}).get("final_rmse"),
                                      "l2": item["records"].get(m, {}).get("final_l2")}
                                  for m in methods}}
                     for i, item in enumerate(examples)],
        "figure": str(args.output), "data_are_real_experiment_outputs": True,
    }
    args.output.with_suffix(args.output.suffix + ".meta.json").write_text(json.dumps(metadata, indent=2))
    print(f"Saved qualitative figure to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
