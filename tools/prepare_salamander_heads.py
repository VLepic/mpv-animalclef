"""Extract the yellow-pattern head crop from the existing SAM body cutout."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from animal_ablation.segmentation import AnimalSegmenter
from salamander.segmentation import atomic_json, crop_box

SOURCE = ROOT / "outputs/salamander_ablation"
OUTPUT = ROOT / "outputs/salamander_heads"
PROMPTS = ["head of fire salamander", "salamander head"]
SOURCE_EDGE = 896


def geometric_head(body, orientation):
    """Use the thicker endpoint of the silhouette when the two ends are clear."""
    ys, xs = np.nonzero(body[::4, ::4])
    points = np.column_stack((xs * 4, ys * 4)).astype("float32")
    mean = points.mean(axis=0)
    eigenvalues, directions = np.linalg.eigh(np.cov(points, rowvar=False))
    if eigenvalues[-1] < 2.0 * eigenvalues[0]:
        return None
    axis = directions[:, -1]
    projection = (points - mean) @ axis
    low, high = np.quantile(projection, [0.01, 0.99])
    length = high - low
    fraction = 0.26 if orientation == "top" else 0.32
    near_low = (projection <= low + fraction * length).sum()
    near_high = (projection >= high - fraction * length).sum()
    if max(near_low, near_high) < 1.55 * max(1, min(near_low, near_high)):
        return None
    yy, xx = np.ogrid[: body.shape[0], : body.shape[1]]
    proj = (xx - mean[0]) * axis[0] + (yy - mean[1]) * axis[1]
    return body & (
        (proj <= low + fraction * length)
        if near_low > near_high
        else (proj >= high - fraction * length)
    )


def head_mask(segmenter, rgb, body, orientation):
    mask, details = segmenter.segment_animal(rgb, PROMPTS)
    area = float((mask & body).sum() / body.sum())
    if details["status"] == "sam_mask" and 0.022 <= area <= 0.43:
        radius = max(2, round(0.018 * max(body.shape)))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
        return (cv2.dilate(mask.astype("uint8"), kernel) > 0) & body, "sam", details
    geometric = geometric_head(body, orientation)
    if geometric is not None:
        return geometric, "silhouette_endpoint", details
    return np.zeros_like(body), "body_only", details


def main():
    body_source = json.loads((SOURCE / "segmentation_manifest.json").read_text())
    body_root = Path(body_source["root"])
    body_records = {
        row["image_id"]: row
        for row in json.loads((body_root / "records.json").read_text())
    }
    with (SOURCE / "input_rows.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    output = OUTPUT / "spots"
    output.mkdir(parents=True, exist_ok=True)
    config = {
        "version": 1,
        "body_signature": body_source["signature"],
        "prompts": PROMPTS,
        "source_long_edge": SOURCE_EDGE,
        "image_ids": [row["image_id"] for row in rows],
    }
    config_path = OUTPUT / "config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError("Head crop cache has a different configuration")
    atomic_json(config_path, config)
    records_path = OUTPUT / "crops.json"
    records = json.loads(records_path.read_text()) if records_path.exists() else {}
    segmenter = None
    cv2.setNumThreads(1)
    for i, row in enumerate(rows, 1):
        image_id = row["image_id"]
        destination = output / f"{image_id}.png"
        if image_id in records and destination.is_file():
            continue
        if segmenter is None:
            segmenter = AnimalSegmenter(Path(body_source["checkpoint_file"]))
        source = body_records[image_id]
        x0, y0, x1, y1 = source["crop_box"]
        with Image.open(body_root / source["rgb_path"]) as rgb_image:
            width, height = rgb_image.size
            rgb_image.thumbnail((SOURCE_EDGE,) * 2, Image.Resampling.LANCZOS)
            rgb = np.asarray(rgb_image.convert("RGB"))
        with Image.open(body_root / source["mask_path"]) as body_image:
            body = (
                np.asarray(
                    body_image.crop((x0, y0, x1, y1)).resize(
                        (rgb.shape[1], rgb.shape[0]), Image.Resampling.NEAREST
                    )
                )
                > 0
            )
        selected, method, details = head_mask(segmenter, rgb, body, row["orientation"])
        if selected.any():
            selected = (
                cv2.resize(
                    selected.astype("uint8"),
                    (width, height),
                    interpolation=cv2.INTER_NEAREST,
                )
                > 0
            )
            a, b, c, d = crop_box(selected, 0.025)
            with Image.open(body_root / source["spot_path"]) as spot_image:
                spots = np.asarray(spot_image.convert("L").crop((a, b, c, d)))
            head = np.where(selected[b:d, a:c], spots, 0)
        else:
            a = b = c = d = 0
            head = np.zeros((48, 48), dtype="uint8")
        Image.fromarray(head).save(destination, compress_level=1)
        records[image_id] = {
            "method": method,
            "prompt": details["prompt"],
            "confidence": details["model_confidence"],
            "box_in_body": [a, b, c, d],
            "yellow_pixels": int((head > 0).sum()),
        }
        if i % 32 == 0:
            atomic_json(records_path, records)
            print(f"SALAMANDER_HEADS {i}/{len(rows)}", flush=True)
    atomic_json(records_path, records)
    print(f"SALAMANDER_HEADS_COMPLETE {len(records)}/{len(rows)}", flush=True)


if __name__ == "__main__":
    main()
