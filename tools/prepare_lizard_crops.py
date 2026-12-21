"""Prepare the two TexasHornedLizards views in the isolated SAM environment."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from animal_ablation.segmentation import AnimalSegmenter
from salamander.segmentation import SAM_CODE_COMMIT, atomic_json, crop_box

DATASET = "TexasHornedLizards"
DATA_ROOT = Path("/data/animal-clef-26-zcu-fav")
OUTPUT = ROOT / "outputs/lizard_local"
CONFIG = {
    "version": 1,
    "source_long_edge": 1024,
    "center_width_height": [0.72, 0.56],
    "body_width_height": [0.84, 0.66],
    "sam_code_commit": SAM_CODE_COMMIT,
    "prompts": ["Texas horned lizard", "lizard", "reptile"],
    "sam_mask_area_range": [0.08, 0.90],
    "mask_erosion_radius_at_512": 6,
}


def inner_box(box, fractions):
    x0, y0, x1, y1 = box
    dx = round((x1 - x0) * (1 - fractions[0]) / 2)
    dy = round((y1 - y0) * (1 - fractions[1]) / 2)
    return x0 + dx, y0 + dy, x1 - dx, y1 - dy


def get_crops(rgb, segmenter):
    height, width = rgb.shape[:2]
    center_box = inner_box((0, 0, width, height), CONFIG["center_width_height"])
    animal, details = segmenter.segment_animal(rgb, CONFIG["prompts"])
    area = float(animal.mean())
    low, high = CONFIG["sam_mask_area_range"]
    if (
        details["status"] == "sam_mask"
        and low <= area <= high
        and animal[height // 2, width // 2]
    ):
        body_box = inner_box(crop_box(animal, 0), CONFIG["body_width_height"])
        x0, y0, x1, y1 = body_box
        # Erode the full animal mask before slicing to keep crop edges distinct
        # from the silhouette and exclude keypoints spanning foreground and hand.
        radius = max(
            1, round(max(x1 - x0, y1 - y0) * CONFIG["mask_erosion_radius_at_512"] / 512)
        )
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1)
        )
        interior = cv2.erode(animal.astype("uint8"), kernel)[y0:y1, x0:x1]
    else:
        body_box = center_box
        x0, y0, x1, y1 = body_box
        interior = np.zeros((y1 - y0, x1 - x0), dtype="uint8")
        cx, cy = (x1 - x0) // 2, (y1 - y0) // 2
        cv2.ellipse(
            interior, (cx, cy), (round(0.86 * cx), round(0.91 * cy)), 0, 0, 360, 1, -1
        )
        details["status"] = "center_ellipse_fallback"
    x0, y0, x1, y1 = center_box
    center = rgb[y0:y1, x0:x1]
    x0, y0, x1, y1 = body_box
    body = rgb[y0:y1, x0:x1]
    return (
        center,
        body,
        interior,
        {
            **details,
            "center_box": list(center_box),
            "body_box": list(body_box),
            "resized_shape": list(rgb.shape[:2]),
            "sam_area_fraction": area,
            "interior_fraction": float(interior.mean()),
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint", type=Path, default=ROOT / "models/sam3.1_multiplex.pt"
    )
    args = parser.parse_args()
    with (DATA_ROOT / "metadata.csv").open(newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if row["dataset"] == DATASET]
    if not rows or any(row["split"] != "test" or row["identity"] for row in rows):
        raise ValueError(
            "Expected only unlabelled competition photos of Texas horned lizards"
        )
    output = OUTPUT / "crops"
    with args.checkpoint.open("rb") as handle:
        checkpoint_hash = hashlib.file_digest(handle, "sha256").hexdigest()
    config = {
        **CONFIG,
        "checkpoint_sha256": checkpoint_hash,
        "image_ids": [row["image_id"] for row in rows],
    }
    config_path = output / "config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError(
            "Existing lizard crops were built from a different configuration"
        )
    folders = ["center", "body", "body_mask"]
    for folder in folders:
        (output / folder).mkdir(parents=True, exist_ok=True)
    atomic_json(config_path, config)
    manifest_path = output / "manifest.json"
    records = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    segmenter = None
    cv2.setNumThreads(1)
    start = time.monotonic()
    for i, row in enumerate(rows, 1):
        source = (DATA_ROOT / row["path"]).resolve()
        image_id = row["image_id"]
        if not source.is_relative_to(DATA_ROOT) or not image_id.isdecimal():
            raise ValueError("Invalid lizard metadata")
        content = source.read_bytes()
        source_hash = hashlib.sha256(content).hexdigest()
        name = f"{image_id}.png"
        destinations = [output / folder / name for folder in folders]
        existing = records.get(image_id)
        if (
            existing
            and existing["source_sha256"] == source_hash
            and all(path.is_file() for path in destinations)
        ):
            continue
        if segmenter is None:
            segmenter = AnimalSegmenter(args.checkpoint)
        with Image.open(io.BytesIO(content)) as image:
            image = ImageOps.exif_transpose(image).convert("RGB")
            image.thumbnail((CONFIG["source_long_edge"],) * 2, Image.Resampling.LANCZOS)
            rgb = np.asarray(image)
        center, body, mask, details = get_crops(rgb, segmenter)
        if not center.size or not body.size or not mask.any():
            raise ValueError(f"Empty lizard crop for image {image_id}")
        for data, path in zip((center, body, mask * 255), destinations):
            Image.fromarray(data).save(path, compress_level=1)
        records[image_id] = {**details, "source_sha256": source_hash}
        if i % 32 == 0:
            atomic_json(manifest_path, records)
            print(
                f"LIZARD_CROPS {i}/{len(rows)} {time.monotonic() - start:.1f}s",
                flush=True,
            )
    atomic_json(manifest_path, records)
    count = sum(row["status"] == "sam_mask" for row in records.values())
    print(f"LIZARD_CROPS_COMPLETE {len(rows)} SAM={count}", flush=True)


if __name__ == "__main__":
    main()
