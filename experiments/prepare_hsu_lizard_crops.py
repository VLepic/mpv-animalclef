"""Prepare tight, mask-zeroed Texas horned lizard crops in the SAM environment."""

from __future__ import annotations

import argparse
import csv
import fcntl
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
from salamander.segmentation import SAM_CODE_COMMIT, atomic_json
from tools.prepare_lizard_crops import DATA_ROOT, DATASET, inner_box

OUTPUT = ROOT / "experiments/results/07_lizard_hsu_graph"
PROMPTS = ("horned lizard", "Texas horned lizard", "lizard", "reptile")
SOURCE_SIZE = 1024


def masked_crop(rgb, mask, details):
    if mask.shape != rgb.shape[:2] or not mask.any():
        raise ValueError("Invalid SAM mask")
    if details["status"] != "sam_mask":
        height, width = mask.shape
        x0, y0, x1, y1 = inner_box((0, 0, width, height), (0.72, 0.56))
        crop_mask = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
        center = crop_mask.shape[1] // 2, crop_mask.shape[0] // 2
        axes = round(0.86 * center[0]), round(0.91 * center[1])
        cv2.ellipse(crop_mask, center, axes, 0, 0, 360, 1, -1)
        details["status"] = "center_ellipse_fallback"
    else:
        y, x = np.nonzero(mask)
        x0, y0, x1, y1 = int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1
        crop_mask = mask[y0:y1, x0:x1].astype(np.uint8)
    cropped = rgb[y0:y1, x0:x1].copy()
    cropped[crop_mask == 0] = 0
    return cropped, crop_mask * 255, [x0, y0, x1, y1]


def run(output, checkpoint):
    started = time.monotonic()
    with (DATA_ROOT / "metadata.csv").open(newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if row["dataset"] == DATASET]
    if not rows or any(row["split"] != "test" or row["identity"] for row in rows):
        raise ValueError("Expected unlabelled competition photos")
    with checkpoint.open("rb") as handle:
        checkpoint_hash = hashlib.file_digest(handle, "sha256").hexdigest()
    config = {
        "version": 1,
        "model": "SAM 3.1",
        "sam_code_commit": SAM_CODE_COMMIT,
        "checkpoint_sha256": checkpoint_hash,
        "prompts": list(PROMPTS),
        "source_size": SOURCE_SIZE,
        "image_ids": [row["image_id"] for row in rows],
    }
    for folder in ("body", "body_mask"):
        (output / folder).mkdir(exist_ok=True, parents=True)
    manifest = output / "manifest.json"
    records = {}
    if manifest.exists():
        saved = json.loads(manifest.read_text())
        if saved["config"] != config:
            raise ValueError("Existing crops use a different configuration")
        records = saved["images"]
    segmenter = None
    cv2.setNumThreads(1)
    for index, row in enumerate(rows, 1):
        image_id = row["image_id"]
        source = (DATA_ROOT / row["path"]).resolve()
        if not image_id.isdecimal() or not source.is_relative_to(DATA_ROOT):
            raise ValueError("Invalid lizard metadata")
        content = source.read_bytes()
        source_hash = hashlib.sha256(content).hexdigest()
        paths = [
            output / folder / f"{image_id}.png" for folder in ("body", "body_mask")
        ]
        if records.get(image_id, {}).get("source_sha256") == source_hash and all(
            path.is_file() for path in paths
        ):
            continue
        if segmenter is None:
            segmenter = AnimalSegmenter(checkpoint)
        with Image.open(io.BytesIO(content)) as image:
            image = ImageOps.exif_transpose(image).convert("RGB")
            image.thumbnail((SOURCE_SIZE, SOURCE_SIZE), Image.Resampling.LANCZOS)
            rgb = np.asarray(image)
        mask, details = segmenter.segment_animal(rgb, PROMPTS)
        crop, crop_mask, box = masked_crop(rgb, mask, details)
        for data, path in zip((crop, crop_mask), paths, strict=True):
            temporary = path.with_suffix(".tmp")
            Image.fromarray(data).save(temporary, format="PNG", compress_level=1)
            temporary.replace(path)
        records[image_id] = {
            **details,
            "source_sha256": source_hash,
            "crop_box": box,
            "source_shape": list(rgb.shape[:2]),
            "mask_fraction": float(mask.mean()),
        }
        if index % 16 == 0:
            atomic_json(manifest, {"config": config, "images": records})
            print(
                f"HSU_CROPS {index}/{len(rows)} {time.monotonic() - started:.1f}s",
                flush=True,
            )
    if set(records) != set(config["image_ids"]):
        raise ValueError("Incomplete crop manifest")
    atomic_json(manifest, {"config": config, "images": records})
    print(
        f"HSU_CROPS_COMPLETE {len(records)} {time.monotonic() - started:.1f}s",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint", type=Path, default=ROOT / "models/sam3.1_multiplex.pt"
    )
    args = parser.parse_args()
    OUTPUT.mkdir(exist_ok=True, parents=True)
    with (OUTPUT / "crops.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(OUTPUT / "crops", args.checkpoint)


if __name__ == "__main__":
    main()
