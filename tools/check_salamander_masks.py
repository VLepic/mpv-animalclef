"""Verify source hashes, exact black background, crops and binary spot alignment."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from baseline.features import write_json  # noqa: E402


def check(data_root, output):
    import pandas as pd

    manifest = json.loads((output/"segmentation_manifest.json").read_text())
    root = Path(manifest["root"])
    rows = pd.read_csv(output/"input_rows.csv", dtype="string").set_index("image_id")
    records = json.loads((root/"records.json").read_text())
    if manifest["status"] != "complete" or len(records) != len(rows):
        raise ValueError("Cannot verify incomplete segmentation")
    checked = 0
    for record in records:
        content = (data_root/rows.loc[record["image_id"], "path"]).read_bytes()
        if hashlib.sha256(content).hexdigest() != record["source_sha256"]:
            raise ValueError(f"Source changed: {record['image_id']}")
        with Image.open(io.BytesIO(content)) as image:
            original = np.asarray(image.convert("RGB"))
        with Image.open(root/record["mask_path"]) as image:
            mask = np.asarray(image) > 0
        if mask.shape != original.shape[:2] or not mask.any():
            raise ValueError(f"Invalid full-size mask: {record['image_id']}")
        x0, y0, x1, y1 = record["crop_box"]
        cropped_mask = mask[y0:y1, x0:x1]
        expected = original[y0:y1, x0:x1].copy()
        expected[~cropped_mask] = 0
        with Image.open(root/record["rgb_path"]) as image:
            rgb = np.asarray(image.convert("RGB"))
        with Image.open(root/record["spot_path"]) as image:
            spots = np.asarray(image)
        if not np.array_equal(expected, rgb):
            raise ValueError(f"RGB foreground or black background changed: {record['image_id']}")
        if spots.shape != cropped_mask.shape or not set(np.unique(spots)).issubset({0, 255}) or (spots[~cropped_mask] > 0).any():
            raise ValueError(f"Invalid or misaligned yellow pattern: {record['image_id']}")
        checked += 1
        if checked % 256 == 0:
            print("MASK_PIXEL_CHECK", checked, flush=True)
    result = {"status": "passed", "checked_images": checked, "source_sha256_unchanged": True,
              "foreground_pixels_preserved": True, "background_exactly_black": True,
              "binary_spots_inside_body": True, "segmentation_signature": manifest["signature"],
              "note": "Checks file/pixel integrity; semantic mask quality requires annotated masks."}
    write_json(output/"mask_integrity.json", result)
    print(json.dumps(result), flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("/data/animal-clef-26-zcu-fav"))
    parser.add_argument("--output", type=Path, default=Path("/workspace/outputs/salamander_ablation"))
    args = parser.parse_args()
    check(args.data_root, args.output)
