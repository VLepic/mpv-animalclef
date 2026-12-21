"""Protect source data and the geometry of SAM cutouts."""

import hashlib

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from animal_ablation.pipeline import verify_masks
from animal_ablation.segmentation import choose_animal_mask, pilot_rows


def test_generic_selection_accepts_frame_filling_heads_and_rejects_tiny_noise():
    tiny = np.zeros((100, 100), dtype=bool)
    tiny[0, 0] = True
    full = np.ones((100, 100), dtype=bool)
    mask, score, count = choose_animal_mask([tiny, full], [.99, .8])
    assert mask.all() and score == .8 and count == 1
    assert choose_animal_mask([tiny], [.99]) is None


def test_pilot_cannot_select_holdout_or_hidden_test():
    rows = [{"image_id": f"{role}-{view}-{i}", "role": role, "orientation": view}
        for role in ["gallery", "tuning", "holdout", "competition_test"]
        for view in ["left", "right", ""] for i in range(6)]
    chosen = pilot_rows(rows, 9)
    assert len(chosen) == 9 and all(row["role"] == "gallery" for row in chosen)
    assert chosen == pilot_rows(rows, 9)


def test_mask_integrity_detects_changed_foreground_and_source(tmp_path):
    import json

    raw = tmp_path / "raw"
    root = tmp_path / "processed"
    raw.mkdir()
    root.mkdir()
    original = np.full((20, 30, 3), 140, dtype="uint8")
    mask = np.zeros((20, 30), dtype="uint8")
    mask[5:15, 7:23] = 255
    Image.fromarray(original).save(raw / "input.png")
    Image.fromarray(mask).save(root / "mask.png")
    masked = original.copy()
    masked[mask == 0] = 0
    Image.fromarray(masked).save(root / "rgb.png")
    source_hash = hashlib.sha256((raw / "input.png").read_bytes()).hexdigest()
    record = {"image_id": "one", "source_sha256": source_hash, "mask_path": "mask.png",
        "rgb_path": "rgb.png", "crop_box": [0, 0, 30, 20]}
    (root / "records.json").write_text(json.dumps([record]))
    data = pd.DataFrame({"image_id": ["one"], "path": ["input.png"], "dataset": ["LynxID2025"]})
    manifest = {"root": str(root), "status": "complete", "signature": "test"}
    _, result = verify_masks(data, raw, tmp_path, manifest)
    assert result["status"] == "passed"
    masked[8, 10] = 0
    Image.fromarray(masked).save(root / "rgb.png")
    with pytest.raises(ValueError, match="Foreground or black background"):
        verify_masks(data, raw, tmp_path, manifest)
    Image.fromarray(np.zeros_like(original)).save(raw / "input.png")
    with pytest.raises(ValueError, match="Source changed"):
        verify_masks(data, raw, tmp_path, manifest)
