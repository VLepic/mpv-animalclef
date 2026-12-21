"""Protect frozen validation, mask geometry and padded local matching."""

import numpy as np
import pandas as pd
import pytest

from salamander.data import required_pairs
from salamander.evaluation import Thresholds, evaluate, tune
from salamander.segmentation import crop_box, isolate_spots


def toy_data():
    data = pd.DataFrame({
        "image_id": ["ga", "gb", "ta", "tu1", "tu2", "ha", "hu1", "hu2", "hidden"],
        "identity": ["a", "b", "a", "c", "c", "a", "d", "d", ""],
        "role": ["gallery", "gallery", "tuning", "tuning", "tuning", "holdout", "holdout", "holdout", "competition_test"],
        "orientation": ["top"]*9,
    })
    scores = np.full((9, 9), .1, dtype="float32")
    np.fill_diagonal(scores, 1)
    for i, j in [(0, 2), (3, 4), (0, 5), (6, 7)]:
        scores[i, j] = scores[j, i] = .95
    return data, scores


def test_exhaustive_pairs_and_no_cross_split_edges():
    data, _ = toy_data()
    pairs = required_pairs(data)
    actual = {tuple(pair) for pair in pairs.tolist()}
    for query in [2, 3, 4, 5, 6, 7]:
        for gallery in [0, 1]:
            assert (query, gallery) in actual
    assert (3, 4) in actual and (6, 7) in actual
    assert not any(8 in pair for pair in actual)
    assert not any(data.loc[a, "role"] == "tuning" and data.loc[b, "role"] == "holdout" for a, b in actual)
    assert len(actual) == len(pairs)


def test_holdout_and_test_labels_do_not_influence_tuning():
    data, scores = toy_data()
    first, _ = tune(data, scores, "cosine")
    data.loc[data.role.isin(["holdout", "competition_test"]), "identity"] = "CHANGED"
    scores[5:, :] = np.nan
    scores[:, 5:] = np.nan
    second, _ = tune(data, scores, "cosine")
    assert first == second


def test_known_and_discovery_metrics_use_same_queries():
    data, scores = toy_data()
    metrics, predictions = evaluate(data, scores, Thresholds(.8, .8, 1), kind="cosine")
    assert metrics["ari"] == 1 and metrics["known_top1_accuracy"] == 1
    assert metrics["queries"] == 3 and metrics["known_queries"] == 1
    assert metrics["unknown_queries"] == 2
    assert predictions.image_id.tolist() == ["ha", "hu1", "hu2"]
    assert predictions.loc[6, "cluster"] == predictions.loc[7, "cluster"]


def test_zero_local_matches_are_not_a_successful_random_tie():
    data, scores = toy_data()
    scores[:] = 0
    metrics, predictions = evaluate(data, scores, Thresholds(1, 1, 256), kind="matches")
    assert metrics["known_top1_accuracy"] == 0
    assert metrics["known_recall_at5_images"] == 0
    assert metrics["no_positive_local_match_queries"] == 3
    assert not predictions.accepted_known.any()


def test_spots_stay_inside_body_and_rgb_crop_geometry():
    rgb = np.zeros((60, 90, 3), dtype="uint8")
    mask = np.zeros((60, 90), dtype=bool)
    mask[10:50, 10:60] = True
    rgb[20:30, 20:32] = [255, 220, 0]
    rgb[20:30, 75:85] = [255, 220, 0]  # yellow background must be discarded
    spots, threshold = isolate_spots(rgb, mask)
    assert spots[24, 25] and not spots[24, 80]
    assert not spots[~mask].any()
    assert 135 <= threshold <= 255
    x0, y0, x1, y1 = crop_box(mask)
    assert x0 <= 10 and x1 >= 60 and y0 <= 10 and y1 >= 50
    with pytest.raises(ValueError, match="empty"):
        crop_box(np.zeros_like(mask))


def test_padded_lightglue_matches_unpadded_reference_and_masks_empty():
    import torch
    from salamander.local import PaddedLightGlue

    torch.set_num_threads(2)
    rng = np.random.default_rng(42)
    descriptors = rng.normal(size=(4, 32, 256)).astype("float32")
    descriptors /= np.linalg.norm(descriptors, axis=2, keepdims=True)
    arrays = {
        "descriptors": descriptors,
        "keypoints": rng.uniform(5, 120, (4, 32, 2)).astype("float32"),
        "sizes": np.full((4, 2), 128, dtype="float32"),
        "counts": np.array([17, 25, 3, 0]),
    }
    engine = PaddedLightGlue(arrays, device="cpu", amp=False, flash=False)
    assert len(engine.verify_against_upstream([(0, 1), (1, 2)])) == 2
    single, _ = engine.probabilities([0], [1])
    batch, _ = engine.probabilities([0, 1, 0], [1, 2, 3])
    torch.testing.assert_close(single[0], batch[0], atol=1e-5, rtol=1e-5)
    assert not batch[2].any()
    assert not batch[0, 17:].any()
