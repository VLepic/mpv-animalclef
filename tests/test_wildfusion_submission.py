"""Submission isolation, candidate coverage and parity with the validated rule."""

import numpy as np
import pandas as pd
import pytest

from baseline.evaluation import Parameters
from lynx_experiments.fusion import predict
from lynx_experiments.submission import (
    competition_pairs,
    predict_competition,
    merge_only_lynxes,
    fused_competition_scores,
)


def competition_fixture():
    data = pd.DataFrame(
        {
            "image_id": [str(i) for i in range(6)],
            "identity": ["a", "b", "", "", "", ""],
            "dataset": ["LynxID2025"] * 6,
            "path": ["unused"] * 6,
            "orientation": ["left"] * 6,
            "split": ["train", "train", "test", "test", "test", "test"],
            "role": [
                "gallery",
                "holdout",
                "competition_test",
                "competition_test",
                "competition_test",
                "competition_test",
            ],
        }
    )
    scores = np.full((6, 6), 0.01, dtype="float64")
    np.fill_diagonal(scores, 1)
    for a, b in [(1, 2), (3, 4)]:
        scores[a, b] = scores[b, a] = 0.9
    return data, scores


def test_competition_restores_all_train_rows_and_does_not_score_test_labels():
    data, scores = competition_fixture()
    result = predict_competition(data, scores, Parameters(5, 0.4, 0.075))
    assert len(result) == 4 and result.loc[2, "cluster"] == "cluster_LynxID2025_known_b"
    assert (
        result.loc[3, "cluster"] == result.loc[4, "cluster"] != result.loc[5, "cluster"]
    )
    assert not result.loc[3:, "accepted_known"].any()
    assert "ari" not in result.columns and data.loc[1, "role"] == "holdout"
    changed = data.copy()
    changed.loc[changed.split.eq("test"), "identity"] = "UNUSED"
    pd.testing.assert_frame_equal(
        result, predict_competition(changed, scores, Parameters(5, 0.4, 0.075))
    )


def test_competition_prediction_matches_validation_decision_rule():
    data, scores = competition_fixture()
    validation = data.copy()
    validation["role"] = np.where(validation.split.eq("train"), "gallery", "holdout")
    validation.loc[2:, "identity"] = ["b", "x", "x", "y"]
    parameters = Parameters(3, 0.4, 0.075)
    _, expected = predict(validation, scores, parameters)
    result = predict_competition(data, scores, parameters)
    for name in ["cluster", "nearest_image_id", "confidence", "accepted_known"]:
        assert result[name].tolist() == expected[name].tolist()


def test_competition_pairs_include_test_gallery_and_test_test_but_not_gallery_gallery():
    data, scores = competition_fixture()
    pairs = competition_pairs(data, scores, budget=1)
    assert len(pairs) == len(set(map(tuple, pairs)))
    assert [1, 2] in pairs.tolist() and [3, 4] in pairs.tolist()
    assert all(a != b and not (a < 2 and b < 2) for a, b in pairs)
    assert set(pairs.ravel()) == set(range(6))


def test_competition_fusion_uses_native_float64_calibrated_mean():
    class Calibration:
        def predict(self, x):
            return x / 2 + np.finfo("float64").eps * x

    data, scores = competition_fixture()
    local = scores * 0.3
    result = fused_competition_scores(
        data, scores, local, [Calibration(), Calibration()]
    )
    expected = (Calibration().predict(scores) + Calibration().predict(local)) / 2
    np.testing.assert_array_equal(result[2:, :2], expected[2:, :2])
    assert result.dtype == np.float64 and np.isnan(result[0, 1])


def merge_fixture():
    metadata = pd.DataFrame(
        {
            "image_id": ["001", "002", "003", "004", "005"],
            "split": ["test"] * 5,
            "dataset": [
                "LynxID2025",
                "SalamanderID2025",
                "LynxID2025",
                "SeaTurtleID2022",
                "TexasHornedLizards",
            ],
        }
    )
    sample = pd.DataFrame(
        {"image_id": ["004", "001", "005", "002", "003"], "cluster": ["example"] * 5}
    )
    previous = pd.DataFrame(
        {
            "image_id": sample.image_id,
            "cluster": [
                "cluster_SeaTurtleID2022_a",
                "cluster_LynxID2025_a",
                "cluster_TexasHornedLizards_b",
                "cluster_SalamanderID2025_z",
                "cluster_LynxID2025_b",
            ],
        }
    )
    replacement = pd.DataFrame(
        {"image_id": ["003", "001"], "cluster": ["cluster_LynxID2025_new_1"] * 2}
    )
    return metadata, sample, previous, replacement


def test_merge_preserves_all_other_species_order_leading_zeros_and_source():
    metadata, sample, previous, replacement = merge_fixture()
    original = previous.copy(deep=True)
    result = merge_only_lynxes(metadata, sample, previous, replacement)
    assert result.image_id.tolist() == sample.image_id.tolist()
    assert result.cluster.tolist() == [
        "cluster_SeaTurtleID2022_a",
        "cluster_LynxID2025_new_1",
        "cluster_TexasHornedLizards_b",
        "cluster_SalamanderID2025_z",
        "cluster_LynxID2025_new_1",
    ]
    pd.testing.assert_frame_equal(original, previous)


def test_merge_rejects_incomplete_duplicate_wrong_species_and_wrong_prefix():
    metadata, sample, previous, replacement = merge_fixture()
    for invalid in [
        replacement.iloc[:1],
        pd.concat([replacement, replacement.iloc[:1]]),
        replacement.assign(image_id=["002", "001"]),
    ]:
        with pytest.raises(ValueError, match="exactly the lynx"):
            merge_only_lynxes(metadata, sample, previous, invalid)
    replacement.loc[0, "cluster"] = "cluster_SalamanderID2025_wrong"
    with pytest.raises(ValueError, match="prefix"):
        merge_only_lynxes(metadata, sample, previous, replacement)


def test_competition_missing_scores_are_rejected():
    data, scores = competition_fixture()
    scores[2, 0] = np.nan
    with pytest.raises(ValueError, match="Missing competition"):
        predict_competition(data, scores, Parameters(5, 0.4, 0.075))
