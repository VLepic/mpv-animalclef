"""Calibration isolation, sparse pair selection and augmentation boundaries."""

from dataclasses import asdict

import numpy as np
import pandas as pd
from PIL import Image
import torch

from lynx_experiments.fusion import (
    candidate_pairs,
    calibration_pairs,
    fit_calibration,
    calibrated_matrices,
    tune,
    predict,
)
from lynx_finetune.core import Config, configuration_payload, transforms


def data_and_scores():
    data = pd.DataFrame(
        {
            "image_id": [str(i) for i in range(9)],
            "dataset": ["LynxID2025"] * 9,
            "identity": ["a", "b", "a", "u", "u", "a", "v", "v", ""],
            "path": ["unused"] * 9,
            "orientation": ["left"] * 9,
            "role": [
                "gallery",
                "gallery",
                "tuning",
                "tuning",
                "tuning",
                "holdout",
                "holdout",
                "holdout",
                "competition_test",
            ],
        }
    )
    scores = np.full((9, 9), 0.05, dtype="float32")
    np.fill_diagonal(scores, 1)
    for a, b in [(0, 2), (3, 4), (0, 5), (6, 7)]:
        scores[a, b] = scores[b, a] = 0.95
    return data, scores


def test_candidates_have_no_cross_split_or_test_pairs():
    data, scores = data_and_scores()
    pairs = candidate_pairs(data, scores, 1)
    assert len(pairs) == len(set(map(tuple, pairs)))
    assert not (pairs == 8).any()
    for a, b in pairs:
        roles = {data.loc[a, "role"], data.loc[b, "role"]}
        assert not {"tuning", "holdout"}.issubset(roles)
        assert a != b
    assert [3, 4] in pairs.tolist() and [6, 7] in pairs.tolist()


def test_calibration_does_not_use_holdout_labels_or_scores():
    data, scores = data_and_scores()
    local = (scores > 0.5).astype("float32") * 30
    first, records = fit_calibration(data, scores, local)
    pairs = calibration_pairs(data)
    assert not np.isin(pairs, [5, 6, 7, 8]).any()
    data.loc[data.role.isin(["holdout", "competition_test"]), "identity"] = "CHANGED"
    scores[5:] = np.nan
    scores[:, 5:] = np.nan
    local[5:] = np.nan
    local[:, 5:] = np.nan
    second, again = fit_calibration(data, scores, local)
    assert records == again
    np.testing.assert_array_equal(
        first[0].predict(np.array([0.1, 0.7])), second[0].predict(np.array([0.1, 0.7]))
    )


def test_official_wildfusion_is_the_calibrated_mean():
    data, scores = data_and_scores()
    local = (scores > 0.5).astype("float32") * 30
    models, _ = fit_calibration(data, scores, local)
    matrices = calibrated_matrices(data, scores, local, models)
    valid = np.arange(8)
    expected = (
        models[0].predict(scores[:8, :8].ravel()).reshape(8, 8)
        + models[1].predict(local[:8, :8].ravel()).reshape(8, 8)
    ) / 2
    np.fill_diagonal(expected, 1)
    np.testing.assert_allclose(
        matrices["wildfusion"][np.ix_(valid, valid)], expected, atol=1e-6
    )


def test_isotonic_strict_ranking_survives_saved_score_matrices(tmp_path):
    from wildlife_tools.similarity.calibration import IsotonicCalibration

    for labels, left, right in [([0, 1, 0, 1], 1.0, 2.0), ([0, 0, 1, 1], 2.0, 3.0)]:
        calibration = IsotonicCalibration(interpolate=False, strict=True)
        calibration.fit(np.array([0.0, 1.0, 2.0, 3.0]), np.array(labels))
        data = pd.DataFrame({"role": ["gallery", "tuning", "holdout"]})
        scores = np.array([[0.0, left, right], [left, 0.0, 3.0], [right, 3.0, 0.0]])
        matrix = calibrated_matrices(data, scores, scores, [calibration, calibration])[
            "wildfusion"
        ]
        assert matrix.dtype == np.float64 and matrix[0, 1] < matrix[0, 2]
        expected = calibration.predict(np.array([left, right]))
        np.testing.assert_array_equal(matrix[0, 1:], expected)
        np.save(tmp_path / "scores.npy", matrix)
        restored = np.load(tmp_path / "scores.npy")
        assert restored[0, 1] < restored[0, 2]


def test_probability_threshold_selection_ignores_holdout():
    data, scores = data_and_scores()
    first, score, _ = tune(data, scores)
    scores[5:] = np.nan
    scores[:, 5:] = np.nan
    data.loc[data.role.eq("holdout"), "identity"] = "CHANGED"
    second, again, _ = tune(data, scores)
    assert first == second and score == again == 1


def test_prediction_keeps_the_same_known_and_unknown_queries():
    data, scores = data_and_scores()
    params, _, _ = tune(data, scores)
    measured, predictions = predict(data, scores, params)
    assert (
        measured["queries"] == 3
        and measured["known_queries"] == 1
        and measured["unknown_queries"] == 2
    )
    assert measured["ari"] == 1 and set(predictions.image_id) == {"5", "6", "7"}


def test_new_config_keeps_legacy_mild_signature_payload():
    old = asdict(Config())
    old.pop("augmentation_policy")
    assert configuration_payload(Config(**old)) == old
    assert (
        configuration_payload(Config(augmentation_policy="strong_v1"))[
            "augmentation_policy"
        ]
        == "strong_v1"
    )


def test_validation_preprocessing_is_identical_for_both_policies():
    image = Image.fromarray(
        np.random.default_rng(5).integers(0, 256, (90, 130, 3), dtype="uint8")
    )
    torch.testing.assert_close(
        transforms(False, "mild")(image),
        transforms(False, "strong_v1")(image),
        atol=0,
        rtol=0,
    )


def test_strong_augmentation_is_seeded_finite_and_does_not_mutate_source():
    array = np.random.default_rng(6).integers(0, 256, (90, 130, 3), dtype="uint8")
    image = Image.fromarray(array)
    transform = transforms(True, "strong_v1")
    torch.manual_seed(2026)
    first = transform(image)
    torch.manual_seed(2026)
    second = transform(image)
    torch.testing.assert_close(first, second, atol=0, rtol=0)
    assert (
        first.shape == (3, 384, 384)
        and torch.isfinite(first).all()
        and first.min() >= -1
        and first.max() <= 1
    )
    np.testing.assert_array_equal(np.asarray(image), array)
    assert not torch.equal(first, transform(image))


def test_aliked_padded_matching_matches_native_fp32_and_handles_empty_points():
    from lightglue import LightGlue
    from salamander.local import PaddedLightGlue

    torch.set_num_threads(2)
    rng = np.random.default_rng(19)
    descriptors = rng.normal(size=(3, 24, 128)).astype("float32")
    descriptors /= np.linalg.norm(descriptors, axis=2, keepdims=True)
    arrays = {
        "descriptors": descriptors,
        "keypoints": rng.uniform(5, 120, (3, 24, 2)).astype("float32"),
        "sizes": np.full((3, 2), 128, dtype="float32"),
        "counts": np.array([13, 20, 0]),
    }
    matcher = LightGlue(
        features="aliked",
        depth_confidence=-1,
        width_confidence=-1,
        mp=False,
        flash=False,
    )
    engine = PaddedLightGlue(
        arrays, model=matcher, device="cpu", amp=False, flash=False
    )
    assert len(engine.verify_against_upstream([(0, 1)])) == 1
    single, _ = engine.probabilities([0], [1])
    batched, _ = engine.probabilities([0, 0], [1, 2])
    torch.testing.assert_close(single[0], batched[0], atol=1e-5, rtol=1e-5)
    assert not batched[1].any() and not batched[0, 13:].any()
