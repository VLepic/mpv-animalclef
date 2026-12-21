import numpy as np
import pandas as pd
import pytest

from salamander.evaluation import Thresholds
from salamander.submission import competition_pairs, merge_only_salamanders, predict_competition


def test_competition_uses_all_train_references_and_all_query_pairs():
    data = pd.DataFrame({"split": ["train", "test", "train", "test", "train"],
                         "role": ["gallery", "competition_test", "tuning", "competition_test", "holdout"]})
    pairs = {tuple(pair) for pair in competition_pairs(data).tolist()}
    assert pairs == {(1, 0), (1, 2), (1, 4), (3, 0), (3, 2), (3, 4), (1, 3)}


def test_prediction_restores_train_gallery_and_handles_unknown_without_test_labels():
    data = pd.DataFrame({
        "image_id": ["ga", "gb", "qa", "u1", "u2"], "identity": ["a", "b", "", "", ""],
        "split": ["train", "train", "test", "test", "test"],
        "role": ["gallery", "holdout", "competition_test", "competition_test", "competition_test"],
        "dataset": ["SalamanderID2025"]*5, "orientation": ["top"]*5,
    })
    scores = np.zeros((5, 5), dtype="float32")
    scores[2, 1] = scores[1, 2] = 80  # b used to be holdout; now a valid reference
    scores[3, 4] = scores[4, 3] = 40
    predictions = predict_competition(data, scores, Thresholds(48, 24, 256))
    assert predictions.loc[2, "nearest_identity"] == "b"
    assert predictions.loc[2, "cluster"] == "cluster_SalamanderID2025_known_b"
    assert predictions.loc[3, "cluster"] == predictions.loc[4, "cluster"]
    assert not predictions.loc[3:, "accepted_known"].any()
    assert data.loc[1, "role"] == "holdout"


def merge_fixture():
    metadata = pd.DataFrame({"image_id": ["001", "002", "003", "004"], "split": ["test"]*4,
                             "dataset": ["SalamanderID2025", "LynxID2025", "SalamanderID2025", "SeaTurtleID2022"]})
    sample = pd.DataFrame({"image_id": ["004", "001", "002", "003"], "cluster": ["example"]*4})
    baseline = pd.DataFrame({"image_id": sample.image_id, "cluster": ["cluster_SeaTurtleID2022_a", "cluster_SalamanderID2025_a", "cluster_LynxID2025_z", "cluster_SalamanderID2025_b"]})
    replacement = pd.DataFrame({"image_id": ["003", "001"], "cluster": ["cluster_SalamanderID2025_new_1", "cluster_SalamanderID2025_new_1"]})
    return metadata, sample, baseline, replacement


def test_merge_preserves_other_datasets_and_leading_zero_ids():
    metadata, sample, baseline, replacement = merge_fixture()
    before = baseline.copy(deep=True)
    result = merge_only_salamanders(metadata, sample, baseline, replacement)
    assert result.image_id.tolist() == ["004", "001", "002", "003"]
    assert result.cluster.tolist() == ["cluster_SeaTurtleID2022_a", "cluster_SalamanderID2025_new_1", "cluster_LynxID2025_z", "cluster_SalamanderID2025_new_1"]
    pd.testing.assert_frame_equal(before, baseline)


def test_merge_rejects_missing_extra_duplicate_or_wrong_species_predictions():
    metadata, sample, baseline, replacement = merge_fixture()
    for invalid in [replacement.iloc[:1], pd.concat([replacement, replacement.iloc[:1]]), replacement.assign(image_id=["002", "001"])]:
        with pytest.raises(ValueError, match="exactly the salamander"):
            merge_only_salamanders(metadata, sample, baseline, invalid)
    replacement.loc[0, "cluster"] = "cluster_LynxID2025_wrong"
    with pytest.raises(ValueError, match="prefix"):
        merge_only_salamanders(metadata, sample, baseline, replacement)
