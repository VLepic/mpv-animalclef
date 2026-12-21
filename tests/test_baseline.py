"""Guard the evaluation boundaries and submission contract, without a GPU/model."""

import numpy as np
import pandas as pd
import pytest

from baseline.evaluation import (
    Parameters, make_splits, make_submission,
    neighbor_table, predict_queries, score_submission, vote_neighbors,
)
from baseline.features import FeatureConfig, cache_signature


def labelled_data():
    rows = []
    for dataset in ["a", "b"]:
        for identity in range(15):
            for encounter in range(5):
                for image in range(2):
                    rows.append({
                        "image_id": f"{dataset}_{identity}_{encounter}_{image}",
                        "identity": f"id_{identity}", "dataset": dataset, "split": "train",
                        "date": f"2020-01-{encounter+1:02d}", "path": f"{len(rows)}.jpg",
                    })
    rows.append({"image_id": "unlabelled_test", "identity": "", "dataset": "c", "split": "test", "date": "", "path": "test.jpg"})
    metadata = pd.DataFrame(rows)
    embeddings = np.random.default_rng(12).normal(size=(len(rows), 16)).astype("float32")
    embeddings /= np.linalg.norm(embeddings, axis=1, keepdims=True)
    return metadata, embeddings


def test_encounters_duplicates_and_unknown_identities_do_not_leak():
    metadata, embeddings = labelled_data()
    # Exact duplicate across two different dates must merge the encounters.
    embeddings[2] = embeddings[0]
    splits = make_splits(metadata, embeddings)
    assert splits.image_id.is_unique
    assert splits.loc[metadata.split.eq("test"), "role"].eq("competition_test").all()
    assert splits.loc[0, "role"] == splits.loc[2, "role"]
    assert splits.groupby(["dataset", "identity", "date"]).role.nunique().max() == 1
    for _, data in splits[splits.split.eq("train")].groupby("dataset"):
        gallery = set(data.loc[data.role.eq("gallery"), "identity"])
        tuning_new = set(data.loc[data.role.eq("tuning"), "identity"]) - gallery
        holdout_new = set(data.loc[data.role.eq("holdout"), "identity"]) - gallery
        assert tuning_new and holdout_new
        assert tuning_new.isdisjoint(holdout_new)
    pd.testing.assert_frame_equal(splits, make_splits(metadata, embeddings))


def test_hidden_test_identity_cannot_change_splits():
    metadata, embeddings = labelled_data()
    first = make_splits(metadata, embeddings)
    metadata.loc[metadata.split.eq("test"), "identity"] = "DO_NOT_USE_FOR_TUNING"
    second = make_splits(metadata, embeddings)
    pd.testing.assert_series_equal(first.role, second.role)


def test_knn_rejection_and_discovery_keep_dataset_boundaries():
    # Dataset B has a visually identical gallery image with a different identity.
    m = pd.DataFrame([
        {"image_id": "ga", "dataset": "a", "identity": "known_a", "path": "ga.jpg"},
        {"image_id": "gb", "dataset": "b", "identity": "known_b", "path": "gb.jpg"},
        {"image_id": "qa", "dataset": "a", "identity": "known_a", "path": "qa.jpg"},
        {"image_id": "u1", "dataset": "a", "identity": "new", "path": "u1.jpg"},
        {"image_id": "u2", "dataset": "a", "identity": "new", "path": "u2.jpg"},
        {"image_id": "c1", "dataset": "c", "identity": "", "path": "c1.jpg"},
    ])
    x = np.array([[1, 0], [1, 0], [1, 0], [0, 1], [0, 1], [-1, 0]], dtype="float32")
    params = Parameters(k=1, known_min_cosine=.8, cluster_min_cosine=.8)
    prediction, _ = predict_queries(m.iloc[:2], m.iloc[2:], x, {"a": params}, params)
    assert prediction.loc[2, "matched_identity"] == "known_a"
    assert prediction.loc[3, "cluster"] == prediction.loc[4, "cluster"]
    assert prediction.loc[3, "cluster"].startswith("cluster_a_new_")
    assert prediction.loc[5, "cluster"].startswith("cluster_c_new_")
    assert not prediction.loc[5, "known_match"]


def test_weighted_knn_and_known_anchor_clusters():
    gallery = pd.DataFrame({"identity": ["a", "b", "b"]})
    similarity = np.array([[.9, .89, .88]])
    indices = np.array([[0, 1, 2]])
    one, _ = vote_neighbors(gallery, similarity, indices, 1)
    three, confidence = vote_neighbors(gallery, similarity, indices, 3)
    assert one.tolist() == ["a"] and three.tolist() == ["b"]
    assert confidence[0] == .89
    empty = gallery.iloc[:0]
    sim, ind = neighbor_table(empty, pd.DataFrame(index=[0]), np.ones((1, 2)))
    assert sim.shape == ind.shape == (1, 0)


def test_submission_preserves_sample_order_and_leading_zero_ids(tmp_path):
    metadata = pd.DataFrame({"image_id": ["001", "002", "003"], "split": ["test"] * 3, "dataset": ["a"] * 3})
    sample = pd.DataFrame({"image_id": ["003", "001", "002"], "cluster": ["example"] * 3})
    predictions = pd.DataFrame({"image_id": ["002", "003", "001"], "cluster": ["cluster_a_x", "cluster_a_y", "cluster_a_x"]})
    submission = make_submission(metadata, sample, predictions)
    assert submission.image_id.tolist() == ["003", "001", "002"]
    assert submission.cluster.tolist() == ["cluster_a_y", "cluster_a_x", "cluster_a_x"]
    predictions.to_csv(tmp_path / "prediction.csv", index=False)
    # Cluster strings differ but grouping is exactly the same.
    pd.DataFrame({"image_id": ["001", "002", "003"], "identity": ["id1", "id1", "id2"]}).to_csv(tmp_path / "truth.csv", index=False)
    score = score_submission(tmp_path / "prediction.csv", tmp_path / "truth.csv", metadata, sample, tmp_path)
    assert score["global_ari"] == 1
    with pytest.raises(ValueError, match="format example"):
        score_submission(tmp_path / "prediction.csv", tmp_path / "sample_submission.csv", metadata, sample, tmp_path)
    with pytest.raises(ValueError, match="missing, duplicated or extra"):
        make_submission(metadata, sample, predictions.iloc[:2])
    wrong = predictions.copy()
    wrong.loc[0, "cluster"] = "cluster_b_x"
    with pytest.raises(ValueError, match="prefix"):
        make_submission(metadata, sample, wrong)


def test_cache_is_invalidated_by_model_transform_or_row_order():
    metadata, _ = labelled_data()
    original = cache_signature(metadata, FeatureConfig())
    assert original != cache_signature(metadata.iloc[::-1], FeatureConfig())
    assert original != cache_signature(metadata, FeatureConfig(precision="fp32"))
    assert original != cache_signature(metadata, FeatureConfig(revision="different"))
