"""Official WildFusion calibration/mean with a reproducible sparse local budget."""

from __future__ import annotations

from dataclasses import asdict

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.metrics import adjusted_rand_score

from baseline.evaluation import Parameters, clustering_metrics, vote_neighbors

PROBABILITY_THRESHOLDS = [
    0.001,
    0.002,
    0.005,
    0.01,
    0.02,
    0.03,
    0.05,
    0.075,
    0.1,
    0.15,
    0.2,
    0.25,
    0.3,
    0.4,
    0.5,
    0.6,
    0.7,
    0.8,
    0.9,
    0.95,
]


def candidate_pairs(data, scores, budget=100):
    if budget < 1:
        raise ValueError("Candidate budget must be positive")
    gallery = data.index[data.role.eq("gallery")].to_numpy()
    pairs = []
    for role in ["tuning", "holdout"]:
        query = data.index[data.role.eq(role)].to_numpy()
        for targets, self_pairs in [(gallery, False), (query, True)]:
            values = np.array(scores[np.ix_(query, targets)], copy=True)
            if not np.isfinite(values).all():
                raise ValueError(
                    "Candidate selection requires finite validation scores"
                )
            if self_pairs:
                np.fill_diagonal(values, -np.inf)
            k = min(budget, len(targets) - int(self_pairs))
            if k < 1:
                continue
            order = np.argsort(-values, axis=1, kind="stable")[:, :k]
            left, right = np.repeat(query, k), targets[order.ravel()]
            pairs.append(np.sort(np.column_stack([left, right]), axis=1))
    return np.unique(np.concatenate(pairs), axis=0).astype("int32")


def calibration_pairs(data):
    gallery = data.index[data.role.eq("gallery")].to_numpy()
    query = data.index[data.role.eq("tuning")].to_numpy()
    qg = np.column_stack([np.repeat(query, len(gallery)), np.tile(gallery, len(query))])
    i, j = np.triu_indices(len(query), k=1)
    return np.concatenate([qg, np.column_stack([query[i], query[j]])]).astype("int32")


def fit_calibration(data, global_scores, local_scores):
    matrices = {"megadescriptor": global_scores, "aliked_lightglue": local_scores}
    calibrators, records = fit_score_calibrations(data, matrices)
    return list(calibrators.values()), records


def fit_score_calibrations(data, matrices):
    from wildlife_tools.similarity.calibration import IsotonicCalibration

    pairs = calibration_pairs(data)
    labels = data.identity.to_numpy(dtype=str)
    hits = (labels[pairs[:, 0]] == labels[pairs[:, 1]]).astype("int8")
    if len(np.unique(hits)) != 2:
        raise ValueError("Calibration needs positive and negative tuning pairs")
    models, records = {}, {}
    for name, matrix in matrices.items():
        values = np.asarray(matrix[pairs[:, 0], pairs[:, 1]], dtype="float64")
        if not np.isfinite(values).all():
            raise ValueError("Calibration has missing scores")
        calibration = IsotonicCalibration(interpolate=False, strict=True)
        calibration.fit(values, hits)
        models[name] = calibration
        records[name] = {
            "x": calibration.calibration.X_thresholds_.tolist(),
            "y": calibration.calibration.y_thresholds_.tolist(),
            "interpolate": False,
            "strict": True,
            "pairs": len(pairs),
            "positive_pairs": int(hits.sum()),
        }
    return models, records


class CachedPipeline:
    def __init__(self, matrix, calibration):
        self.matrix, self.calibration = matrix, calibration

    def __call__(self, dataset0, dataset1, pairs=None):
        values = np.asarray(self.matrix[np.ix_(dataset0, dataset1)], dtype="float64")
        flat = self.calibration.predict(values.ravel())
        return flat.reshape(values.shape)


def calibrated_matrices(data, global_scores, local_scores, models):
    from wildlife_tools.similarity.wildfusion import WildFusion

    valid = data.index[data.role.ne("competition_test")].to_numpy()
    global_pipeline, local_pipeline = (
        CachedPipeline(global_scores, models[0]),
        CachedPipeline(local_scores, models[1]),
    )
    official = WildFusion(calibrated_pipelines=[global_pipeline, local_pipeline])
    outputs = {}
    for name, values in [
        ("calibrated_md", global_pipeline(valid, valid)),
        ("wildfusion", official(valid, valid)),
    ]:
        # IsotonicCalibration.strict adds float64 epsilon to preserve ranking.
        # Storing as float32 would collapse nonzero plateaus back into ties.
        matrix = np.full(global_scores.shape, np.nan, dtype="float64")
        # Keep the official strict-calibration epsilon even at probability 1.
        # Distances are bounded separately, after ranking, in predict()/tune().
        values = (values + values.T) / 2
        matrix[np.ix_(valid, valid)] = values
        np.fill_diagonal(matrix, 1.0)
        outputs[name] = matrix
    return outputs


def predict(data, scores, parameters, role="holdout"):
    gallery, query = data[data.role.eq("gallery")], data[data.role.eq(role)]
    similarities = scores[np.ix_(query.index, gallery.index)]
    order = np.argsort(-similarities, axis=1, kind="stable")[:, : min(5, len(gallery))]
    values = np.take_along_axis(similarities, order, axis=1)
    predicted, confidence = vote_neighbors(gallery, values, order, parameters.k)
    accepted = confidence >= parameters.known_min_cosine
    clusters = np.array(
        [
            f"cluster_LynxID2025_known_{label}" if yes else ""
            for label, yes in zip(predicted, accepted)
        ],
        dtype=object,
    )
    rejected = np.flatnonzero(~accepted)
    if len(rejected) > 1:
        block = scores[
            np.ix_(query.index.to_numpy()[rejected], query.index.to_numpy()[rejected])
        ]
        distance = np.clip(1.0 - block.astype("float64"), 0, 1)
        np.fill_diagonal(distance, 0)
        groups = fcluster(
            linkage(squareform(distance, checks=True), method="average"),
            1.0 - parameters.cluster_min_cosine,
            criterion="distance",
        )
    else:
        groups = np.ones(len(rejected), dtype=int)
    clusters[rejected] = [f"cluster_LynxID2025_new_{n}" for n in groups]
    measured = clustering_metrics(
        query, clusters, accepted, confidence, gallery, values, order, predicted
    )
    output = query[["image_id", "identity", "path", "orientation"]].copy()
    output["cluster"] = clusters
    output["nearest_image_id"] = gallery.image_id.to_numpy()[order[:, 0]]
    output["confidence"] = confidence
    output["accepted_known"] = accepted
    return measured, output


def tune(data, scores):
    gallery, query = data[data.role.eq("gallery")], data[data.role.eq("tuning")]
    similarity = scores[np.ix_(query.index, gallery.index)]
    if not np.isfinite(similarity).all():
        raise ValueError("Missing tuning scores")
    order = np.argsort(-similarity, axis=1, kind="stable")[:, : min(5, len(gallery))]
    values = np.take_along_axis(similarity, order, axis=1)
    truth = query.identity.to_numpy(dtype=str)
    best, trials = None, []
    for k in [1, 3, 5]:
        predictions, confidence = vote_neighbors(gallery, values, order, k)
        for known in [0.0, *PROBABILITY_THRESHOLDS, 1.01]:
            accepted = confidence >= known
            rejected = np.flatnonzero(~accepted)
            tree = None
            if len(rejected) > 1:
                block = scores[
                    np.ix_(
                        query.index.to_numpy()[rejected],
                        query.index.to_numpy()[rejected],
                    )
                ]
                distance = np.clip(1.0 - block.astype("float64"), 0, 1)
                np.fill_diagonal(distance, 0)
                tree = linkage(squareform(distance), method="average")
            for cluster in PROBABILITY_THRESHOLDS:
                labels = np.array(
                    [
                        f"known_{x}" if yes else ""
                        for x, yes in zip(predictions, accepted)
                    ],
                    dtype=object,
                )
                groups = (
                    fcluster(tree, 1.0 - cluster, criterion="distance")
                    if tree is not None
                    else np.ones(len(rejected), dtype=int)
                )
                labels[rejected] = [f"new_{n}" for n in groups]
                ari = float(adjusted_rand_score(truth, labels))
                parameters = Parameters(
                    k=k,
                    known_min_cosine=float(known),
                    cluster_min_cosine=float(cluster),
                )
                trials.append({**asdict(parameters), "tuning_ari": ari})
                rank = (ari, -k, known, cluster)
                if best is None or rank > best[0]:
                    best = rank, parameters
    return best[1], float(best[0][0]), pd.DataFrame(trials)
