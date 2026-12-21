"""Compare fixed 1-NN retrieval and discovery using cosine or match-count scores."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.metrics import adjusted_rand_score, balanced_accuracy_score, roc_auc_score


@dataclass(frozen=True)
class Thresholds:
    known: float
    cluster: float
    scale: float


def query_scores(data, scores, role):
    gallery = data[data.role.eq("gallery")]
    query = data[data.role.eq(role)]
    similarity = np.asarray(scores[np.ix_(query.index, gallery.index)])
    if not np.isfinite(similarity).all():
        raise ValueError("Incomplete query-gallery similarity matrix")
    ranking = np.argsort(-similarity, axis=1, kind="stable")
    nearest = ranking[:, 0]
    confidence = similarity[np.arange(len(query)), nearest]
    predicted = gallery.identity.to_numpy(dtype=str)[nearest]
    return gallery, query, similarity, ranking, predicted, confidence


def unknown_tree(scores, query, accepted, scale):
    rejected = np.flatnonzero(~accepted)
    if len(rejected) < 2:
        return rejected, None
    indices = query.index.to_numpy()[rejected]
    similarities = np.asarray(scores[np.ix_(indices, indices)], dtype="float64")
    if not np.isfinite(similarities).all() or not np.allclose(similarities, similarities.T, atol=1e-5):
        raise ValueError("Incomplete or asymmetric query-query similarities")
    distances = np.clip(1 - similarities/scale, 0, 2)
    np.fill_diagonal(distances, 0)
    return rejected, linkage(squareform(distances, checks=False), method="average")


def cluster_labels(predicted, accepted, rejected, tree, parameters):
    clusters = np.array(["known_"+identity if yes else "" for identity, yes in zip(predicted, accepted)], dtype=object)
    new = fcluster(tree, t=1-parameters.cluster/parameters.scale, criterion="distance") if tree is not None else np.ones(len(rejected), dtype=int)
    clusters[rejected] = [f"new_{group}" for group in new]
    return clusters.astype(str)


def tune(data, scores, kind):
    if kind == "cosine":
        grid = np.round(np.arange(.35, .951, .05), 2).tolist()
        known_grid, cluster_grid, scale = [0, *grid, 1.01], grid, 1.0
    else:
        grid = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 257]
        known_grid, cluster_grid, scale = grid, grid, 256.0
    return tune_thresholds(data, scores, known_grid, cluster_grid, scale)


def tune_thresholds(data, scores, known_grid, cluster_grid, scale):
    _, query, _, _, predicted, confidence = query_scores(data, scores, "tuning")
    trials, best = [], None
    for known in known_grid:
        accepted = confidence >= known
        rejected, tree = unknown_tree(scores, query, accepted, scale)
        for cluster in cluster_grid:
            parameters = Thresholds(float(known), float(cluster), scale)
            labels = cluster_labels(predicted, accepted, rejected, tree, parameters)
            ari = float(adjusted_rand_score(query.identity, labels))
            trials.append({**asdict(parameters), "tuning_ari": ari})
            rank = ari, float(known), float(cluster)
            if best is None or rank > best[0]:
                best = rank, parameters
    return best[1], pd.DataFrame(trials)


def evaluate(data, scores, parameters, *, kind, role="holdout", match_counts=None):
    gallery, query, similarity, ranking, predicted, confidence = query_scores(data, scores, role)
    accepted = confidence >= parameters.known
    rejected, tree = unknown_tree(scores, query, accepted, parameters.scale)
    clusters = cluster_labels(predicted, accepted, rejected, tree, parameters)
    known = query.identity.isin(gallery.identity).to_numpy()
    truth = query.identity.to_numpy(dtype=str)
    neighbors = ranking[:, :5]
    neighbor_labels = gallery.identity.to_numpy(dtype=str)[neighbors]
    if match_counts is not None:
        local_similarity = match_counts[np.ix_(query.index, gallery.index)]
    elif kind == "matches":
        local_similarity = similarity
    else:
        local_similarity = None
    valid_neighbors = (
        np.take_along_axis(local_similarity, neighbors, axis=1) > 0
        if local_similarity is not None else np.ones(neighbors.shape, dtype=bool)
    )
    informative = valid_neighbors[:, 0]
    correct = (predicted == truth) & informative
    recall5 = ((neighbor_labels == truth[:, None]) & valid_neighbors).any(axis=1)
    same_view_reference = np.array([bool(((gallery.identity == row.identity) & (gallery.orientation == row.orientation)).any()) for row in query.itertuples()])
    result = {
        "queries": len(query), "known_queries": int(known.sum()), "unknown_queries": int((~known).sum()),
        "ari": float(adjusted_rand_score(truth, clusters)),
        "known_top1_accuracy": float(correct[known].mean()) if known.any() else None,
        "known_recall_at5_images": float(recall5[known].mean()) if known.any() else None,
        "known_detection_roc_auc": float(roc_auc_score(known, confidence)) if len(set(known)) == 2 else None,
        "known_detection_balanced_accuracy": float(balanced_accuracy_score(known, accepted)) if len(set(known)) == 2 else None,
        "unknown_clustering_ari": float(adjusted_rand_score(truth[~known], clusters[~known])) if (~known).sum() >= 2 else None,
        "predicted_clusters": len(set(clusters)), "known_matches": int(accepted.sum()),
        "no_positive_local_match_queries": int((~informative).sum()) if local_similarity is not None else None,
        "known_queries_with_same_view_reference": int((known & same_view_reference).sum()),
        "known_top1_with_same_view_reference": float(correct[known & same_view_reference].mean()) if (known & same_view_reference).any() else None,
        "parameters": asdict(parameters),
        "per_view": {},
    }
    for view in sorted(query.orientation.unique()):
        mask = query.orientation.eq(view).to_numpy()
        result["per_view"][str(view)] = {"queries": int(mask.sum()), "known_queries": int((known & mask).sum()),
            "known_top1_accuracy": float(correct[known & mask].mean()) if (known & mask).any() else None,
            "ari": float(adjusted_rand_score(truth[mask], clusters[mask]))}
    output = query[["image_id", "identity", "orientation", "role"]].copy()
    output["cluster"] = clusters
    output["nearest_image_id"] = gallery.image_id.to_numpy()[ranking[:, 0]]
    output["nearest_identity"] = predicted
    output["confidence"] = confidence
    output["accepted_known"] = accepted
    output["is_known"] = known
    output["top1_correct"] = correct
    return result, output
