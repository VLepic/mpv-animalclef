"""Identity-disjoint discovery splits, cosine kNN and average-link clustering."""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist
from sklearn.metrics import adjusted_rand_score, balanced_accuracy_score, roc_auc_score
from sklearn.neighbors import NearestNeighbors


@dataclass(frozen=True)
class Parameters:
    k: int = 1
    known_min_cosine: float = 0.7
    cluster_min_cosine: float = 0.7


def make_splits(metadata, embeddings, seed=2026):
    """All test labels are ignored. Unknown identities never enter the gallery.

    20% of train identities are tuning-only unknowns; another 20% are holdout-only
    unknowns. Other identities supply gallery and known queries. Dated encounters
    and byte-identical embeddings stay together. Known queries use later encounters
    where dates exist; undated groups are shuffled with a fixed seed.
    """
    rng = np.random.default_rng(seed)
    roles = pd.Series("competition_test", index=metadata.index, dtype="string")
    for _, data in metadata[metadata.split.eq("train")].groupby("dataset", sort=True):
        identities = np.array(sorted(data.identity.unique()), dtype=object)
        rng.shuffle(identities)
        n_unknown = max(1, int(len(identities) * 0.2)) if len(identities) >= 5 else 0
        tuning_unknown = set(identities[:n_unknown])
        holdout_unknown = set(identities[n_unknown:2 * n_unknown])
        for identity, group in data.groupby("identity", sort=True):
            if identity in tuning_unknown:
                roles.loc[group.index] = "tuning"
                continue
            if identity in holdout_unknown:
                roles.loc[group.index] = "holdout"
                continue
            # Union rows belonging to a shared dated encounter or exact feature.
            indices = sorted(group.index, key=lambda i: str(metadata.loc[i, "image_id"]))
            parent = {i: i for i in indices}

            def find(i):
                while parent[i] != i:
                    parent[i] = parent[parent[i]]
                    i = parent[i]
                return i

            seen = {}
            for i in indices:
                keys = [("feature", hashlib.sha256(np.asarray(embeddings[i]).tobytes()).hexdigest())]
                date = str(metadata.loc[i, "date"]) if "date" in metadata else ""
                if date:
                    keys.append(("date", date[:10]))
                for key in keys:
                    if key in seen:
                        parent[find(i)] = find(seen[key])
                    else:
                        seen[key] = i
            units = {}
            for i in indices:
                units.setdefault(find(i), []).append(i)
            units = list(units.values())
            if "date" in group and group.date.ne("").any():
                units.sort(key=lambda unit: (min(str(metadata.loc[i, "date"]) or "0000" for i in unit), str(metadata.loc[unit[0], "image_id"])))
            else:
                rng.shuffle(units)
            roles.loc[group.index] = "gallery"
            if len(units) >= 3:
                n_query = max(1, int(len(units) * 0.2))
                for unit in units[-n_query:]:
                    roles.loc[unit] = "holdout"
                for unit in units[-2 * n_query:-n_query]:
                    roles.loc[unit] = "tuning"
            elif len(units) == 2:
                roles.loc[units[-1]] = "tuning" if rng.random() < 0.5 else "holdout"
    result = metadata.copy()
    result["role"] = roles
    gallery_keys = set(zip(result.loc[result.role.eq("gallery"), "dataset"], result.loc[result.role.eq("gallery"), "identity"]))
    result["known_in_gallery"] = [(d, i) in gallery_keys for d, i in zip(result.dataset, result.identity)]
    return result


def neighbor_table(gallery, query, embeddings, max_k=5):
    if gallery.empty:
        return np.empty((len(query), 0)), np.empty((len(query), 0), dtype=int)
    nn = NearestNeighbors(n_neighbors=min(max_k, len(gallery)), metric="cosine", algorithm="brute", n_jobs=8)
    nn.fit(np.asarray(embeddings[gallery.index], dtype=np.float32))
    distance, index = nn.kneighbors(np.asarray(embeddings[query.index], dtype=np.float32))
    return np.clip(1 - distance, -1, 1), index


def vote_neighbors(gallery, similarities, indices, k):
    if k < 1:
        raise ValueError("k must be positive")
    if gallery.empty:
        return np.repeat("", len(indices)), np.full(len(indices), -1.0)
    labels = gallery.identity.to_numpy(dtype=str)[indices[:, :k]]
    sim = similarities[:, :k]
    predictions, confidence = [], []
    for row_labels, row_sim in zip(labels, sim):
        weights = np.exp((row_sim - row_sim[0]) / 0.07)
        votes = {}
        for label, weight in zip(row_labels, weights):
            votes[label] = votes.get(label, 0.0) + float(weight)
        # Insertion order breaks a tie in favour of the nearest image.
        winner = max(votes, key=votes.get)
        predictions.append(winner)
        confidence.append(float(row_sim[row_labels == winner].max()))
    return np.array(predictions), np.array(confidence)


def cluster_rejected(features, minimum_similarity):
    if not -1 <= minimum_similarity <= 1:
        raise ValueError("cluster_min_cosine must be between -1 and 1")
    if len(features) < 2:
        return np.ones(len(features), dtype=int)
    distances = np.clip(pdist(np.asarray(features, dtype=np.float64), metric="cosine"), 0, 2)
    tree = linkage(distances, method="average")
    return fcluster(tree, t=1 - minimum_similarity, criterion="distance")


def assemble_predictions(dataset, query, embeddings, predicted_identity, confidence, parameters):
    accepted = (confidence >= parameters.known_min_cosine) & (predicted_identity != "")
    labels = np.array([f"cluster_{dataset}_known_{identity}" if yes else "" for identity, yes in zip(predicted_identity, accepted)], dtype=object)
    rejected = np.flatnonzero(~accepted)
    new_clusters = cluster_rejected(embeddings[query.index.to_numpy()[rejected]], parameters.cluster_min_cosine)
    for i, cluster in zip(rejected, new_clusters):
        labels[i] = f"cluster_{dataset}_new_{cluster}"
    return labels.astype(str), accepted


def truth_keys(query):
    return (query.dataset.astype(str) + "::" + query.identity.astype(str)).to_numpy()


def clustering_metrics(query, clusters, accepted, confidence, gallery, similarities, indices, predictions):
    known = query.identity.isin(gallery.identity).to_numpy()
    metrics = {
        "queries": len(query), "known_queries": int(known.sum()),
        "unknown_queries": int((~known).sum()),
        "true_identities": int(query.identity.nunique()), "predicted_clusters": int(len(set(clusters))),
        "ari": float(adjusted_rand_score(truth_keys(query), clusters)),
        "known_detection_balanced_accuracy": float(balanced_accuracy_score(known, accepted)) if len(set(known)) == 2 else None,
        "known_detection_roc_auc": float(roc_auc_score(known, confidence)) if len(set(known)) == 2 else None,
        "accepted_known_precision": float(known[accepted].mean()) if accepted.any() else None,
        "known_acceptance_recall": float(accepted[known].mean()) if known.any() else None,
        "unknown_clustering_ari": float(adjusted_rand_score(truth_keys(query)[~known], clusters[~known])) if (~known).sum() >= 2 else None,
    }
    if known.any() and not gallery.empty:
        neighbors = gallery.identity.to_numpy(dtype=str)[indices]
        actual = query.identity.to_numpy(dtype=str)
        metrics.update({
            "known_top1_accuracy": float((neighbors[known, 0] == actual[known]).mean()),
            "known_recall_at5_images": float((neighbors[known] == actual[known, None]).any(axis=1).mean()),
            "known_knn_accuracy": float((predictions[known] == actual[known]).mean()),
            "known_correct_and_accepted": float(((predictions[known] == actual[known]) & accepted[known]).mean()),
        })
    return metrics


def tune_parameters(splits, embeddings):
    selected, trials = {}, []
    thresholds = np.round(np.arange(0.35, 0.951, 0.05), 2)
    for dataset, query in splits[splits.role.eq("tuning")].groupby("dataset", sort=True):
        gallery = splits[splits.role.eq("gallery") & splits.dataset.eq(dataset)]
        similarities, indices = neighbor_table(gallery, query, embeddings)
        truth = truth_keys(query)
        best = None
        for k in [1, 3, 5]:
            predicted, confidence = vote_neighbors(gallery, similarities, indices, k)
            # Include a reject-all and accept-all reference in the search.
            for known_threshold in [0.0, *thresholds, 1.01]:
                accepted = (confidence >= known_threshold) & (predicted != "")
                rejected = np.flatnonzero(~accepted)
                tree = None
                if len(rejected) >= 2:
                    distance = np.clip(pdist(np.asarray(embeddings[query.index.to_numpy()[rejected]], dtype=np.float64), metric="cosine"), 0, 2)
                    tree = linkage(distance, method="average")
                for cluster_threshold in thresholds:
                    labels = np.array([f"known_{x}" if yes else "" for x, yes in zip(predicted, accepted)], dtype=object)
                    groups = fcluster(tree, t=1-float(cluster_threshold), criterion="distance") if tree is not None else np.ones(len(rejected), dtype=int)
                    labels[rejected] = [f"new_{n}" for n in groups]
                    ari = float(adjusted_rand_score(truth, labels))
                    params = Parameters(k=k, known_min_cosine=float(known_threshold), cluster_min_cosine=float(cluster_threshold))
                    trials.append({"dataset": dataset, **asdict(params), "tuning_ari": ari})
                    rank = (ari, -k, float(known_threshold), float(cluster_threshold))
                    if best is None or rank > best[0]:
                        best = rank, params
        selected[dataset] = best[1]
        print(f"TUNED {dataset} {asdict(best[1])} ARI={best[0][0]:.6f}", flush=True)
    if not selected:
        raise ValueError("No tuning queries; insufficient labelled training data")
    # Unlabelled species (TexasHornedLizards) use a documented cross-species fallback.
    fallback = Parameters(
        k=int(pd.Series([p.k for p in selected.values()]).mode().iloc[0]),
        known_min_cosine=float(np.median([p.known_min_cosine for p in selected.values()])),
        cluster_min_cosine=float(np.median([p.cluster_min_cosine for p in selected.values()])),
    )
    return selected, fallback, pd.DataFrame(trials)


def predict_queries(gallery_all, query_all, embeddings, parameters, fallback):
    records, per_dataset = [], {}
    for dataset, query in query_all.groupby("dataset", sort=True):
        gallery = gallery_all[gallery_all.dataset.eq(dataset)]
        params = parameters.get(dataset, fallback)
        similarities, indices = neighbor_table(gallery, query, embeddings)
        predicted, confidence = vote_neighbors(gallery, similarities, indices, params.k)
        labels, accepted = assemble_predictions(dataset, query, embeddings, predicted, confidence, params)
        part = query[["image_id", "dataset", "identity", "path"]].copy()
        part["cluster"] = labels
        part["known_match"] = accepted
        part["matched_identity"] = np.where(accepted, predicted, "")
        part["nearest_similarity"] = similarities[:, 0] if len(gallery) else np.nan
        part["match_confidence"] = confidence
        part["nearest_image_id"] = gallery.image_id.to_numpy()[indices[:, 0]] if len(gallery) else ""
        part["knn_k"] = params.k
        if query.identity.ne("").all():
            per_dataset[dataset] = clustering_metrics(query, labels, accepted, confidence, gallery, similarities, indices, predicted)
        records.append(part)
    if not records:
        raise ValueError("No query images")
    return pd.concat(records).sort_index(), per_dataset


def evaluate_holdout(splits, embeddings, parameters, fallback):
    gallery = splits[splits.role.eq("gallery")]
    query = splits[splits.role.eq("holdout")]
    predictions, per_dataset = predict_queries(gallery, query, embeddings, parameters, fallback)
    result = {
        "protocol": "train-only identity-disjoint unknowns; encounter-disjoint known queries; tuning frozen before holdout",
        "global_ari": float(adjusted_rand_score(truth_keys(query), predictions.cluster)),
        "macro_dataset_ari": float(np.mean([x["ari"] for x in per_dataset.values()])),
        "per_dataset": per_dataset,
    }
    comparison = []
    for dataset, q in query.groupby("dataset", sort=True):
        g = gallery[gallery.dataset.eq(dataset)]
        sim, ind = neighbor_table(g, q, embeddings)
        for k in [1, 3, 5]:
            predicted, confidence = vote_neighbors(g, sim, ind, k)
            known = q.identity.isin(g.identity).to_numpy()
            comparison.append({
                "dataset": dataset, "k": k, "known_queries": int(known.sum()),
                "known_accuracy": float((predicted[known] == q.identity.to_numpy()[known]).mean()) if known.any() else None,
                "all_query_ari_without_rejection": float(adjusted_rand_score(truth_keys(q), predicted)),
            })
    return predictions, result, pd.DataFrame(comparison)


def make_submission(metadata, sample, predictions):
    test = metadata[metadata.split.eq("test")]
    if predictions.image_id.duplicated().any() or set(predictions.image_id) != set(test.image_id):
        raise ValueError("Predicted test IDs are missing, duplicated or extra")
    result = sample[["image_id"]].merge(predictions[["image_id", "cluster"]], on="image_id", how="left", validate="one_to_one", sort=False)
    if result.cluster.isna().any() or result.image_id.tolist() != sample.image_id.tolist():
        raise ValueError("Submission order or coverage mismatch")
    datasets = test.set_index("image_id").dataset
    for image_id, cluster in zip(result.image_id, result.cluster):
        if not str(cluster).startswith(f"cluster_{datasets.loc[image_id]}_"):
            raise ValueError(f"Invalid cluster prefix for image_id={image_id}")
    return result


def score_submission(predictions_path: Path, truth_path: Path, metadata, sample, data_root: Path):
    if truth_path.resolve() == (data_root / "sample_submission.csv").resolve():
        raise ValueError("sample_submission.csv is a format example, not ground truth")
    predictions = pd.read_csv(predictions_path, dtype="string").fillna("")
    truth = pd.read_csv(truth_path, dtype="string").fillna("")
    label_column = "identity" if "identity" in truth else "cluster"
    if not {"image_id", label_column}.issubset(truth.columns):
        raise ValueError("Ground truth requires image_id and identity (or cluster)")
    if truth.image_id.duplicated().any() or truth[label_column].eq("").any() or set(truth.image_id) != set(sample.image_id):
        raise ValueError("Ground truth must label exactly the test IDs once each")
    valid = make_submission(metadata, sample, predictions)
    joined = valid.merge(truth[["image_id", label_column]].rename(columns={label_column: "truth"}), on="image_id", validate="one_to_one")
    datasets = metadata.set_index("image_id").dataset
    joined["dataset"] = joined.image_id.map(datasets)
    actual = joined.dataset + "::" + joined.truth
    return {
        "status": "scored_with_supplied_ground_truth", "rows": len(joined),
        "global_ari": float(adjusted_rand_score(actual, joined.cluster)),
        "per_dataset_ari": {str(d): float(adjusted_rand_score(g.truth, g.cluster)) for d, g in joined.groupby("dataset")},
    }
