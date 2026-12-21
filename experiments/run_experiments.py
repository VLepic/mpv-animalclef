"""Run six local follow-up experiments on the archived AnimalCLEF validation."""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from itertools import chain, product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from animal_ablation.data import frozen_dataset
from experiments.decision_rules import (
    anchored_partition,
    best_two,
    cut,
    group_identification,
    group_tree,
    identity_similarity,
    isotonic_tables,
    penalize_dense_neighbors,
    populations,
    reciprocal_overlap,
    two_hop_candidates,
)
from baseline.evaluation import Parameters, cluster_rejected, vote_neighbors
from baseline.features import FeatureConfig, cache_signature, read_metadata, write_json
from lynx_experiments.common import DATA_ROOT
from lynx_experiments.fusion import PROBABILITY_THRESHOLDS, calibration_pairs, predict
from lynx_experiments.local import file_hash
from salamander.data import frozen_salamanders
from salamander.evaluation import Thresholds, evaluate, tune_thresholds
from tools.run_salamander_wildfusion import LOCAL, load_scores

OUTPUT = ROOT / "experiments/results"
BASE = ROOT / "outputs/baseline"
LYNX = ROOT / "outputs/lynx_wildfusion"
LIZARD = ROOT / "outputs/lizard_local"
BODY = ROOT / "outputs/salamander_ablation"
SUBMISSION = ROOT / "outputs/salamander_head_lightglue/submission.csv"
EXPECTED_SUBMISSION_SHA256 = (
    "b713c98c4fc775551f7eb54a1ad67080760605e9b8fbf559155fe9ae024c7285"
)
MATCH_GRID = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 257)


def read_json(path):
    return json.loads(path.read_text())


def metrics(query, clusters, gallery, accepted):
    y = query.identity.to_numpy(dtype=str)
    new = ~query.identity.isin(gallery.identity).to_numpy()
    left, right = np.triu_indices(len(query), 1)
    real = y[left] == y[right]
    joined = clusters[left] == clusters[right]
    return {
        "ari": float(adjusted_rand_score(y, clusters)),
        "new_identity_ari": float(adjusted_rand_score(y[new], clusters[new])),
        "accepted_gallery": int(accepted.sum()),
        "clusters": int(pd.Series(clusters).nunique()),
        "true_joined_pairs": int((joined & real).sum()),
        "false_joined_pairs": int((joined & ~real).sum()),
    }


def paired_sensitivity(query, prior, current):
    y = query.identity.to_numpy(dtype=str)
    scores = []
    for label in np.unique(y):
        mask = y != label
        scores.append(
            adjusted_rand_score(y[mask], current[mask])
            - adjusted_rand_score(y[mask], prior[mask])
        )
    return {
        "identities": len(scores),
        "positive_deltas": int(np.sum(np.asarray(scores) > 0)),
        "min_delta": float(min(scores)),
        "max_delta": float(max(scores)),
    }


def archive_result(
    name, gallery, query, baseline, baseline_accepted, candidate, accepted
):
    directory = OUTPUT / name
    pd.DataFrame(
        {
            "image_id": query.image_id,
            "identity": query.identity,
            "baseline_cluster": baseline,
            "cluster": candidate,
            "accepted_gallery": accepted,
        }
    ).to_csv(directory / "holdout.csv", index=False)
    return {
        "experiment": name,
        "species": str(query.dataset.iloc[0]),
        "holdout_images": len(query),
        "baseline": metrics(query, baseline, gallery, baseline_accepted),
        "candidate": metrics(query, candidate, gallery, accepted),
        "delete_one_identity_sensitivity": paired_sensitivity(
            query, baseline, candidate
        ),
        "selection": read_json(directory / "selection.json"),
    }


def save_selection(name, trials, selection):
    directory = OUTPUT / name
    directory.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(trials).to_csv(directory / "tuning_trials.csv", index=False)
    write_json(directory / "selection.json", selection)


def roles(data, name):
    return data[data.role.eq("gallery")], data[data.role.eq(name)]


def role_transform(data, scores, transform):
    result = np.full(scores.shape, np.nan, dtype="float32")
    for role in ("tuning", "holdout"):
        gallery, query = roles(data, role)
        iq, ig = query.index.to_numpy(), gallery.index.to_numpy()
        cross = transform(scores[np.ix_(iq, ig)], iq, ig, False)
        within = transform(scores[np.ix_(iq, iq)], iq, iq, True)
        result[np.ix_(iq, ig)] = cross
        result[np.ix_(ig, iq)] = cross.T
        result[np.ix_(iq, iq)] = within
    return result


def tune_salamander_variants(
    name, data, base, variants, *, known_grid, cluster_grid, scale
):
    baseline_parameters = Thresholds(48, 24, 256)
    _, old = evaluate(data, base, baseline_parameters, kind="matches")
    if not np.isclose(
        adjusted_rand_score(old.identity, old.cluster), 0.4891036465980442
    ):
        raise ValueError("Unexpected salamander control")
    trials = []
    best_record, best_matrix, best_parameters = None, None, None
    for setup, candidate in variants:
        parameters, table = tune_thresholds(
            data, candidate, known_grid, cluster_grid, scale
        )
        trials.extend({**setup, **entry} for entry in table.to_dict("records"))
        result, _ = evaluate(data, candidate, parameters, kind="matches", role="tuning")
        if best_record is None or result["ari"] > best_record["tuning_ari"]:
            best_record = {**setup, **asdict(parameters), "tuning_ari": result["ari"]}
            best_matrix, best_parameters = candidate, parameters
    save_selection(name, trials, best_record)
    _, new = evaluate(data, best_matrix, best_parameters, kind="matches")
    gallery, query = roles(data, "holdout")
    if (
        old.image_id.tolist() != new.image_id.tolist()
        or new.image_id.tolist() != query.image_id.tolist()
    ):
        raise ValueError("Salamander holdout order mismatch")
    record = archive_result(
        name,
        gallery,
        query,
        old.cluster.to_numpy(),
        old.accepted_known.to_numpy(),
        new.cluster.to_numpy(),
        new.accepted_known.to_numpy(),
    )
    record["control_parameters"] = asdict(baseline_parameters)
    return record


def salamander_experiments():
    data, split_hash = frozen_salamanders(DATA_ROOT, BASE)
    archived, hashes, _ = load_scores(data, BODY, split_hash)
    base = archived[LOCAL]
    views = data.orientation.to_numpy(dtype=str)
    truth = data.identity.to_numpy(dtype=str)
    i, j = calibration_pairs(data).T
    fit = (truth[i] == truth[j]).astype("uint8")
    shared, stratified, support = isotonic_tables(
        base[i, j], fit, populations(views[i], views[j])
    )

    def calibrated(blend):
        def transform(block, left, right, _symmetric):
            counts = block.astype(int)
            view = populations(views[left, None], views[None, right])
            return (
                (1 - blend) * shared[counts]
                + blend * stratified[view, counts]
                + 1e-6 * block / 256
            )

        return role_transform(data, base, transform)

    thresholds = (
        0.01,
        0.025,
        0.05,
        0.075,
        0.10,
        0.15,
        0.20,
        0.30,
        0.40,
        0.50,
        0.65,
        0.80,
        0.95,
        1.01,
    )
    calibration = tune_salamander_variants(
        "01_view_calibration",
        data,
        base,
        (({"view_weight": blend}, calibrated(blend)) for blend in (0.5, 1.0)),
        known_grid=thresholds,
        cluster_grid=thresholds,
        scale=1.01,
    )
    control, _ = tune_thresholds(data, calibrated(0), thresholds, thresholds, 1.01)
    mono, _ = evaluate(data, calibrated(0), control, kind="matches")
    calibration.update(
        view_support=support,
        unconditioned_holdout_ari=mono["ari"],
        archived_score_sha256=hashes[LOCAL],
    )
    yield calibration

    def density(k, weight):
        return role_transform(
            data,
            base,
            lambda block, _i, _j, symmetric: penalize_dense_neighbors(
                block, k, weight, symmetric
            ),
        )

    result = tune_salamander_variants(
        "02_neighbor_density",
        data,
        base,
        (
            ({"neighbors": k, "penalty": weight}, density(k, weight))
            for k, weight in product((8, 20), (0.5, 1.0))
        ),
        known_grid=MATCH_GRID,
        cluster_grid=MATCH_GRID,
        scale=256,
    )
    result["archived_score_sha256"] = hashes[LOCAL]
    yield result


def lynx_experiments():
    data, split_hash = frozen_dataset(DATA_ROOT, BASE, "LynxID2025")
    source_scores = np.load(LYNX / "wildfusion_scores.npy", mmap_mode="r")
    metrics_file = read_json(LYNX / "metrics.json")
    source_rows = pd.read_csv(LYNX / "frozen_rows.csv", dtype="string").fillna("")
    if (
        metrics_file["split_sha256"] != split_hash
        or source_rows.image_id.tolist() != data.image_id.tolist()
    ):
        raise ValueError("Lynx WildFusion row order or split differs")
    params = Parameters(**metrics_file["variants"]["wildfusion"]["parameters"])
    baseline, old = predict(data, source_scores, params)
    if not np.isclose(baseline["ari"], 0.25609208292223723):
        raise ValueError("Unexpected WildFusion control")
    gallery, tuning = roles(data, "tuning")
    _, holdout = roles(data, "holdout")
    lookup, within, named = {}, {}, {}
    for role, query in (("tuning", tuning), ("holdout", holdout)):
        cross = source_scores[np.ix_(query.index, gallery.index)]
        block = source_scores[np.ix_(query.index, query.index)]
        order = np.argsort(-cross, kind="stable", axis=1)[:, : params.k]
        lookup[role] = vote_neighbors(
            gallery, np.take_along_axis(cross, order, axis=1), order, params.k
        )
        within[role] = block
        named[role] = identity_similarity(gallery, cross)

    name = "03_reciprocal_neighbors"
    trials = []
    best, no_graph = None, None
    for k, weight in chain([(0, 0.0)], product((8, 20, 40), (0.15, 0.35, 0.6))):
        base = within["tuning"]
        corrected = (
            (1 - weight) * base + weight * reciprocal_overlap(base, k) if k else base
        )
        predicted, confidence = lookup["tuning"]
        for minimum in (0.35, 0.40, 0.45, 0.5):
            accepted = confidence >= minimum
            rejected = np.flatnonzero(~accepted)
            tree = group_tree(corrected[np.ix_(rejected, rejected)])
            for threshold in PROBABILITY_THRESHOLDS:
                labeled = anchored_partition(
                    len(tuning), accepted, predicted, rejected, tree, threshold
                )
                score = float(adjusted_rand_score(tuning.identity, labeled))
                record = {
                    "k_reciprocal": k,
                    "jaccard_weight": weight,
                    "known": minimum,
                    "cluster": threshold,
                    "tuning_ari": score,
                }
                trials.append(record)
                if not k and (no_graph is None or score > no_graph["tuning_ari"]):
                    no_graph = record
                if k and (best is None or score > best["tuning_ari"]):
                    best = record
    save_selection(name, trials, best)
    base = within["holdout"]
    w, k = best["jaccard_weight"], best["k_reciprocal"]
    corrected = (1 - w) * base + w * reciprocal_overlap(base, k)
    predicted, confidence = lookup["holdout"]
    accepted = confidence >= best["known"]
    rejected = np.flatnonzero(~accepted)
    tree = group_tree(corrected[np.ix_(rejected, rejected)])
    labels = anchored_partition(
        len(holdout), accepted, predicted, rejected, tree, best["cluster"]
    )
    experiment = archive_result(
        name,
        gallery,
        holdout,
        old.cluster.to_numpy(),
        old.accepted_known.to_numpy(),
        labels,
        accepted,
    )
    controls = {}
    for label, rule in (
        ("retuned_thresholds", no_graph),
        ("same_thresholds_as_graph", best),
    ):
        ctl_accepted = confidence >= rule["known"]
        ctl_rejected = np.flatnonzero(~ctl_accepted)
        ctl_tree = group_tree(base[np.ix_(ctl_rejected, ctl_rejected)])
        ctl_labels = anchored_partition(
            len(holdout),
            ctl_accepted,
            predicted,
            ctl_rejected,
            ctl_tree,
            rule["cluster"],
        )
        controls[label] = {
            **metrics(holdout, ctl_labels, gallery, ctl_accepted),
            "known": rule["known"],
            "cluster": rule["cluster"],
        }
    experiment["wildfusion_without_graph"] = controls
    yield experiment

    name = "04_group_gallery_consensus"
    trials = []
    best, pure_clustering = None, None
    tree = group_tree(within["tuning"])
    ids, per_identity = named["tuning"]
    for cluster in (0.04, 0.055, 0.075, 0.10, 0.15, 0.20):
        partition = cut(tree, len(tuning), cluster)
        pure_ari = float(adjusted_rand_score(tuning.identity, partition))
        if pure_clustering is None or pure_ari > pure_clustering["tuning_ari"]:
            pure_clustering = {"cluster": cluster, "tuning_ari": pure_ari}
        for minimum, gap in product((0.3, 0.4, 0.5, 0.6), (0.0, 0.025, 0.075, 0.12)):
            labels, _ = group_identification(partition, per_identity, ids, minimum, gap)
            score = float(adjusted_rand_score(tuning.identity, labels))
            record = {
                "known": minimum,
                "identity_margin": gap,
                "cluster": cluster,
                "tuning_ari": score,
            }
            trials.append(record)
            if best is None or score > best["tuning_ari"]:
                best = record
    save_selection(name, trials, best)
    ids, per_identity = named["holdout"]
    tree = group_tree(within["holdout"])
    partition = cut(tree, len(holdout), best["cluster"])
    labels, accepted = group_identification(
        partition, per_identity, ids, best["known"], best["identity_margin"]
    )
    experiment = archive_result(
        name,
        gallery,
        holdout,
        old.cluster.to_numpy(),
        old.accepted_known.to_numpy(),
        labels,
        accepted,
    )
    pure_partition = cut(tree, len(holdout), pure_clustering["cluster"])
    experiment["retuned_query_only_clustering"] = {
        **pure_clustering,
        "holdout_ari": float(adjusted_rand_score(holdout.identity, pure_partition)),
        "holdout_ari_at_group_margin_threshold": float(
            adjusted_rand_score(holdout.identity, partition)
        ),
    }
    yield experiment


def turtle_experiment():
    name = "05_turtle_identity_margin"
    metadata, _ = read_metadata(DATA_ROOT)
    data, _ = frozen_dataset(DATA_ROOT, BASE, "SeaTurtleID2022")
    cache = BASE / "cache" / cache_signature(metadata, FeatureConfig())[:20]
    cached_ids = pd.read_csv(cache / "rows.csv", dtype="string").image_id
    if not cached_ids.equals(metadata.image_id):
        raise ValueError("MegaDescriptor order changed")
    vectors = np.load(cache / "embeddings.npy", mmap_mode="r")[
        data.global_index.to_numpy()
    ].astype("float64")
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    gallery, tuning = roles(data, "tuning")
    _, holdout = roles(data, "holdout")
    threshold = 0.35
    reference = cluster_rejected(vectors[holdout.index], threshold)
    if not np.isclose(
        adjusted_rand_score(holdout.identity, reference), 0.825775, atol=5e-7
    ):
        raise ValueError("Unexpected turtle control")

    def prepare(query):
        ids, scores = identity_similarity(
            gallery, vectors[query.index] @ vectors[gallery.index].T
        )
        winner, similarity, gap = best_two(scores)
        return ids[winner], similarity, gap

    trials = []
    best = None
    predicted, similarity, margin = prepare(tuning)
    block = vectors[tuning.index] @ vectors[tuning.index].T
    for known, gap in product(
        (0.55, 0.65, 0.75, 0.85, 0.95), (0.025, 0.05, 0.10, 0.15)
    ):
        accepted = (similarity >= known) & (margin >= gap)
        rejected = np.flatnonzero(~accepted)
        tree = group_tree(block[np.ix_(rejected, rejected)])
        for level in (0.30, 0.35, 0.40, 0.45):
            labels = anchored_partition(
                len(tuning), accepted, predicted, rejected, tree, level
            )
            score = float(adjusted_rand_score(tuning.identity, labels))
            record = {
                "known": known,
                "identity_margin": gap,
                "cluster": level,
                "tuning_ari": score,
                "accepted_gallery_tuning": int(accepted.sum()),
            }
            trials.append(record)
            if accepted.any() and (best is None or score > best["tuning_ari"]):
                best = record
    if best is None:
        raise ValueError("No active gallery-assignment rule was evaluated")
    save_selection(name, trials, best)
    predicted, similarity, margin = prepare(holdout)
    block = vectors[holdout.index] @ vectors[holdout.index].T
    accepted = (similarity >= best["known"]) & (margin >= best["identity_margin"])
    rejected = np.flatnonzero(~accepted)
    tree = group_tree(block[np.ix_(rejected, rejected)])
    labels = anchored_partition(
        len(holdout), accepted, predicted, rejected, tree, best["cluster"]
    )
    return archive_result(
        name,
        gallery,
        holdout,
        reference,
        np.zeros(len(holdout), dtype=bool),
        labels,
        accepted,
    )


def lizard_experiment():
    from tools.check_lizard_spots import dark_pattern, spot_agreement

    name = "06_lizard_transitive_registration"
    directory = OUTPUT / name
    directory.mkdir(parents=True, exist_ok=True)
    metadata, _ = read_metadata(DATA_ROOT)
    ids = metadata.loc[metadata.dataset.eq("TexasHornedLizards"), "image_id"].tolist()
    positions = {image_id: n for n, image_id in enumerate(ids)}
    records = pd.read_csv(
        LIZARD / "spot_agreement.csv", dtype={"left": str, "right": str}
    )
    direct = records[(records.spot_cosine >= 0.5) & (records.inliers >= 12)]
    scores = np.zeros((len(ids), len(ids)))
    transforms = {}
    for item in direct.itertuples():
        left, right = positions[item.left], positions[item.right]
        scores[left, right] = scores[right, left] = item.inliers
        if item.spot_cosine >= 0.60:
            matrix = np.array(
                [
                    [item.m00, item.m01, item.m02],
                    [item.m10, item.m11, item.m12],
                    [0, 0, 1],
                ]
            )
            transforms.setdefault(left, {})[right] = matrix
            transforms.setdefault(right, {})[left] = np.linalg.inv(matrix)

    original = scores.copy()
    crops = LIZARD / "crops"
    patterns = {}
    tested = []
    for left, right, map_forward in two_hop_candidates(transforms):
        if original[left, right] > 0:
            continue
        for index in (left, right):
            if index not in patterns:
                patterns[index] = dark_pattern(crops, ids[index])
        map_backward = np.linalg.inv(map_forward)
        forward, _ = spot_agreement(patterns[left], patterns[right], map_forward[:2])
        backward, _ = spot_agreement(patterns[right], patterns[left], map_backward[:2])
        confirmed = min(forward, backward) >= 0.55
        if confirmed:
            scores[left, right] = scores[right, left] = 12
        tested.append(
            {
                "left": ids[left],
                "right": ids[right],
                "forward": forward,
                "backward": backward,
                "verified": confirmed,
            }
        )
    pd.DataFrame(tested).to_csv(directory / "composed_pairs.csv", index=False)
    l, r = np.triu_indices(len(ids), 1)
    new = fcluster(
        linkage(512.0 - scores[l, r], method="complete"), 500, criterion="distance"
    )
    old = fcluster(
        linkage(512.0 - original[l, r], method="complete"), 500, criterion="distance"
    )
    submitted = (
        pd.read_csv(SUBMISSION, dtype="string")
        .set_index("image_id")
        .loc[ids, "cluster"]
        .to_numpy()
    )
    if not np.array_equal(old[l] == old[r], submitted[l] == submitted[r]):
        raise ValueError("Direct-only reproduction does not match submitted clusters")
    new_joined, old_joined = new[l] == new[r], old[l] == old[r]
    if np.any(new_joined & (scores[l, r] < 12)):
        raise ValueError("Cluster contains an unsupported pair")
    pd.DataFrame({"image_id": ids, "cluster": new}).to_csv(
        directory / "clusters.csv", index=False
    )
    return {
        "experiment": name,
        "species": "TexasHornedLizards",
        "transitive_pairs_checked": len(tested),
        "transitive_pairs_verified": int(sum(row["verified"] for row in tested)),
        "baseline": {
            "ari": None,
            "clusters": len(set(old)),
            "same_cluster_pairs": int(old_joined.sum()),
        },
        "candidate": {
            "ari": None,
            "clusters": len(set(new)),
            "same_cluster_pairs": int(new_joined.sum()),
            "largest_cluster": int(pd.Series(new).value_counts().max()),
        },
        "additional_same_cluster_pairs": int((new_joined & ~old_joined).sum()),
    }


def main():
    if file_hash(SUBMISSION) != EXPECTED_SUBMISSION_SHA256:
        raise ValueError("The current competition baseline changed")
    protected_paths = (
        ROOT / "outputs/lynx_wildfusion/submission.csv",
        ROOT / "outputs/lynx_lightglue_finetune/competition_inference/submission.csv",
        SUBMISSION,
        BASE / "split_manifest.csv",
    )
    protected = {path: file_hash(path) for path in protected_paths}
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=8):
        result = []
        for measured in chain(
            salamander_experiments(),
            lynx_experiments(),
            (experiment() for experiment in (turtle_experiment, lizard_experiment)),
        ):
            name = measured["experiment"]
            write_json(OUTPUT / name / "metrics.json", measured)
            result.append(measured)
            print(name, measured["baseline"], measured["candidate"], flush=True)
    for path, digest in protected.items():
        if file_hash(path) != digest:
            raise ValueError(f"Experiment run modified {path}")
    write_json(OUTPUT / "metrics.json", result)
    comparison = []
    for entry in result:
        baseline, candidate = entry["baseline"]["ari"], entry["candidate"]["ari"]
        comparison.append(
            {
                "experiment": entry["experiment"],
                "species": entry["species"],
                "baseline_ari": baseline,
                "holdout_ari": candidate,
                "delta": (candidate - baseline) if candidate is not None else None,
                "prior_clusters": entry["baseline"]["clusters"],
                "clusters": entry["candidate"]["clusters"],
            }
        )
    pd.DataFrame(comparison).to_csv(OUTPUT / "comparison.csv", index=False)


if __name__ == "__main__":
    main()
