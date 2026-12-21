"""Export the validated lynx graph and the verified lizard triple for AnimalCLEF."""

from __future__ import annotations

import fcntl
import json
import os
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from animal_ablation.data import frozen_dataset
from experiments.decision_rules import reciprocal_overlap
from experiments.run_experiments import EXPECTED_SUBMISSION_SHA256, OUTPUT, SUBMISSION
from baseline.evaluation import Parameters, make_submission
from baseline.features import read_metadata, write_json
from lynx_experiments.common import DATA_ROOT
from lynx_experiments.local import file_hash
from lynx_experiments.submission import DATASET as LYNX
from lynx_experiments.submission import merge_only_lynxes, predict_competition

LIZARDS = "TexasHornedLizards"
LYNX_OUTPUT = ROOT / "outputs/lynx_wildfusion"
COMPETITION = LYNX_OUTPUT / "competition_inference"
DESTINATION = ROOT / "experiments/competition"


def read_json(path):
    return json.loads(path.read_text())


def with_reciprocal_graph(data, scores, rule, parameters):
    positions = data.index[data.split.eq("test")].to_numpy()
    block_index = np.ix_(positions, positions)
    block = scores[block_index]
    if not np.isfinite(block).all() or not np.array_equal(block, block.T):
        raise ValueError("Missing or asymmetric WildFusion query scores")
    weight = rule["jaccard_weight"]
    with threadpool_limits(limits=8):
        scores[block_index] = (1 - weight) * block + weight * reciprocal_overlap(
            block, rule["k_reciprocal"]
        )
    try:
        return predict_competition(
            data,
            scores,
            replace(
                parameters,
                known_min_cosine=rule["known"],
                cluster_min_cosine=rule["cluster"],
            ),
        )
    finally:
        scores[block_index] = block


def verify_lynx_holdout(data, rule, parameters, results):
    eligible = data.role.isin(["gallery", "holdout"])
    held = data.loc[eligible].copy()
    held["split"] = np.where(held.role.eq("gallery"), "train", "test")
    # Keep the original matrix indices for both gallery and holdout.
    path = LYNX_OUTPUT / "wildfusion_scores.npy"
    scores = np.load(path, mmap_mode="c", allow_pickle=False)
    if scores.shape != (len(data), len(data)):
        raise ValueError("Unexpected WildFusion validation matrix shape")
    predictions = with_reciprocal_graph(held, scores, rule, parameters)
    cached = pd.read_csv(results / "holdout.csv", dtype={"image_id": "string"})
    clusters = predictions.cluster.str.removeprefix(f"cluster_{LYNX}_")
    if (
        predictions.image_id.tolist() != cached.image_id.tolist()
        or clusters.tolist() != cached.cluster.tolist()
        or predictions.accepted_known.tolist() != cached.accepted_gallery.tolist()
    ):
        raise ValueError(
            "Export decision rule differs from the archived holdout"
        )
    ari = float(adjusted_rand_score(cached.identity, clusters))
    if ari != read_json(results / "metrics.json")["candidate"]["ari"]:
        raise ValueError("Holdout ARI differs from the archived experiment")
    return ari


def apply_lizard_partition(submission, lizard_ids, clusters):
    if clusters.image_id.duplicated().any() or set(clusters.image_id) != set(
        lizard_ids
    ):
        raise ValueError("Automatic cluster assignment must cover all lizard IDs once")
    current = submission.loc[submission.image_id.isin(lizard_ids)].copy()
    current["automatic_group"] = current.image_id.map(
        clusters.set_index("image_id").cluster
    )
    if (
        current.automatic_group.isna().any()
        or current.groupby("cluster").automatic_group.nunique().max() != 1
    ):
        raise ValueError("The transitive experiment split an existing lizard cluster")
    merged = []
    for _, members in current.groupby("automatic_group", sort=False):
        old_labels = members.cluster.value_counts()
        if len(old_labels) > 1:
            submission.loc[members.index, "cluster"] = old_labels.index[0]
            merged.append(members.image_id.tolist())
    return merged


def partition_stats(labels):
    sizes = labels.value_counts().to_numpy()
    return {
        "clusters": len(sizes),
        "largest_cluster": int(sizes.max()),
        "same_cluster_pairs": int((sizes * (sizes - 1) // 2).sum()),
    }


def run():
    baseline_digest = file_hash(SUBMISSION)
    if baseline_digest != EXPECTED_SUBMISSION_SHA256:
        raise ValueError("Expected the CSV from submission 58521685 as the base")
    metadata, sample = read_metadata(DATA_ROOT)
    previous = pd.read_csv(SUBMISSION, dtype="string")
    data, split_hash = frozen_dataset(DATA_ROOT, ROOT / "outputs/baseline", LYNX)
    config = read_json(COMPETITION / "config.json")
    cache = read_json(COMPETITION / "global_embeddings.json")
    if (
        config["split_sha256"] != split_hash
        or cache["config"]["image_ids"] != data.image_id.tolist()
    ):
        raise ValueError("Competition WildFusion cache is out of order")
    parameters = Parameters(**config["parameters"])
    graph = OUTPUT / "03_reciprocal_neighbors"
    rule = read_json(graph / "selection.json")
    holdout_ari = verify_lynx_holdout(data, rule, parameters, graph)
    score_path = COMPETITION / "wildfusion_scores.npy"
    scores = np.load(score_path, mmap_mode="c", allow_pickle=False)
    if scores.shape != (len(data), len(data)):
        raise ValueError("Unexpected WildFusion competition matrix shape")
    prior = predict_competition(data, scores, parameters)
    base_labels = previous.set_index("image_id").loc[prior.image_id, "cluster"]
    if prior.cluster.tolist() != base_labels.tolist():
        raise ValueError(
            "Cached competition scores did not reproduce the published lynx branch"
        )
    lynxes = with_reciprocal_graph(data, scores, rule, parameters)
    result = merge_only_lynxes(metadata, sample, previous, lynxes)

    lizard_path = OUTPUT / "06_lizard_transitive_registration" / "clusters.csv"
    clusters = pd.read_csv(lizard_path, dtype="string")
    dataset = result.image_id.map(metadata.set_index("image_id").dataset)
    lizard = dataset.eq(LIZARDS)
    merged = apply_lizard_partition(result, result.loc[lizard, "image_id"], clusters)
    lizard_before, lizard_after = [
        partition_stats(df.loc[lizard, "cluster"]) for df in (previous, result)
    ]
    lizard_experiment = read_json(lizard_path.with_name("metrics.json"))
    for actual, expected in (
        (lizard_before, lizard_experiment["baseline"]),
        (lizard_after, lizard_experiment["candidate"]),
    ):
        if any(actual[k] != expected[k] for k in ("clusters", "same_cluster_pairs")):
            raise ValueError(
                "Reproduced lizard clusters differ from the archived experiment"
            )
    result = make_submission(metadata, sample, result).astype("string")
    if not result.loc[~dataset.isin([LYNX, LIZARDS])].equals(
        previous.loc[~dataset.isin([LYNX, LIZARDS])]
    ):
        raise ValueError("Only the lynx and lizard branches may change")
    if file_hash(SUBMISSION) != baseline_digest:
        raise ValueError("The baseline changed during export")

    path = DESTINATION / "submission.csv"
    temporary = path.with_suffix(".tmp")
    result.to_csv(temporary, index=False)
    if not pd.read_csv(temporary, dtype="string").equals(result):
        raise ValueError("Submission CSV round trip failed")
    if path.exists() and file_hash(path) != file_hash(temporary):
        raise ValueError("The previous export at this path has different predictions")
    os.replace(temporary, path)
    lynxes.to_csv(DESTINATION / "lynx_predictions.csv", index=False)
    report = {
        "csv_sha256": file_hash(path),
        "rows": len(result),
        "reference_submission_id": 58521685,
        "reference_csv_sha256": baseline_digest,
        "split_sha256": split_hash,
        "lynx_scores_sha256": file_hash(score_path),
        "lizard_partition_sha256": file_hash(lizard_path),
        "lynx_parameters": {"gallery_k": parameters.k, **rule},
        "lynx_holdout_ari_reproduced": holdout_ari,
        "original_lynx_rows_reproduced": len(prior),
        "lynx_before": {
            **partition_stats(prior.cluster),
            "accepted_known": int(prior.accepted_known.sum()),
        },
        "lynx_after": {
            **partition_stats(lynxes.cluster),
            "accepted_known": int(lynxes.accepted_known.sum()),
        },
        "lizard_before": lizard_before,
        "lizard_after": lizard_after,
        "merged_lizard_ids": merged,
        "changed_labels_by_species": (result.cluster != previous.cluster)
        .groupby(dataset)
        .sum()
        .to_dict(),
    }
    write_json(DESTINATION / "submission_manifest.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    DESTINATION.mkdir(parents=True, exist_ok=True)
    with (DESTINATION / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run()
