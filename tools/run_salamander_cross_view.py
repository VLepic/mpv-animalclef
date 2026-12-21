"""Train and validate a gallery-only projection for top and right salamander photos."""

from __future__ import annotations

import argparse
import fcntl
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import adjusted_rand_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from baseline.features import write_json
from salamander.cross_view import (
    CHECKPOINT_EPOCHS,
    LEARNING_RATE,
    MODEL,
    PROJECTION_DIM,
    REVISION,
    SEED,
    TEMPERATURE,
    WEIGHT_DECAY,
    apply_links,
    embed_crops,
    fit_projection,
    opposite_pairs,
    projection_ap,
    reciprocal_links,
    sha256,
    tune_links,
)
from salamander.data import frozen_salamanders
from salamander.evaluation import Thresholds, evaluate
from tools.run_salamander_wildfusion import LOCAL, load_scores

VARIANTS = {
    "d": "D · žluté skvrny + SuperPoint/LightGlue",
    "frozen": "D + zamražený DINOv2",
    "projection": "D + naučená projekce DINOv2",
}


def pair_results(predictions, clusters):
    top, right, truth = opposite_pairs(predictions)
    joined = (
        clusters.loc[top].to_numpy()[:, None] == clusters.loc[right].to_numpy()[None, :]
    )
    baseline = (
        predictions.cluster.loc[top].to_numpy()[:, None]
        == predictions.cluster.loc[right].to_numpy()[None, :]
    )
    if not joined[baseline].all():
        raise ValueError("Cross-view links split an existing cluster")
    new_links = joined & ~baseline
    return {
        "cross_view_pairs_same_identity": int(truth.sum()),
        "cross_view_true_joins": int((joined & truth).sum()),
        "cross_view_false_joins": int((joined & ~truth).sum()),
        "new_cross_view_true_joins": int((new_links & truth).sum()),
        "new_cross_view_false_joins": int((new_links & ~truth).sum()),
    }


def cross_view_retrieval(rows, query, scores, *, local):
    gallery = rows[rows.role.eq("gallery")]
    hits = query.identity.to_numpy()[:, None] == gallery.identity.to_numpy()[None, :]
    query_view = query.orientation.to_numpy()[:, None]
    gallery_view = gallery.orientation.to_numpy()[None, :]
    opposite = ((query_view == "right") & (gallery_view == "top")) | (
        (query_view == "top") & (gallery_view == "right")
    )
    relevant = (hits & opposite).any(axis=1) & ~(
        hits & (query_view == gallery_view)
    ).any(axis=1)
    similarities = np.where(opposite, scores, -np.inf)
    nearest = similarities.argmax(axis=1)
    index = np.arange(len(query))
    correct = hits[index, nearest]
    if local:
        correct &= similarities[index, nearest] > 0
    return {"queries": int(relevant.sum()), "correct": int(correct[relevant].sum())}


def compare_split(rows, baseline, vectors, tuning_choices, output, role):
    measures, proposed = {}, []
    for name, label in VARIANTS.items():
        with_links = name != "d"
        if with_links:
            links = reciprocal_links(baseline, vectors[name])
            threshold = tuning_choices[name]["threshold"]
            clusters = apply_links(baseline, links, threshold)
            proposed.extend(
                {
                    "variant": name,
                    "split": role,
                    "top": left,
                    "right": right,
                    "cosine": score,
                    "applied": score >= threshold,
                }
                for left, right, score in links
            )
        else:
            threshold, links, clusters = None, [], baseline.cluster

        for view, split in baseline.groupby("orientation"):
            if adjusted_rand_score(split.cluster, clusters.loc[split.index]) != 1:
                raise ValueError(f"Linking changed grouping within {view}")
        unknown = ~baseline.is_known
        measures[name] = {
            "label": label,
            "ari": float(adjusted_rand_score(baseline.identity, clusters)),
            "unknown_ari": float(
                adjusted_rand_score(baseline.identity[unknown], clusters[unknown])
            ),
            "predicted_clusters": int(clusters.nunique()),
            "threshold": threshold,
            "applied_cluster_links": sum(score >= threshold for _, _, score in links),
            **pair_results(baseline, clusters),
        }
        if with_links:
            gallery = rows.index[rows.role.eq("gallery")]
            similarities = vectors[name][baseline.index] @ vectors[name][gallery].T
            measures[name]["cross_view_retrieval"] = cross_view_retrieval(
                rows, baseline, similarities, local=False
            )
            measures[name]["cross_view_ap"] = projection_ap(baseline, vectors[name])
        baseline.assign(baseline_cluster=baseline.cluster, cluster=clusters).to_csv(
            output / f"{name}_{role}.csv",
            index=False,
        )
    return measures, proposed


def run(data_root, output, device_name):
    from huggingface_hub import snapshot_download

    torch.set_num_threads(4)
    source = ROOT / "outputs/salamander_ablation"
    all_rows, split_hash = frozen_salamanders(data_root, ROOT / "outputs/baseline")
    raw, source_hashes, previous = load_scores(all_rows, source, split_hash)
    validation = all_rows.index[all_rows.role.ne("competition_test")].to_numpy()
    rows = all_rows.loc[validation].reset_index(drop=True)
    local = raw[LOCAL][np.ix_(validation, validation)]
    segmentation = json.loads((source / "segmentation_manifest.json").read_text())
    model_path = ROOT / "models/dinov2-small" / REVISION
    filenames = ("config.json", "preprocessor_config.json", "model.safetensors")
    if not all((model_path / filename).is_file() for filename in filenames):
        snapshot_download(
            MODEL,
            revision=REVISION,
            token=False,
            local_dir=model_path,
            allow_patterns=filenames,
        )

    if device_name == "auto":
        device_name = (
            "cuda"
            if torch.cuda.is_available() and torch.cuda.mem_get_info()[0] >= 2 * 2**30
            else "cpu"
        )
    device = torch.device(device_name)
    embeddings, manifest = embed_crops(
        rows,
        segmentation,
        model_path,
        output,
        device=device,
        batch_size=16 if device.type == "cuda" else 8,
    )
    if embeddings.shape != (len(rows), 384):
        raise ValueError("Unexpected DINOv2 embedding shape")

    original = previous["variants"]["D_spots_local"]
    parameters = Thresholds(**original["parameters"])
    _, tuning = evaluate(rows, local, parameters, kind="matches", role="tuning")
    projection, best, training_history, training_counts = fit_projection(
        rows, embeddings
    )
    tuning_choices, tuning_trials = {}, []
    vectors = {"frozen": embeddings, "projection": projection}
    for name, value in vectors.items():
        choice, trials = tune_links(tuning, reciprocal_links(tuning, value))
        tuning_choices[name] = choice
        tuning_trials.extend({"variant": name, **trial} for trial in trials)
    baseline_tuning_ari = float(adjusted_rand_score(tuning.identity, tuning.cluster))
    tuning_aris = {"d": baseline_tuning_ari}
    tuning_aris.update(
        (name, choice["tuning_ari"]) for name, choice in tuning_choices.items()
    )
    selected = max(tuning_aris, key=tuning_aris.get)
    frozen_selection = {
        "split_sha256": split_hash,
        "checkpoint_epoch": best["epoch"],
        "checkpoint_tuning_ap": best["tuning_cross_view_ap"],
        "baseline_tuning_ari": baseline_tuning_ari,
        "tuning_choices": tuning_choices,
        "selected_by_tuning": selected,
    }
    write_json(output / "selection.json", frozen_selection)
    checkpoint = output / "projection.pt"
    temp = checkpoint.with_suffix(".tmp")
    torch.save(
        {"input_dim": embeddings.shape[1], "output_dim": PROJECTION_DIM, **best}, temp
    )
    temp.replace(checkpoint)

    tuning_results, tuning_links = compare_split(
        rows, tuning, vectors, tuning_choices, output, "tuning"
    )
    control, holdout = evaluate(rows, local, parameters, kind="matches")
    saved = pd.read_csv(
        source / "D_spots_local_holdout.csv", dtype={"image_id": "string"}
    )
    if (
        holdout.image_id.tolist() != saved.image_id.tolist()
        or adjusted_rand_score(saved.cluster, holdout.cluster) != 1
        or not np.isclose(control["ari"], original["ari"], rtol=0, atol=1e-12)
    ):
        raise ValueError("Variant D did not reproduce the previous holdout")
    holdout_results, holdout_links = compare_split(
        rows, holdout, vectors, tuning_choices, output, "holdout"
    )
    for baseline, results in [(tuning, tuning_results), (holdout, holdout_results)]:
        gallery = rows.index[rows.role.eq("gallery")]
        similarity = local[np.ix_(baseline.index, gallery)]
        results["d"]["cross_view_retrieval"] = cross_view_retrieval(
            rows, baseline, similarity, local=True
        )

    comparison = pd.DataFrame(
        [
            {"variant": name, "tuning_ari": tuning_results[name]["ari"], **metrics}
            for name, metrics in holdout_results.items()
        ]
    ).drop(columns=["cross_view_retrieval"])
    comparison.to_csv(output / "comparison.csv", index=False)
    pd.DataFrame(tuning_trials).to_csv(output / "tuning_trials.csv", index=False)
    pd.DataFrame(tuning_links + holdout_links).to_csv(
        output / "cluster_links.csv", index=False
    )
    training_history.to_csv(output / "training_history.csv", index=False)
    write_json(
        output / "metrics.json",
        {
            "status": "complete",
            "finished_utc": datetime.now(UTC).isoformat(),
            "split_counts": rows.role.value_counts().to_dict(),
            "baseline_d_sha256": source_hashes[LOCAL],
            "baseline_d_parameters": original["parameters"],
            "selection": frozen_selection,
            "encoder": {
                name: manifest[name]
                for name in (
                    "device",
                    "peak_torch_mib",
                    "dimension",
                    "count",
                    "embeddings_sha256",
                )
            },
            "projection": {
                "checkpoint_sha256": sha256(checkpoint),
                "dimensions": [embeddings.shape[1], PROJECTION_DIM],
                "parameter_count": embeddings.shape[1] * PROJECTION_DIM,
                "temperature": TEMPERATURE,
                "optimizer": "AdamW",
                "learning_rate": LEARNING_RATE,
                "weight_decay": WEIGHT_DECAY,
                "seed": SEED,
                "checkpoint_epochs": CHECKPOINT_EPOCHS,
                **training_counts,
            },
            "tuning": tuning_results,
            "holdout": holdout_results,
        },
    )
    print(comparison.to_string(index=False), flush=True)
    print(json.dumps(frozen_selection, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root", type=Path, default=Path("/data/animal-clef-26-zcu-fav")
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    output = ROOT / "outputs/salamander_dinov2_cross_view"
    output.mkdir(parents=True, exist_ok=True)
    with (output / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.data_root, output, args.device)
