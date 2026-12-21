"""End-to-end baseline, with hidden competition labels kept out of tuning."""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from .analysis import analyze_embeddings, write_report
from .evaluation import evaluate_holdout, make_splits, make_submission, predict_queries, tune_parameters
from .features import FeatureConfig, extract_embeddings, read_metadata, write_json


def run(data_root=Path("/data/animal-clef-26-zcu-fav"), output=Path("/workspace/outputs/baseline"), *, batch_size=16, workers=8, precision="bf16", seed=2026):
    data_root, output = Path(data_root), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    metadata, sample = read_metadata(data_root)
    embeddings, manifest, cache_dir = extract_embeddings(metadata, data_root, output, config=FeatureConfig(precision=precision), batch_size=batch_size, workers=workers)
    splits = make_splits(metadata, embeddings, seed)
    splits.to_csv(output / "split_manifest.csv", index=False)
    print("SPLIT_COUNTS", splits.groupby(["dataset", "role"]).size().to_dict(), flush=True)
    selected, fallback, tuning = tune_parameters(splits, embeddings)
    tuning.to_csv(output / "tuning_trials.csv", index=False)
    parameters = {
        "selection_split": "tuning", "seed": seed,
        "per_dataset": {d: asdict(p) for d, p in selected.items()},
        "unlabelled_species_fallback": asdict(fallback),
        "fallback_note": "Median thresholds and modal k from labelled species; no TexasHornedLizards labels used",
    }
    write_json(output / "parameters.json", parameters)
    predictions, holdout, comparison = evaluate_holdout(splits, embeddings, selected, fallback)
    predictions.to_csv(output / "holdout_predictions.csv", index=False)
    comparison.to_csv(output / "knn_comparison.csv", index=False)
    print("HOLDOUT_METRICS", holdout, flush=True)
    # For competition inference, restore all labelled training images to the gallery.
    test, _ = predict_queries(metadata[metadata.split.eq("train")], metadata[metadata.split.eq("test")], embeddings, selected, fallback)
    test.to_csv(output / "test_predictions.csv", index=False)
    submission = make_submission(metadata, sample, test)
    submission.to_csv(output / "submission.csv", index=False)
    competition = {
        "status": "unavailable_missing_ground_truth",
        "rows": len(submission), "labelled_test_rows": int(metadata.loc[metadata.split.eq("test"), "identity"].ne("").sum()),
        "note": "Submission generated; no Kaggle upload performed. Supply independent ground truth to the score command.",
        "clusters_per_dataset": {str(d): int(g.cluster.nunique()) for d, g in test.groupby("dataset")},
        "known_matches_per_dataset": {str(d): int(g.known_match.sum()) for d, g in test.groupby("dataset")},
    }
    metrics = {
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "model": manifest, "cache_dir": str(cache_dir), "seed": seed,
        "parameters": parameters, "holdout": holdout, "competition_test": competition,
        "split_counts": splits.groupby(["dataset", "role"]).size().rename("rows").reset_index().to_dict(orient="records"),
    }
    metrics["embedding_analysis"] = analyze_embeddings(metadata, embeddings, splits, predictions, metrics, data_root, output)
    write_json(output / "metrics.json", metrics)
    write_report(metrics, output)
    print(f"BASELINE_COMPLETE global_holdout_ari={holdout['global_ari']:.6f} submission_rows={len(submission)} output={output}", flush=True)
    return metrics
