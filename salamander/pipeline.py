"""Run four preprocessing/matching variants on the unchanged salamander split."""

from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from baseline.features import extract_embeddings, write_json
from .data import frozen_salamanders, required_pairs
from .evaluation import evaluate, tune
from .local import extract_local, pairwise_scores

VARIANTS = {
    "A_original_mega": "Původní RGB + MegaDescriptor",
    "B_sam_mega": "SAM RGB na černé + MegaDescriptor",
    "C_sam_local": "SAM RGB na černé + SuperPoint/LightGlue",
    "D_spots_local": "Žlutý vzor + SuperPoint/LightGlue",
}


def run(data_root=Path("/data/animal-clef-26-zcu-fav"), baseline_output=Path("/workspace/outputs/baseline"),
        output=Path("/workspace/outputs/salamander_ablation"), checkpoint=Path("/workspace/models/sam3.1_multiplex.pt"),
        sam_python=Path("/config/home/.venvs/sam3/bin/python"), *, batch_size=32, compile_model=False):
    import torch

    torch.set_num_threads(8)
    data_root, baseline_output, output = Path(data_root), Path(baseline_output), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    data, split_hash = frozen_salamanders(data_root, baseline_output)
    data.to_csv(output / "input_rows.csv", index=False)
    write_json(output / "status.json", {"stage": "segmentation", "split_sha256": split_hash})
    subprocess.run([str(sam_python), "-u", "-m", "salamander.segmentation", "--input-csv", str(output/"input_rows.csv"),
                    "--data-root", str(data_root), "--output", str(output), "--checkpoint", str(checkpoint)], check=True,
                   cwd=Path(__file__).resolve().parents[1])
    segmentation = json.loads((output / "segmentation_manifest.json").read_text())
    if segmentation["status"] != "complete":
        raise RuntimeError("Segmentation did not cover every salamander")
    root = Path(segmentation["root"])
    records = pd.DataFrame(json.loads((root / "records.json").read_text())).set_index("image_id").loc[data.image_id]
    records.to_csv(output / "mask_qc.csv", index=True)
    baseline_metrics = json.loads((baseline_output / "metrics.json").read_text())
    original = np.load(Path(baseline_metrics["cache_dir"])/"embeddings.npy", mmap_mode="r")
    original = np.asarray(original[data.global_index], dtype="float32")
    write_json(output / "status.json", {"stage": "masked_megadescriptor", "split_sha256": split_hash})
    masked = data.copy()
    masked["path"] = [str(Path(segmentation["signature"][:16]) / path) for path in records.rgb_path]
    features, masked_manifest, _ = extract_embeddings(masked, output/"processed", output/"megadescriptor", batch_size=16, workers=8)
    score_matrices = {
        "A_original_mega": np.clip(original @ original.T, -1, 1),
        "B_sam_mega": np.clip(np.asarray(features) @ np.asarray(features).T, -1, 1),
    }
    provenance = {"A_original_mega": baseline_metrics["model"], "B_sam_mega": masked_manifest}
    results, summaries, trials_all = {}, [], []

    def finish_variant(name, scores, kind):
        parameters, trials = tune(data, scores, kind)
        result, predictions = evaluate(data, scores, parameters, kind=kind)
        if name == "A_original_mega":
            previous = baseline_metrics["holdout"]["per_dataset"]["SalamanderID2025"]
            if not np.isclose(result["ari"], previous["ari"], atol=1e-6):
                raise AssertionError("Control A does not reproduce original holdout ARI")
        results[name] = {"label": VARIANTS[name], "kind": kind, **result}
        predictions.to_csv(output / f"{name}_holdout.csv", index=False)
        trials["variant"] = name
        trials_all.append(trials)
        summaries.append({"variant": name, "label": VARIANTS[name], "holdout_ari": result["ari"],
                          "known_top1_accuracy": result["known_top1_accuracy"], "known_recall_at5_images": result["known_recall_at5_images"],
                          "known_detection_roc_auc": result["known_detection_roc_auc"], "known_queries": result["known_queries"],
                          "unknown_queries": result["unknown_queries"], "known_threshold": parameters.known,
                          "cluster_threshold": parameters.cluster, "score_kind": kind})
        write_json(output / "partial_results.json", results)
        pd.DataFrame(summaries).to_csv(output / "comparison.csv", index=False)
        print("ABLATION_RESULT", name, json.dumps(result), flush=True)

    for name, scores in score_matrices.items():
        np.save(output / f"{name}_scores.npy", scores, allow_pickle=False)
        finish_variant(name, scores, "cosine")
    pairs = required_pairs(data)
    for name, column in [("C_sam_local", "rgb_path"), ("D_spots_local", "spot_path")]:
        write_json(output / "status.json", {"stage": name, "split_sha256": split_hash, "pairs": len(pairs)})
        arrays, feature_manifest = extract_local(data, root, records[column].tolist(), output, name, segmentation["signature"])
        scores, match_manifest = pairwise_scores(data, pairs, arrays, feature_manifest, output, name,
                                                 batch_size=batch_size, compile_model=compile_model)
        provenance[name] = {"features": feature_manifest, "matching": match_manifest}
        finish_variant(name, scores, "matches")
    # A is a numerical/protocol control: it must reproduce the previous result.
    if hashlib.sha256((baseline_output/"split_manifest.csv").read_bytes()).hexdigest() != split_hash:
        raise AssertionError("Validation split changed during experiment")
    counts = data.role.value_counts().astype(int).to_dict()
    metrics = {"status": "complete", "finished_utc": datetime.now(timezone.utc).isoformat(),
               "split_sha256": split_hash, "split_counts": counts, "variants": results,
               "segmentation": segmentation, "model_provenance": provenance,
               "gallery_matching": "exhaustive; no global-embedding shortlist",
               "local_pairs_per_variant": len(pairs), "local_keypoints": 256, "local_confidence": .65,
               "classifier": "1-NN for every variant; thresholds selected on tuning only",
               "caveat": "Repeated experiments on this existing holdout are exploratory; no hidden Kaggle test labels are available."}
    write_json(output / "metrics.json", metrics)
    write_json(output / "selected_parameters.json", {name: result["parameters"] for name, result in results.items()})
    pd.concat(trials_all).to_csv(output / "tuning_trials.csv", index=False)
    from .report import make_report

    make_report(data, data_root, output, metrics)
    write_json(output / "status.json", {"stage": "complete", "split_sha256": split_hash})
    print("SAM_ABLATION_COMPLETE", output, flush=True)
    return metrics
