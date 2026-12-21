"""Frozen WildFusion inference for lynxes; preserve every other species' CSV row."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from threadpoolctl import threadpool_limits

from baseline.evaluation import Parameters, make_submission, vote_neighbors
from baseline.features import read_metadata, write_json
from .common import DATA_ROOT, ROOT, inputs, protected_snapshot, verify_protected
from .fusion import CachedPipeline, candidate_pairs, fit_calibration
from .local import extract, file_hash, match

DATASET = "LynxID2025"


def competition_rows(data):
    if not set(data.split).issubset({"train", "test"}):
        raise ValueError("Unexpected competition split")
    if not data.split.eq("train").any() or not data.split.eq("test").any():
        raise ValueError("Competition inference requires train and test images")
    result = data.copy()
    result["role"] = np.where(result.split.eq("train"), "gallery", "competition_test")
    result.loc[result.split.eq("test"), "identity"] = ""
    return result


def competition_pairs(data, scores, budget=100):
    proxy = competition_rows(data)
    proxy.loc[proxy.role.eq("competition_test"), "role"] = "holdout"
    return candidate_pairs(proxy, scores, budget)


def predict_competition(data, scores, parameters):
    """Same decision rule as validation, without scoring blank test identities."""
    inference = competition_rows(data)
    gallery = inference[inference.role.eq("gallery")]
    query = inference[inference.role.eq("competition_test")]
    similarity = scores[np.ix_(query.index, gallery.index)]
    if not np.isfinite(similarity).all():
        raise ValueError("Missing competition query-gallery scores")
    ranking = np.argsort(-similarity, axis=1, kind="stable")[:, : min(5, len(gallery))]
    values = np.take_along_axis(similarity, ranking, axis=1)
    predicted, confidence = vote_neighbors(gallery, values, ranking, parameters.k)
    accepted = confidence >= parameters.known_min_cosine
    clusters = np.array(
        [
            f"cluster_{DATASET}_known_{identity}" if yes else ""
            for identity, yes in zip(predicted, accepted)
        ],
        dtype=object,
    )
    rejected = np.flatnonzero(~accepted)
    if len(rejected) > 1:
        indices = query.index.to_numpy()[rejected]
        block = scores[np.ix_(indices, indices)]
        if not np.isfinite(block).all():
            raise ValueError("Missing competition query-query scores")
        distances = np.clip(1.0 - block.astype("float64"), 0, 1)
        np.fill_diagonal(distances, 0)
        groups = fcluster(
            linkage(squareform(distances, checks=True), method="average"),
            1.0 - parameters.cluster_min_cosine,
            criterion="distance",
        )
    else:
        groups = np.ones(len(rejected), dtype=int)
    clusters[rejected] = [f"cluster_{DATASET}_new_{n}" for n in groups]
    result = query[["image_id", "dataset", "orientation"]].copy()
    result["cluster"] = clusters
    result["nearest_image_id"] = gallery.image_id.to_numpy()[ranking[:, 0]]
    result["predicted_identity"] = predicted
    result["confidence"] = confidence
    result["accepted_known"] = accepted
    return result


def merge_only_lynxes(metadata, sample, previous, replacement):
    if previous.image_id.tolist() != sample.image_id.tolist():
        raise ValueError("Previous submission order differs from sample")
    make_submission(metadata, sample, previous)
    expected = set(
        metadata.loc[
            metadata.split.eq("test") & metadata.dataset.eq(DATASET), "image_id"
        ]
    )
    if replacement.image_id.duplicated().any() or set(replacement.image_id) != expected:
        raise ValueError("Replacement must contain exactly the lynx test IDs once each")
    result = previous.copy()
    changed = result.image_id.isin(expected)
    result.loc[changed, "cluster"] = result.loc[changed, "image_id"].map(
        replacement.set_index("image_id").cluster
    )
    result = make_submission(metadata, sample, result)
    if result.loc[~changed].values.tolist() != previous.loc[~changed].values.tolist():
        raise AssertionError("Non-lynx predictions changed")
    if result.cluster.eq("").any():
        raise AssertionError("Empty cluster label")
    return result


def frozen_calibrators(data, validated_vectors, metrics):
    """Reconstruct the exact saved fit, using only the original tuning pairs."""
    with threadpool_limits(limits=8):
        global_scores = np.clip(validated_vectors @ validated_vectors.T, -1, 1)
    local_scores = np.load(
        Path(metrics["matching"]["root"]) / "scores.npy", mmap_mode="r"
    )
    models, records = fit_calibration(data, global_scores, local_scores)
    if records != metrics["calibration"]:
        raise ValueError("Reconstructed calibration differs from frozen validation")
    return models


def final_embeddings(data, paths, work, final_manifest):
    import torch
    from lynx_finetune.core import extract as extract_embeddings
    from lynx_finetune.inference import load_encoder

    checkpoint = Path(final_manifest["checkpoint"])
    if file_hash(checkpoint) != final_manifest["checkpoint_sha256"]:
        raise ValueError("Final encoder checkpoint checksum differs")
    config = {
        "checkpoint_sha256": final_manifest["checkpoint_sha256"],
        "image_ids": data.image_id.tolist(),
        "preprocessing": "rgb-resize-bilinear-384-mean0.5-std0.5-v1",
        "purpose": "all-train final encoder; competition inference only",
    }
    cache = work / "global_embeddings.npy"
    manifest_path = work / "global_embeddings.json"
    if cache.exists() and manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest["config"] != config:
            raise ValueError("Existing global embedding cache belongs to another model")
        if file_hash(cache) != manifest["sha256"]:
            raise ValueError("Global embedding cache checksum differs")
        vectors = np.load(cache, allow_pickle=False)
    else:
        write_json(
            work / "status.json",
            {"stage": "extracting_final_megadescriptor", "images": len(data)},
        )
        model, info = load_encoder(checkpoint)
        train = data[data.split.eq("train")]
        if info.get("purpose") != "final_all_labelled_train" or set(
            info["classes"]
        ) != set(train.identity.astype(str)):
            raise ValueError(
                "Final encoder was not trained on exactly the labelled lynx identities"
            )
        if info["config"].get("augmentation_policy", "mild") != "mild":
            raise ValueError("Competition encoder must use the validated mild policy")
        vectors = extract_embeddings(model, data, paths, data.index.to_numpy())
        temporary = work / "global_embeddings.tmp.npy"
        np.save(temporary, vectors, allow_pickle=False)
        os.replace(temporary, cache)
        write_json(
            manifest_path,
            {
                "config": config,
                "shape": list(vectors.shape),
                "sha256": file_hash(cache),
            },
        )
        del model
        torch.cuda.empty_cache()
    if vectors.shape != (len(data), 1536) or not np.isfinite(vectors).all():
        raise ValueError("Invalid competition embeddings")
    if not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-4):
        raise ValueError("Competition embeddings are not L2 normalized")
    return vectors


def fused_competition_scores(data, global_scores, local_scores, models):
    from wildlife_tools.similarity.wildfusion import WildFusion

    inference = competition_rows(data)
    gallery = inference.index[inference.role.eq("gallery")].to_numpy()
    query = inference.index[inference.role.eq("competition_test")].to_numpy()
    official = WildFusion(
        calibrated_pipelines=[
            CachedPipeline(global_scores, models[0]),
            CachedPipeline(local_scores, models[1]),
        ]
    )
    result = np.full(global_scores.shape, np.nan, dtype="float64")
    cross = official(query, gallery)
    result[np.ix_(query, gallery)] = cross
    result[np.ix_(gallery, query)] = cross.T
    block = official(query, query)
    result[np.ix_(query, query)] = (block + block.T) / 2
    np.fill_diagonal(result, 1)
    return result


def record_submission(report):
    result_path = ROOT / "outputs/lynx_wildfusion/kaggle_result.json"
    result = json.loads(result_path.read_text()) if result_path.exists() else None
    if result is not None and result.get("submission_sha256") != report["sha256"]:
        result = None
    state = "CSV vytvořeno, Kaggle skóre zatím nezměřeno."
    kaggle_line = ""
    index_result = "Nové CSV; Kaggle skóre čeká"
    if result is not None:
        state = "Kaggle skóre nahlášeno uživatelem."
        kaggle_line = (
            f"**Kaggle výsledek:** **{result['score']:.5f}**, změna **{result['delta']:+.5f}** "
            f"proti {result['previous_score']:.5f}. Jde o celý kombinovaný submission, nikoli samostatné skóre rysů. "
            f"Nahlášeno uživatelem {result['reported_on']}; nezávisle neověřeno. "
            "[Záznam skóre](../../outputs/lynx_wildfusion/kaggle_result.json).\n"
        )
        index_result = (
            f"Kaggle **{result['score']:.5f}**; změna **{result['delta']:+.5f}**"
        )
    target = ROOT / "docs/methods/17_submission_wildfusion_rysi.md"
    target.write_text(
        f"""# 17 – Submission: WildFusion pro rysy

**Datum:** {report["created_utc"][:10]}. **Stav:** {state}

**Metoda rysů:** SAM RGB výřezy → finální MegaDescriptor z metody 14 (2957 snímků / 77 identit, mírné augmentace, 3 epochy) + ALIKED-n16/LightGlue. Oficiální WildFusion průměruje kalibrovaná skóre. V galerii je celý označený train; dotazy jsou 946 soutěžních testů.
**Pevné nastavení z metody 15:** k=5, přijetí známé identity od 0.4, average-link clustering od 0.075; top 100 query–gallery a query–query, 512 bodů / delší strana 512 px, confidence 0.65. Nevybrané lokální páry mají 0 shod. Kalibrace se přesně rekonstruuje z původních tuning párů; test se neladí.
**Ostatní datasety:** 689 mloků zachovává žlutý vzor + SuperPoint/LightGlue; 500 želv původní MD a 274 ještěrů původní fallback. Všech {report["other_rows_preserved"]} ne-rysích řádků je shodných s předchozím submission se skóre 0.27383.
**Výstup:** [submission.csv](../../outputs/lynx_wildfusion/submission.csv), {report["rows"]} řádků; pořadí i ID odpovídají sample. Rysi: {report["lynx_clusters"]} clusterů, {report["accepted_known_lynxes"]} přijatých známých dotazů; {report["local_pairs"]} lokálních párů.
**Validace metody:** ARI 0.256092 / kNN známých 87.11 % patří galerijnímu validačnímu encoderu z metody 15. Finální encoder už viděl všechna označená data a vlastní nezávislé holdout skóre nemá. Výsledek soutěžní inference se eviduje samostatně.
{kaggle_line}\
**SHA256 CSV:** `{report["sha256"]}`.
**Reprodukce:** `python tools/generate_wildfusion_submission.py`.
**Audit:** [manifest](../../outputs/lynx_wildfusion/submission_manifest.json). Předchozí CSV, modely i validační výsledky jsou zachované. CSV se na Kaggle automaticky neodesílá.
""",
        encoding="utf-8",
    )
    index = ROOT / "docs/methods/README.md"
    rows = [
        row for row in index.read_text().splitlines() if not row.startswith("| [17 –")
    ]
    line = f"| [17 – Submission: WildFusion rysů](17_submission_wildfusion_rysi.md) | Všechny datasety | {index_result} |"
    anchor = "| [16 – Silnější augmentace pro rysy]"
    position = next(i for i, row in enumerate(rows) if row.startswith(anchor)) + 1
    rows.insert(position, line)
    index.write_text("\n".join(rows) + "\n", encoding="utf-8")


def _run(destination, batch_size):
    import torch

    torch.set_num_threads(8)
    output = ROOT / "outputs/lynx_wildfusion"
    work = output / "competition_inference"
    work.mkdir(parents=True, exist_ok=True)
    previous_path = ROOT / "outputs/salamander_ablation/submission.csv"
    if destination.resolve() in {
        previous_path.resolve(),
        (ROOT / "outputs/baseline/submission.csv").resolve(),
    }:
        raise ValueError("New submission must not overwrite a previous baseline")
    protected = protected_snapshot(work)
    write_json(work / "status.json", {"stage": "preparing_frozen_inference"})
    data, split_hash, weak, validated_vectors, paths = inputs()
    metrics_path = output / "metrics.json"
    metrics = json.loads(metrics_path.read_text())
    if (
        metrics["status"] != "complete"
        or metrics["split_sha256"] != split_hash
        or metrics["config"]["version"] != "lynx-wildfusion-v3-native-calibration"
    ):
        raise ValueError(
            "A completed WildFusion validation on the frozen split is required"
        )
    parameters = Parameters(**metrics["variants"]["wildfusion"]["parameters"])
    if metrics["selected_by_tuning"] != "wildfusion":
        raise ValueError("WildFusion was not selected by tuning")
    final_path = ROOT / "outputs/lynx_finetune/final_all_train/manifest.json"
    final_manifest = json.loads(final_path.read_text())
    if (
        final_manifest["status"] != "complete"
        or final_manifest["competition_test_rows_used"] != 0
    ):
        raise ValueError("A completed train-only final encoder is required")
    train = data[data.split.eq("train")]
    if (
        final_manifest["training_images"] != len(train)
        or final_manifest["training_identities"] != train.identity.nunique()
    ):
        raise ValueError("Final encoder training metadata differs")
    source_paths = [
        previous_path,
        metrics_path,
        final_path,
        output / "calibration.json",
        ROOT / "outputs/lynx_finetune/evaluated_embeddings.npy",
        Path(metrics["matching"]["root"]) / "scores.npy",
    ]
    source_hashes = {str(p): file_hash(p) for p in source_paths}
    config = {
        "method": "wildfusion_final_mild_all_train_v1",
        "parameters": metrics["variants"]["wildfusion"]["parameters"],
        "checkpoint_sha256": final_manifest["checkpoint_sha256"],
        "source_hashes": source_hashes,
        "split_sha256": split_hash,
        "candidate_budget": 100,
        "test_used_for_training_calibration_or_tuning": False,
    }
    config_path = work / "config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError(
            "Competition inference directory belongs to another configuration"
        )
    write_json(config_path, config)
    models = frozen_calibrators(data, validated_vectors, metrics)
    vectors = final_embeddings(data, paths, work, final_manifest)
    with threadpool_limits(limits=8):
        global_scores = np.clip(vectors @ vectors.T, -1, 1)
    pairs = competition_pairs(data, global_scores, 100)
    np.save(work / "candidate_pairs.npy", pairs, allow_pickle=False)
    print(
        "LYNX_COMPETITION",
        json.dumps(
            {
                "gallery": len(train),
                "queries": int(data.split.eq("test").sum()),
                "pairs": len(pairs),
                "parameters": config["parameters"],
            }
        ),
        flush=True,
    )
    arrays, feature_manifest = extract(
        data, paths, work, weak["signature"], include_test=True
    )
    local_scores, matching_manifest = match(
        data, pairs, arrays, feature_manifest, work, batch_size=batch_size
    )
    scores = fused_competition_scores(data, global_scores, local_scores, models)
    np.save(work / "wildfusion_scores.npy", scores, allow_pickle=False)
    predictions = predict_competition(data, scores, parameters)
    predictions.to_csv(work / "lynx_predictions.csv", index=False)
    metadata, sample = read_metadata(DATA_ROOT)
    previous = pd.read_csv(previous_path, dtype="string").fillna("")
    result = merge_only_lynxes(metadata, sample, previous, predictions)
    verify_protected(protected)
    if any(file_hash(Path(p)) != checksum for p, checksum in source_hashes.items()):
        raise AssertionError("Source artifacts changed during submission inference")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp")
    result.to_csv(temporary, index=False)
    reread = pd.read_csv(temporary, dtype="string").fillna("")
    if reread.values.tolist() != result.values.tolist():
        raise AssertionError("CSV round-trip changed identifiers or labels")
    make_submission(metadata, sample, reread)
    os.replace(temporary, destination)
    non_lynx = ~result.image_id.isin(predictions.image_id)
    report = {
        "status": "complete",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "file": str(destination),
        "sha256": file_hash(destination),
        "rows": len(result),
        "replaced_lynx_rows": len(predictions),
        "other_rows_preserved": int(non_lynx.sum()),
        "sample_order_preserved": True,
        "other_predictions_preserved": True,
        "previous_submission": str(previous_path),
        "previous_submission_sha256": source_hashes[str(previous_path)],
        "parameters": config["parameters"],
        "calibration_frozen_from_original_tuning": True,
        "final_encoder": final_manifest,
        "local_pairs": len(pairs),
        "features": feature_manifest,
        "matching": matching_manifest,
        "lynx_clusters": int(predictions.cluster.nunique()),
        "accepted_known_lynxes": int(predictions.accepted_known.sum()),
        "actual_changed_csv_values": int((result.cluster != previous.cluster).sum()),
        "validation_method_ari": metrics["variants"]["wildfusion"]["ari"],
        "final_encoder_holdout_ari": None,
        "test_score": None,
        "kaggle_upload_performed": False,
        "source_hashes": source_hashes,
        "protected_artifacts": protected,
    }
    write_json(output / "submission_manifest.json", report)
    record_submission(report)
    write_json(
        work / "status.json",
        {
            "stage": "complete",
            "submission": str(destination),
            "sha256": report["sha256"],
        },
    )
    print(
        "WILDFUSION_SUBMISSION_READY",
        json.dumps(
            {
                k: report[k]
                for k in [
                    "file",
                    "sha256",
                    "rows",
                    "replaced_lynx_rows",
                    "other_rows_preserved",
                    "lynx_clusters",
                ]
            }
        ),
        flush=True,
    )
    return report


def run(destination=None, *, batch_size=32):
    import fcntl

    if batch_size < 1:
        raise ValueError("Batch size must be positive")
    output = ROOT / "outputs/lynx_wildfusion/competition_inference"
    output.mkdir(parents=True, exist_ok=True)
    destination = Path(destination) if destination else output.parent / "submission.csv"
    with (output / "run.lock").open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(
                "Another WildFusion submission process is running"
            ) from exc
        try:
            return _run(destination, batch_size)
        except Exception as exc:
            write_json(output / "status.json", {"stage": "failed", "error": str(exc)})
            raise
