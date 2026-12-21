"""Compare original and SAM-masked MegaDescriptor on the unchanged holdout."""

from __future__ import annotations

import hashlib
import io
import json
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from baseline.evaluation import Parameters, predict_queries, tune_parameters
from baseline.features import FeatureConfig, extract_embeddings, read_metadata, write_json
from .data import DATASETS, frozen_dataset


def verify_masks(data, data_root, output, manifest):
    root = Path(manifest["root"])
    records = json.loads((root / "records.json").read_text())
    if manifest["status"] != "complete" or {r["image_id"] for r in records} != set(data.image_id) or len(records) != len(data):
        raise ValueError("Incomplete or duplicated mask records")
    by_id = data.set_index("image_id")

    def check(record):
        content = (data_root / by_id.loc[record["image_id"], "path"]).read_bytes()
        if hashlib.sha256(content).hexdigest() != record["source_sha256"]:
            raise ValueError(f"Source changed: {record['image_id']}")
        with Image.open(io.BytesIO(content)) as image:
            original = np.asarray(image.convert("RGB"))
        with Image.open(root / record["mask_path"]) as image:
            raw_mask = np.asarray(image)
        if raw_mask.shape != original.shape[:2] or not np.isin(raw_mask, [0, 255]).all() or not raw_mask.any():
            raise ValueError(f"Invalid binary mask: {record['image_id']}")
        mask = raw_mask > 0
        x0, y0, x1, y1 = record["crop_box"]
        if not (0 <= x0 < x1 <= original.shape[1] and 0 <= y0 < y1 <= original.shape[0]):
            raise ValueError("Invalid crop bounds")
        # Cropping must retain all foreground, including every disconnected part.
        if mask[y0:y1, x0:x1].sum() != mask.sum():
            raise ValueError("Crop removed animal pixels")
        expected = original[y0:y1, x0:x1].copy()
        expected[~mask[y0:y1, x0:x1]] = 0
        with Image.open(root / record["rgb_path"]) as image:
            actual = np.asarray(image.convert("RGB"))
        if not np.array_equal(actual, expected):
            raise ValueError(f"Foreground or black background differs: {record['image_id']}")
        return {"image_id": record["image_id"], "source_exact_black_fraction": float(np.all(original == 0, axis=2).mean())}

    pixel_stats = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for count, statistics in enumerate(pool.map(check, records), 1):
            pixel_stats.append(statistics)
            if count % 512 == 0:
                print("ANIMAL_MASK_PIXEL_CHECK", data.dataset.iloc[0], count, flush=True)
    result = {"status": "passed", "checked_images": len(records),
        "source_sha256_unchanged": True, "foreground_pixels_preserved": True,
        "background_exactly_black": True, "binary_full_size_masks": True,
        "segmentation_signature": manifest["signature"],
        "original_exact_black_fraction_median": float(np.median([r["source_exact_black_fraction"] for r in pixel_stats])),
        "original_images_with_at_least_10_percent_exact_black": sum(r["source_exact_black_fraction"] >= .1 for r in pixel_stats),
        "note": "File and pixel integrity only; no annotated mask IoU is available."}
    write_json(output / "mask_integrity.json", result)
    records_frame = pd.DataFrame(records).set_index("image_id").loc[data.image_id]
    records_frame = records_frame.join(pd.DataFrame(pixel_stats).set_index("image_id"))
    return records_frame, result


def run(data_root=Path("/data/animal-clef-26-zcu-fav"),
        baseline_output=Path("/workspace/outputs/baseline"),
        output=Path("/workspace/outputs/animal_sam_ablation"),
        checkpoint=Path("/workspace/models/sam3.1_multiplex.pt"),
        sam_python=Path("/config/home/.venvs/sam3/bin/python"),
        *, datasets=DATASETS, batch_size=16, workers=8, wait_for_segmentation=False):
    data_root, baseline_output, output = Path(data_root), Path(baseline_output), Path(output)
    if not datasets or not set(datasets).issubset(DATASETS):
        raise ValueError("Choose lynxes and/or sea turtles")
    output.mkdir(parents=True, exist_ok=True)
    workspace = Path(__file__).resolve().parents[1]
    preserved_paths = [baseline_output / "submission.csv", baseline_output / "split_manifest.csv",
        workspace / "outputs/salamander_ablation/submission.csv",
        workspace / "notebooks/01_megadescriptor_baseline.ipynb"]
    write_json(output / "before_existing_files.json", {
        str(path.relative_to(workspace)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in preserved_paths if path.is_file() and path.is_relative_to(workspace)})
    baseline_metrics = json.loads((baseline_output / "metrics.json").read_text())
    original_cache = Path(baseline_metrics["cache_dir"])
    metadata, _ = read_metadata(data_root)
    cached_rows = pd.read_csv(original_cache / "rows.csv", dtype="string").fillna("")
    for column in ["image_id", "dataset", "identity", "split", "path"]:
        if cached_rows[column].tolist() != metadata[column].tolist():
            raise ValueError("Original embedding cache metadata is no longer aligned")
    original_all = np.load(original_cache / "embeddings.npy", mmap_mode="r", allow_pickle=False)
    combined = []
    all_metrics = {}
    for dataset in datasets:
        dataset_output = output / dataset
        dataset_output.mkdir(parents=True, exist_ok=True)
        data, split_hash = frozen_dataset(data_root, baseline_output, dataset)
        data.to_csv(dataset_output / "input_rows.csv", index=False)
        write_json(output / "status.json", {"stage": "segmentation", "dataset": dataset, "split_sha256": split_hash})
        if wait_for_segmentation:
            # Optional coordination with one already-running segmentation job.
            # No second process is allowed to write masks for the same dataset.
            while True:
                manifest_path = dataset_output / "segmentation_manifest.json"
                if manifest_path.exists() and json.loads(manifest_path.read_text())["status"] == "complete":
                    break
                exit_path = output / "segmentation.exit"
                if exit_path.exists():
                    raise RuntimeError(f"Segmentation ended without a complete {dataset} manifest; exit={exit_path.read_text().strip()}")
                time.sleep(5)
        else:
            subprocess.run([str(sam_python), "-u", "-m", "animal_ablation.segmentation",
                "--input-csv", str(dataset_output / "input_rows.csv"), "--data-root", str(data_root),
                "--output", str(output), "--checkpoint", str(checkpoint)], check=True,
                cwd=Path(__file__).resolve().parents[1])
        segmentation = json.loads((dataset_output / "segmentation_manifest.json").read_text())
        write_json(output / "status.json", {"stage": "mask_integrity", "dataset": dataset})
        records, integrity = verify_masks(data, data_root, dataset_output, segmentation)
        records.to_csv(dataset_output / "mask_qc.csv", index=True)
        original = np.asarray(original_all[data.global_index], dtype="float32")
        masked = data.copy()
        masked["path"] = [str(Path(segmentation["signature"][:16]) / path) for path in records.rgb_path]
        record_hash = hashlib.sha256((Path(segmentation["root"]) / "records.json").read_bytes()).hexdigest()
        base_config = FeatureConfig(**baseline_metrics["model"]["config"])
        config = replace(base_config, preprocessing=base_config.preprocessing + ";sam=" + segmentation["signature"] + ";records=" + record_hash)
        write_json(output / "status.json", {"stage": "masked_embeddings", "dataset": dataset})
        features, feature_manifest, cache = extract_embeddings(masked, dataset_output / "processed",
            dataset_output / "megadescriptor", config=config, batch_size=batch_size, workers=workers)
        original_parameters = Parameters(**baseline_metrics["parameters"]["per_dataset"][dataset])
        write_json(output / "status.json", {"stage": "tuning_masked", "dataset": dataset})
        selected, fallback, trials = tune_parameters(data, features)
        trials.to_csv(dataset_output / "tuning_trials.csv", index=False)
        # Only the tuning rows above select parameters. Holdout labels are used below.
        variants = [
            ("original_baseline", "Původní RGB", original, original_parameters),
            ("sam_fixed_parameters", "SAM RGB – původní prahy", features, original_parameters),
            ("sam_tuned_parameters", "SAM RGB – nové ladění", features, selected[dataset]),
        ]
        results = {}
        gallery, query = data[data.role.eq("gallery")], data[data.role.eq("holdout")]
        for name, label, vectors, parameters in variants:
            predictions, measured = predict_queries(gallery, query, vectors, {dataset: parameters}, fallback)
            metrics = measured[dataset]
            if name == "original_baseline":
                previous = baseline_metrics["holdout"]["per_dataset"][dataset]
                for key in ["ari", "known_top1_accuracy", "known_recall_at5_images"]:
                    if not np.isclose(metrics[key], previous[key], atol=1e-10, rtol=0):
                        raise AssertionError(f"Original baseline is not reproduced: {dataset}/{key}")
            predictions.to_csv(dataset_output / f"{name}_holdout.csv", index=False)
            results[name] = {"label": label, "parameters": asdict(parameters), **metrics}
            combined.append({"dataset": dataset, "variant": name, "label": label,
                "holdout_ari": metrics["ari"], "known_top1_accuracy": metrics["known_top1_accuracy"],
                "known_recall_at5_images": metrics["known_recall_at5_images"],
                "queries": metrics["queries"], "known_queries": metrics["known_queries"],
                "unknown_queries": metrics["unknown_queries"], **asdict(parameters)})
            print("ANIMAL_ABLATION_RESULT", dataset, name, json.dumps(results[name]), flush=True)
        if hashlib.sha256((baseline_output / "split_manifest.csv").read_bytes()).hexdigest() != split_hash:
            raise AssertionError("Frozen validation split changed during the run")
        metrics = {"status": "complete", "dataset": dataset, "finished_utc": datetime.now(timezone.utc).isoformat(),
            "split_sha256": split_hash, "split_counts": data.role.value_counts().astype(int).to_dict(),
            "variants": results, "segmentation": segmentation, "mask_integrity": integrity,
            "original_model": baseline_metrics["model"], "masked_model": feature_manifest,
            "masked_cache_dir": str(cache), "mask_records_sha256": record_hash,
            "comparison": "MegaDescriptor is unchanged; SAM masking and 2.5% margin crop are applied together.",
            "caveat": "Exploratory comparison on the previously used holdout. No hidden Kaggle labels or pixel ground truth masks are available.",
            "submission": "Existing submission files are unchanged; this run measures local validation only."}
        write_json(dataset_output / "metrics.json", metrics)
        write_json(dataset_output / "selected_parameters.json", {name: value["parameters"] for name, value in results.items()})
        pd.DataFrame([row for row in combined if row["dataset"] == dataset]).to_csv(dataset_output / "comparison.csv", index=False)
        all_metrics[dataset] = metrics
        from .report import make_report

        make_report(data, data_root, dataset_output, metrics)
        pd.DataFrame(combined).to_csv(output / "comparison.csv", index=False)
        write_json(output / "partial_results.json", all_metrics)
    write_json(output / "metrics.json", {"status": "complete", "datasets": all_metrics,
        "split_sha256": next(iter(all_metrics.values()))["split_sha256"]})
    write_json(output / "status.json", {"stage": "complete", "datasets": list(datasets)})
    print("ANIMAL_ABLATION_COMPLETE", output, flush=True)
    return all_metrics
