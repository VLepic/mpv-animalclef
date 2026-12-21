"""SAM 3.1 cutouts for lynxes and turtles, in the existing isolated SAM env."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import time
from pathlib import Path

import numpy as np
from PIL import Image

from salamander.segmentation import SAM_CODE_COMMIT, SamSegmenter, atomic_json, crop_box

PROMPTS = {
    "LynxID2025": ["lynx", "cat", "animal"],
    "SeaTurtleID2022": ["sea turtle", "turtle", "turtle head", "animal"],
}
CONFIG = {
    "model": "facebook/sam3.1", "code_commit": SAM_CODE_COMMIT,
    "detector_architecture": "sam31-multiplex-tri", "confidence_threshold": .25,
    "crop_margin_fraction": .025, "pipeline_version": "sam31-generic-animal-black-v1",
    "selection": "first successful species prompt; max 0.95*confidence+0.05*sqrt(area)",
    "minimum_area_fraction": .005, "background_rgb": [0, 0, 0],
    "exif_policy": "raw PIL RGB; identical coordinates to original MegaDescriptor",
}


def choose_animal_mask(masks, confidences):
    """No identity, validation label or salamander-specific colour cue is used."""
    candidates = []
    for mask, confidence in zip(masks, confidences):
        mask = np.asarray(mask).squeeze().astype(bool)
        if mask.ndim != 2:
            raise ValueError("Expected a two-dimensional SAM mask")
        area = float(mask.mean())
        if not np.isfinite(confidence) or not CONFIG["minimum_area_fraction"] <= area <= 1:
            continue
        rank = .95 * float(confidence) + .05 * np.sqrt(area)
        candidates.append((rank, mask, float(confidence)))
    if not candidates:
        return None
    rank, mask, confidence = max(candidates, key=lambda value: value[0])
    return mask, confidence, len(candidates)


class AnimalSegmenter(SamSegmenter):
    def segment_animal(self, rgb, prompts):
        torch = self.torch
        attempted = []
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            state = self.processor.set_image(Image.fromarray(rgb))
            for prompt in prompts:
                attempted.append(prompt)
                self.processor.reset_all_prompts(state)
                output = self.processor.set_text_prompt(prompt=prompt, state=state)
                masks = output.get("masks")
                if masks is None or not len(masks):
                    continue
                selected = choose_animal_mask(masks.detach().cpu().numpy(), output["scores"].detach().cpu().numpy())
                if selected is not None:
                    mask, confidence, count = selected
                    return mask, {"status": "sam_mask", "prompt": prompt,
                        "attempted_prompts": attempted, "model_confidence": confidence,
                        "candidate_masks": count}
        # Retain this image in every downstream metric. Never silently drop failures.
        return np.ones(rgb.shape[:2], dtype=bool), {
            "status": "failed_full_frame_fallback", "prompt": "",
            "attempted_prompts": attempted, "model_confidence": 0., "candidate_masks": 0}


def pilot_rows(rows, per_dataset):
    """Seeded, view-balanced gallery sample, independent of holdout outcomes."""
    gallery = [row for row in rows if row["role"] == "gallery"]
    rng = np.random.default_rng(2026)
    selected = []
    views = sorted({row["orientation"] for row in gallery})
    for view in views:
        candidates = [row for row in gallery if row["orientation"] == view]
        size = min(max(1, per_dataset // len(views)), len(candidates))
        selected.extend(candidates[i] for i in rng.choice(len(candidates), size, replace=False))
    return selected


def run(input_csv, data_root, output, checkpoint, *, pilot=0):
    checkpoint, data_root, output = Path(checkpoint), Path(data_root).resolve(), Path(output)
    with checkpoint.open("rb") as handle:
        checkpoint_hash = hashlib.file_digest(handle, "sha256").hexdigest()
    with Path(input_csv).open(newline="", encoding="utf-8") as handle:
        all_rows = list(csv.DictReader(handle))
    datasets = sorted({row["dataset"] for row in all_rows})
    if not all_rows or any(dataset not in PROMPTS for dataset in datasets):
        raise ValueError("Expected lynx/turtle rows")
    model = None
    manifests = {}
    for dataset in datasets:
        rows = [row for row in all_rows if row["dataset"] == dataset]
        config = {**CONFIG, "dataset": dataset, "prompts": PROMPTS[dataset]}
        signature = hashlib.sha256(json.dumps({**config, "checkpoint_sha256": checkpoint_hash}, sort_keys=True).encode()).hexdigest()
        dataset_output = output / dataset
        root = dataset_output / "processed" / signature[:16]
        for directory in ["masks", "rgb"]:
            (root / directory).mkdir(parents=True, exist_ok=True)
        records_path = root / "records.json"
        saved = json.loads(records_path.read_text()) if records_path.exists() else []
        expected_ids = {item["image_id"] for item in rows}
        records = {row["image_id"]: row for row in saved if row["image_id"] in expected_ids}
        work = pilot_rows(rows, pilot) if pilot else rows
        started, generated = time.monotonic(), 0
        for count, row in enumerate(work, 1):
            image_id = row["image_id"]
            if not re.fullmatch(r"[A-Za-z0-9_-]+", image_id):
                raise ValueError("Unsafe image ID")
            source = (data_root / row["path"]).resolve()
            if not source.is_relative_to(data_root):
                raise ValueError("Source escapes data root")
            content = source.read_bytes()
            source_hash = hashlib.sha256(content).hexdigest()
            existing = records.get(image_id)
            if existing and existing["source_sha256"] == source_hash and all((root / existing[key]).is_file() for key in ["mask_path", "rgb_path"]):
                continue
            if model is None:
                model = AnimalSegmenter(checkpoint)
            with Image.open(io.BytesIO(content)) as image:
                rgb = np.asarray(image.convert("RGB"))
            mask, info = model.segment_animal(rgb, config["prompts"])
            if mask.shape != rgb.shape[:2] or not mask.any():
                raise ValueError(f"Invalid mask geometry: {image_id}")
            box = crop_box(mask, config["crop_margin_fraction"])
            x0, y0, x1, y1 = box
            masked = rgb[y0:y1, x0:x1].copy()
            masked[~mask[y0:y1, x0:x1]] = 0
            Image.fromarray(mask.astype("uint8") * 255).save(root / "masks" / f"{image_id}.png", compress_level=1)
            Image.fromarray(masked).save(root / "rgb" / f"{image_id}.png", compress_level=1)
            records[image_id] = {
                **info, "image_id": image_id, "dataset": dataset, "source_sha256": source_hash,
                "mask_path": f"masks/{image_id}.png", "rgb_path": f"rgb/{image_id}.png",
                "width": int(rgb.shape[1]), "height": int(rgb.shape[0]), "crop_box": list(box),
                "animal_fraction": float(mask.mean()),
                "qc_flag": bool(info["status"] != "sam_mask" or mask.mean() < .02 or mask.mean() > .995 or info["candidate_masks"] > 1),
            }
            generated += 1
            if generated % 32 == 0 or count == len(work):
                atomic_json(records_path, list(records.values()))
                elapsed = time.monotonic() - started
                speed = generated / max(elapsed, 1e-6)
                progress = {"stage": "segmentation", "dataset": dataset, "processed_rows": count,
                    "expected_rows": len(work), "cached_records": len(records),
                    "images_per_second": speed, "eta_seconds": (len(work)-count)/max(speed, 1e-6),
                    "fallbacks": sum(r["status"] != "sam_mask" for r in records.values())}
                atomic_json(dataset_output / "status.json", progress)
                print("ANIMAL_SAM_PROGRESS", json.dumps(progress), flush=True)
        atomic_json(records_path, list(records.values()))
        complete = set(records) == {row["image_id"] for row in rows}
        manifest = {"config": config, "signature": signature, "checkpoint_sha256": checkpoint_hash,
            "checkpoint_file": str(checkpoint), "root": str(root), "completed_images": len(records),
            "expected_images": len(rows), "status": "complete" if complete else "pilot",
            "fallbacks": sum(r["status"] != "sam_mask" for r in records.values()),
            "elapsed_this_run_seconds": round(time.monotonic()-started, 2),
            "input_csv_sha256": hashlib.sha256(Path(input_csv).read_bytes()).hexdigest()}
        atomic_json(root / "manifest.json", manifest)
        atomic_json(dataset_output / "segmentation_manifest.json", manifest)
        manifests[dataset] = manifest
        print("ANIMAL_SAM_COMPLETE", dataset, json.dumps(manifest), flush=True)
    return manifests


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-csv", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path("/data/animal-clef-26-zcu-fav"))
    parser.add_argument("--output", type=Path, default=Path("/workspace/outputs/animal_sam_ablation"))
    parser.add_argument("--checkpoint", type=Path, default=Path("/workspace/models/sam3.1_multiplex.pt"))
    parser.add_argument("--pilot", type=int, default=0)
    args = parser.parse_args()
    run(args.input_csv, args.data_root, args.output, args.checkpoint, pilot=args.pilot)
