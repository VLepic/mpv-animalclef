"""SAM 3.1 image inference in an isolated NumPy-1 environment; no pandas imports.

The detector portion of the official 3.1 checkpoint is loaded strictly. Original
images stay read-only. Every mask, fallback and crop is recorded for inspection.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import re
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

SAM_CODE_COMMIT = "eef6839bcfc3458dd52ea80535dc6bd62aea86b1"
CONFIG = {
    "model": "facebook/sam3.1", "code_commit": SAM_CODE_COMMIT,
    "prompts": ["salamander", "salamander head", "animal"],
    "confidence_threshold": 0.25, "crop_margin_fraction": 0.025,
    "pipeline_version": "sam31-body-lab-otsu-v1",
    "detector_architecture": "sam31-multiplex-tri",
    "lab_min_b": 135, "minimum_saturation": 40,
}


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def yellow_seed(rgb):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    return (hsv[..., 0] >= 18) & (hsv[..., 0] <= 40) & (hsv[..., 1] >= 90) & (hsv[..., 2] >= 65)


def crop_box(mask, margin_fraction=0.025):
    y, x = np.nonzero(mask)
    if not len(x):
        raise ValueError("Cannot crop an empty animal mask")
    margin = max(2, round(max(x.max()-x.min()+1, y.max()-y.min()+1) * margin_fraction))
    h, w = mask.shape
    return max(0, int(x.min())-margin), max(0, int(y.min())-margin), min(w, int(x.max())+margin+1), min(h, int(y.max())+margin+1)


def isolate_spots(rgb, animal_mask):
    """Estimate yellow threshold only inside the animal, preserving crop geometry."""
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    eroded = cv2.erode(animal_mask.astype("uint8"), np.ones((5, 5), "uint8")).astype(bool)
    sample = lab[..., 2][eroded if eroded.any() else animal_mask]
    if not len(sample):
        return np.zeros(animal_mask.shape, dtype=bool), 255.0
    threshold, _ = cv2.threshold(sample.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    threshold = max(float(threshold), CONFIG["lab_min_b"])
    spots = animal_mask & (lab[..., 2] > threshold) & (hsv[..., 1] >= CONFIG["minimum_saturation"])
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    cleaned = cv2.morphologyEx(spots.astype("uint8"), cv2.MORPH_OPEN, kernel)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(cleaned)
    minimum = max(4, round(int(animal_mask.sum()) * 0.00002))
    keep = np.zeros(count, dtype=bool)
    if count > 1:
        keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= minimum
    return keep[labels], threshold


def choose_mask(masks, confidences, seed):
    best = None
    for mask, confidence in zip(masks, confidences):
        mask = np.asarray(mask).squeeze().astype(bool)
        area = float(mask.mean())
        if not .015 <= area <= .995:
            continue
        coverage = float((mask & seed).sum() / max(int(seed.sum()), 1)) if seed.any() else .5
        rank = .65 * float(confidence) + .35 * coverage - .12 * area
        if best is None or rank > best[0]:
            best = rank, mask, float(confidence), coverage
    return best


class SamSegmenter:
    def __init__(self, checkpoint):
        import torch
        from sam3 import model_builder as builder
        from sam3.model.sam3_multiplex_detector import Sam3MultiplexDetector
        from sam3.model.vl_combiner import SAM3VLBackboneTri
        from sam3.model.sam3_image_processor import Sam3Processor
        import sam3

        self.torch = torch
        torch.set_num_threads(8)
        # SAM 3.1 uses the tri-head backbone. The SAM 3.0 image factory silently
        # ignores these differences; instantiate the official 3.1 detector only,
        # without allocating its video tracker, and require an exact state dict.
        bpe = str(Path(sam3.__file__).parent / "assets/bpe_simple_vocab_16e6.txt.gz")
        backbone = SAM3VLBackboneTri(scalp=0,
            visual=builder._create_multiplex_tri_backbone(use_fa3=False, use_rope_real=False),
            text=builder._create_text_encoder(bpe))
        self.model = Sam3MultiplexDetector(num_feature_levels=1, backbone=backbone,
            transformer=builder._create_sam3_transformer(use_fa3=False),
            segmentation_head=builder._create_segmentation_head(use_fa3=False),
            semantic_segmentation_head=None, input_geometry_encoder=builder._create_geometry_encoder(),
            use_early_fusion=True, use_dot_prod_scoring=True,
            dot_prod_scoring=builder._create_dot_product_scoring(), supervise_joint_box_scores=True,
            is_multiplex=True).cuda()
        checkpoint_state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
        checkpoint_state = checkpoint_state.get("model", checkpoint_state)
        detector = {key.removeprefix("detector."): value for key, value in checkpoint_state.items() if key.startswith("detector.")}
        if not detector:
            raise RuntimeError("SAM 3.1 checkpoint has no detector weights")
        # The upstream loader permits missing weights. For this experiment they
        # would silently turn a comparison into partially random inference.
        self.model.load_state_dict(detector, strict=True)
        del detector, checkpoint_state
        self.model.eval().requires_grad_(False)
        self.processor = Sam3Processor(self.model, confidence_threshold=CONFIG["confidence_threshold"])
        print("SAM31_DETECTOR_LOADED_STRICTLY", flush=True)

    def segment(self, rgb):
        torch = self.torch
        seed = yellow_seed(rgb)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            state = self.processor.set_image(Image.fromarray(rgb))
            selected, used_prompt = None, ""
            for prompt in CONFIG["prompts"]:
                self.processor.reset_all_prompts(state)
                output = self.processor.set_text_prompt(prompt=prompt, state=state)
                masks = output.get("masks")
                if masks is None or not len(masks):
                    continue
                candidate = choose_mask(masks.detach().cpu().numpy(), output["scores"].detach().cpu().numpy(), seed)
                if candidate is not None and (selected is None or candidate[0] > selected[0]):
                    selected, used_prompt = candidate, prompt
                if candidate is not None and candidate[3] >= .65:
                    break
            if selected is None and seed.any():
                h, w = seed.shape
                x0, y0, x1, y1 = crop_box(seed, .15)
                box = [(x0+x1)/(2*w), (y0+y1)/(2*h), (x1-x0)/w, (y1-y0)/h]
                self.processor.reset_all_prompts(state)
                output = self.processor.add_geometric_prompt(box=box, label=True, state=state)
                if len(output.get("masks", [])):
                    selected = choose_mask(output["masks"].detach().cpu().numpy(), output["scores"].detach().cpu().numpy(), seed)
                    used_prompt = "visual-yellow-box"
        if selected is None:
            return np.ones(rgb.shape[:2], dtype=bool), {"status": "failed_full_frame_fallback", "prompt": used_prompt, "model_confidence": 0.0, "seed_coverage": 1.0}
        _, mask, confidence, coverage = selected
        return mask, {"status": "sam_mask", "prompt": used_prompt, "model_confidence": confidence, "seed_coverage": coverage}


def run(input_csv, data_root, output, checkpoint, pilot=0):
    checkpoint = Path(checkpoint)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Place the authorized SAM 3.1 checkpoint at {checkpoint}")
    print("HASHING_SAM31_CHECKPOINT", flush=True)
    with checkpoint.open("rb") as handle:
        checksum = hashlib.file_digest(handle, "sha256").hexdigest()
    signature = hashlib.sha256(json.dumps({**CONFIG, "checkpoint_sha256": checksum}, sort_keys=True).encode()).hexdigest()
    root = Path(output) / "processed" / signature[:16]
    for directory in ["masks", "rgb", "spots"]:
        (root / directory).mkdir(parents=True, exist_ok=True)
    with Path(input_csv).open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    all_rows = rows
    if pilot:
        gallery = [row for row in rows if row["role"] == "gallery"]
        rng = np.random.default_rng(2026)
        rows = []
        for view in sorted({row["orientation"] for row in gallery}):
            candidates = [row for row in gallery if row["orientation"] == view]
            selected = rng.choice(len(candidates), size=min(max(pilot//2, 1), len(candidates)), replace=False)
            rows.extend(candidates[i] for i in selected)
    records_path = root / "records.json"
    saved = json.loads(records_path.read_text()) if records_path.exists() else []
    records = {row["image_id"]: row for row in saved}
    model = None
    started = time.monotonic()
    for count, row in enumerate(rows, 1):
        image_id = row["image_id"]
        if not re.fullmatch(r"[A-Za-z0-9_-]+", image_id):
            raise ValueError("Unsafe image ID for output filename")
        path = (Path(data_root) / row["path"]).resolve()
        if not path.is_relative_to(Path(data_root).resolve()):
            raise ValueError("Image path escapes data root")
        content = path.read_bytes()
        source_hash = hashlib.sha256(content).hexdigest()
        existing = records.get(image_id)
        if existing and existing["source_sha256"] == source_hash and all((root / existing[key]).is_file() for key in ["mask_path", "rgb_path", "spot_path"]):
            continue
        if model is None:
            model = SamSegmenter(checkpoint)
        with Image.open(io.BytesIO(content)) as image:
            rgb = np.asarray(image.convert("RGB"))
        mask, info = model.segment(rgb)
        spots, threshold = isolate_spots(rgb, mask)
        box = crop_box(mask, CONFIG["crop_margin_fraction"])
        x0, y0, x1, y1 = box
        masked = rgb.copy()
        masked[~mask] = 0
        Image.fromarray(mask.astype("uint8") * 255).save(root / "masks" / f"{image_id}.png")
        Image.fromarray(masked[y0:y1, x0:x1]).save(root / "rgb" / f"{image_id}.png")
        Image.fromarray((spots.astype("uint8") * 255)[y0:y1, x0:x1]).save(root / "spots" / f"{image_id}.png")
        records[image_id] = {
            **info, "image_id": image_id, "source_sha256": source_hash,
            "mask_path": f"masks/{image_id}.png", "rgb_path": f"rgb/{image_id}.png", "spot_path": f"spots/{image_id}.png",
            "width": int(rgb.shape[1]), "height": int(rgb.shape[0]), "crop_box": list(box),
            "animal_fraction": float(mask.mean()), "spot_fraction_inside_animal": float(spots.sum()/max(int(mask.sum()), 1)),
            "lab_b_threshold": threshold,
        }
        if count % 16 == 0 or count == len(rows):
            atomic_json(records_path, list(records.values()))
            print(f"SAM_MASKS {count}/{len(rows)} elapsed={time.monotonic()-started:.1f}s fallbacks={sum(r['status']!='sam_mask' for r in records.values())}", flush=True)
    atomic_json(records_path, list(records.values()))
    complete = all(row["image_id"] in records for row in all_rows)
    manifest = {"config": CONFIG, "signature": signature, "checkpoint_sha256": checksum,
                "checkpoint_file": str(checkpoint), "root": str(root), "completed_images": len(records),
                "expected_images": len(all_rows), "status": "complete" if complete else "pilot",
                "fallbacks": sum(r["status"] != "sam_mask" for r in records.values())}
    atomic_json(root / "manifest.json", manifest)
    atomic_json(Path(output) / "segmentation_manifest.json", manifest)
    print("SAM_SEGMENTATION_COMPLETE", json.dumps(manifest), flush=True)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-csv", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path("/data/animal-clef-26-zcu-fav"))
    parser.add_argument("--output", type=Path, default=Path("/workspace/outputs/salamander_ablation"))
    parser.add_argument("--checkpoint", type=Path, default=Path("/workspace/models/sam3.1_multiplex.pt"))
    parser.add_argument("--pilot", type=int, default=0)
    args = parser.parse_args()
    run(args.input_csv, args.data_root, args.output, args.checkpoint, args.pilot)


if __name__ == "__main__":
    main()
