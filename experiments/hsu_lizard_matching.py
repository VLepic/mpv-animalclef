"""Recompute ALIKED and SIFT LightGlue correspondences from the masked lizard crops."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.prepare_hsu_lizard_crops import DATA_ROOT, DATASET, OUTPUT
from baseline.features import read_metadata, write_json
from lynx_experiments.local import CONFIDENCE, file_hash
from salamander.local import LIGHTGLUE_COMMIT, PaddedLightGlue

SIDE = 512
KEYPOINTS = 1024
COUNT_CONFIDENCE = 0.50
BATCH = 32
CHECK_PAIRS = ((15241, 15437), (15286, 15407), (15299, 15434), (15209, 15211))


def competition_rows():
    metadata, sample = read_metadata(DATA_ROOT)
    rows = metadata.loc[metadata.dataset.eq(DATASET)].reset_index(drop=True)
    if rows.empty or rows.split.ne("test").any() or rows.identity.ne("").any():
        raise ValueError("Expected only unlabelled Texas horned lizard test images")
    return metadata, sample, rows


def square_image(path, *, mask=False):
    with Image.open(path) as image:
        image = image.convert("L" if mask else "RGB")
        width, height = image.size
        size = max(image.size)
        left, top = (size - width) // 2, (size - height) // 2
        padded = ImageOps.expand(
            image, (left, top, size - width - left, size - height - top)
        )
        mode = Image.Resampling.NEAREST if mask else Image.Resampling.BILINEAR
        return np.array(padded.resize((SIDE, SIDE), mode))


def crop_signature(image_ids):
    crops = OUTPUT / "crops"
    path = crops / "manifest.json"
    manifest = json.loads(path.read_text())
    if list(image_ids) != manifest["config"]["image_ids"] or set(image_ids) != set(
        manifest["images"]
    ):
        raise ValueError("Incorrect lizard crop IDs or order")
    digest = hashlib.sha256(path.read_bytes())
    for image_id in image_ids:
        for folder in ("body", "body_mask"):
            digest.update(bytes.fromhex(file_hash(crops / folder / f"{image_id}.png")))
    return digest.hexdigest()


def competition_image(image_id):
    return square_image(OUTPUT / "crops" / "body" / f"{image_id}.png")


def features_for(image_ids, name, image_loader=competition_image):
    from lightglue import ALIKED, SIFT

    fields = {"keypoints": (2,), "descriptors": (128,)}
    if name == "sift":
        extractor = SIFT(max_num_keypoints=KEYPOINTS).eval()
        device = "cpu"
        fields.update(scales=(), oris=())
    else:
        extractor = ALIKED(max_num_keypoints=KEYPOINTS).cuda().eval()
        device = "cuda"
    count = len(image_ids)
    arrays = {
        key: np.zeros((count, KEYPOINTS, *shape), dtype=np.float32)
        for key, shape in fields.items()
    }
    arrays["counts"] = np.zeros(count, dtype=np.int32)
    arrays["sizes"] = np.full((count, 2), SIDE, dtype=np.float32)
    for index, image_id in enumerate(image_ids):
        rgb = image_loader(image_id)
        tensor = (
            torch.from_numpy(rgb).permute(2, 0, 1).to(device, dtype=torch.float32) / 255
        )
        with torch.inference_mode():
            features = extractor.extract(tensor, resize=None)
        points = features["keypoints"].shape[1]
        if not 0 < points <= KEYPOINTS:
            raise ValueError(f"Invalid {name} point count for {image_id}: {points}")
        arrays["counts"][index] = points
        for key in fields:
            arrays[key][index, :points] = features[key][0].cpu().numpy()
        if (index + 1) % 64 == 0 or index + 1 == count:
            print(f"{name.upper()}_FEATURES {index + 1}/{count}", flush=True)
    return arrays


def score(image_ids, pairs, signature, name, *, destination=OUTPUT,
          image_loader=competition_image, check_pairs=CHECK_PAIRS, decision_thresholds=()):
    from lightglue import LightGlue

    weights = (
        Path(torch.hub.get_dir()) / "checkpoints" / f"{name}_lightglue_v0-1_arxiv.pth"
    )
    if not weights.exists():
        LightGlue(features=name, flash=False)
    config = {
        "version": 1,
        "matcher": name,
        "crop_signature": signature,
        "image_ids": list(image_ids),
        "lightglue_commit": LIGHTGLUE_COMMIT,
        "weights_sha256": file_hash(weights),
        "extractor_weights_sha256": file_hash(weights.parent / "aliked-n16.pth")
        if name == "aliked"
        else None,
        "side": SIDE,
        "max_keypoints": KEYPOINTS,
        "count_confidence_strict": COUNT_CONFIDENCE,
        "geometry_confidence": CONFIDENCE,
        "precision": "fp16 inference, fp32 assignment normalization, static depth",
        "torch": torch.__version__,
        "opencv": cv2.__version__,
    }
    result_path = destination / f"{name}_matches.npz"
    report_path = destination / f"{name}_matches.json"
    if result_path.exists() and report_path.exists():
        if json.loads(report_path.read_text())["config"] != config:
            raise ValueError(f"Cached {name} matches use different data or settings")
        print(f"{name.upper()}_MATCHES_CACHED", flush=True)
        return

    start = time.monotonic()
    arrays = features_for(image_ids, name, image_loader)
    model = LightGlue(
        features=name, depth_confidence=-1, width_confidence=-1, flash=True, mp=False
    )
    torch.cuda.reset_peak_memory_stats()
    engine = PaddedLightGlue(arrays, model=model, amp=True, flash=True)
    indices = {str(image_id): i for i, image_id in enumerate(image_ids)}
    checks = engine.verify_against_upstream(
        [(indices[str(left)], indices[str(right)]) for left, right in check_pairs],
        decision_thresholds=decision_thresholds,
    )
    counts = np.empty(len(pairs), dtype=np.uint16)
    records = []
    print(f"{name.upper()}_MATCHING {len(pairs)}", flush=True)
    for offset in range(0, len(pairs), BATCH):
        block = pairs[offset : offset + BATCH]
        confidence, targets = engine.probabilities(block[:, 0], block[:, 1])
        done = offset + len(block)
        counts[offset:done] = (confidence > COUNT_CONFIDENCE).sum(dim=1).cpu().numpy()
        row, source = torch.where(confidence >= CONFIDENCE)
        triples = torch.stack((row + offset, source, targets[row, source]), dim=-1)
        records.append(triples.to(torch.int32).cpu().numpy())
        if done % 3200 == 0 or done == len(pairs):
            print(
                f"{name.upper()}_MATCHES {done}/{len(pairs)} {time.monotonic() - start:.1f}s",
                flush=True,
            )
    temporary = result_path.with_suffix(".tmp.npz")
    np.savez_compressed(
        temporary,
        image_ids=np.asarray(image_ids, dtype=str),
        pairs=pairs,
        counts=counts,
        matches=np.concatenate(records),
        keypoints=arrays["keypoints"],
    )
    write_json(
        report_path,
        {
            "config": config,
            "native_checks": checks,
            "seconds": time.monotonic() - start,
            "gpu_peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
            "keypoints": {
                "min": int(arrays["counts"].min()),
                "median": float(np.median(arrays["counts"])),
                "max": int(arrays["counts"].max()),
            },
            "candidate_pairs": len(pairs),
        },
    )
    temporary.replace(result_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matcher", choices=("aliked", "sift", "both"), default="both")
    args = parser.parse_args()
    torch.set_num_threads(8)
    cv2.setNumThreads(1)
    _, _, rows = competition_rows()
    image_ids = rows.image_id.tolist()
    pairs = np.column_stack(np.triu_indices(len(rows), k=1))
    with (OUTPUT / "matching.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signature = crop_signature(image_ids)
        for name in ("aliked", "sift") if args.matcher == "both" else (args.matcher,):
            score(image_ids, pairs, signature, name)
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
