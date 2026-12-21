"""ALIKED caches and padded LightGlue, verified against its native implementation."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np

from baseline.features import write_json
from salamander.local import LIGHTGLUE_COMMIT, PaddedLightGlue

KEYPOINTS = 512
CONFIDENCE = 0.65


def file_hash(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def extract(data, paths, output, source_signature, *, include_test=False):
    import torch
    from lightglue import ALIKED
    from PIL import Image

    extractor = ALIKED(max_num_keypoints=KEYPOINTS).eval().cuda()
    checkpoint = Path(torch.hub.get_dir()) / "checkpoints/aliked-n16.pth"
    config = {
        "extractor": "aliked-n16",
        "keypoints": KEYPOINTS,
        "resize_long_edge": 512,
        "code_commit": LIGHTGLUE_COMMIT,
        "weights_sha256": file_hash(checkpoint),
        "source": source_signature,
        "image_ids": data.image_id.tolist(),
        "test_images_extracted": include_test,
    }
    signature = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    root = output / "local_features" / signature[:16]
    root.mkdir(parents=True, exist_ok=True)
    progress = root / "progress.json"
    indices = (
        data.index.to_numpy()
        if include_test
        else data.index[data.role.ne("competition_test")].to_numpy()
    )
    start = json.loads(progress.read_text())["completed"] if progress.exists() else 0
    existing = (root / "descriptors.npy").exists()
    mode = "r+" if existing else "w+"
    arrays = {
        "descriptors": np.lib.format.open_memmap(
            root / "descriptors.npy",
            mode=mode,
            dtype="float16",
            shape=(len(data), KEYPOINTS, 128),
        ),
        "keypoints": np.lib.format.open_memmap(
            root / "keypoints.npy",
            mode=mode,
            dtype="float32",
            shape=(len(data), KEYPOINTS, 2),
        ),
        "counts": np.lib.format.open_memmap(
            root / "counts.npy", mode=mode, dtype="int32", shape=(len(data),)
        ),
        "sizes": np.lib.format.open_memmap(
            root / "sizes.npy", mode=mode, dtype="float32", shape=(len(data), 2)
        ),
    }
    if not existing:
        for array in arrays.values():
            array[:] = 0
    if not 0 <= start <= len(indices):
        raise ValueError("Invalid ALIKED cache progress")
    for cursor in range(start, len(indices)):
        i = int(indices[cursor])
        with Image.open(paths[i]) as image:
            rgb = np.asarray(image.convert("RGB")).copy()
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).float().cuda() / 255.0
        with torch.inference_mode():
            features = extractor.extract(tensor, resize=512)
        n = features["keypoints"].shape[1]
        if n > KEYPOINTS or features["descriptors"].shape[-1] != 128:
            raise ValueError("Unexpected ALIKED output")
        arrays["counts"][i] = n
        arrays["sizes"][i] = features["image_size"][0].cpu().numpy()
        arrays["keypoints"][i] = 0
        arrays["descriptors"][i] = 0
        arrays["keypoints"][i, :n] = features["keypoints"][0].cpu().numpy()
        arrays["descriptors"][i, :n] = features["descriptors"][0].cpu().numpy()
        if (cursor + 1) % 64 == 0 or cursor + 1 == len(indices):
            for array in arrays.values():
                array.flush()
            write_json(progress, {"signature": signature, "completed": cursor + 1})
            write_json(
                output / "status.json",
                {
                    "stage": "aliked_features",
                    "completed": cursor + 1,
                    "total": len(indices),
                },
            )
            print("ALIKED_FEATURES", cursor + 1, len(indices), flush=True)
    manifest = {
        "status": "complete",
        "signature": signature,
        "config": config,
        "root": str(root),
        "images": len(indices),
        "mean_keypoints": float(arrays["counts"][indices].mean()),
        "empty_images": int((arrays["counts"][indices] == 0).sum()),
    }
    write_json(root / "manifest.json", manifest)
    del extractor
    torch.cuda.empty_cache()
    return arrays, manifest


def verify(arrays, pairs, state=None):
    import torch
    from lightglue import LightGlue

    chosen = pairs[: 12 if state is not None else 3]
    unique = np.unique(chosen)
    small = {key: np.asarray(value[unique]) for key, value in arrays.items()}
    mapping = {int(old): new for new, old in enumerate(unique)}
    checks = []
    production_amp = True
    for amp, flash in [(False, False), (True, True)]:
        model = LightGlue(
            features="aliked",
            depth_confidence=-1,
            width_confidence=-1,
            mp=False,
            flash=flash,
        )
        if state is not None:
            model.load_state_dict(state, strict=True)
        engine = PaddedLightGlue(small, model=model, amp=amp, flash=flash)
        for original_left, original_right in chosen:
            left, right = mapping[int(original_left)], mapping[int(original_right)]
            n, m = int(engine.counts[left]), int(engine.counts[right])
            if not n or not m:
                continue
            native_input = {}
            for name, i, count in [("image0", left, n), ("image1", right, m)]:
                native_input[name] = {
                    "keypoints": engine.keypoints[i : i + 1, :count],
                    "descriptors": engine.descriptors[i : i + 1, :count],
                    "image_size": engine.sizes[i : i + 1],
                }
            model.conf.mp = amp
            model.static_lengths = [KEYPOINTS] if amp else []
            with torch.inference_mode():
                reference = model(native_input)["matching_scores0"][0]
            actual, _ = engine.probabilities([left], [right])
            difference = float((actual[0, :n] - reference).abs().max())
            count_delta = abs(
                int((actual[0, :n] >= CONFIDENCE).sum())
                - int((reference >= CONFIDENCE).sum())
            )
            # Padded/unpadded FP32 reductions can differ slightly after adaptation.
            # Adapted models use 12 real checks and still require equal FP32 counts.
            tolerance = 0.025 if amp else (0.0001 if state is not None else 0.00005)
            accepted = difference <= tolerance and count_delta <= (2 if amp else 0)
            if not accepted and not amp:
                raise AssertionError(
                    f"ALIKED padded/native FP32 mismatch: probability={difference}, counts={count_delta}"
                )
            if not accepted:
                production_amp = False
            checks.append(
                {
                    "amp": amp,
                    "flash": flash,
                    "probability_max_difference": difference,
                    "match_count_difference": count_delta,
                    "tolerance": tolerance,
                    "accepted": accepted,
                    "pair": [int(original_left), int(original_right)],
                }
            )
        del engine, model
        torch.cuda.empty_cache()
    return checks, production_amp


def match(
    data,
    pairs,
    arrays,
    features,
    output,
    batch_size=32,
    *,
    checkpoint=None,
    force_fp32=False,
):
    import torch
    from lightglue import LightGlue

    state = None
    if checkpoint is not None:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)["model"]
    checks, production_amp = verify(arrays, pairs, state)
    if force_fp32:
        production_amp = False
    weight = Path(torch.hub.get_dir()) / "checkpoints/aliked_lightglue_v0-1_arxiv.pth"
    if checkpoint is not None:
        weight = Path(checkpoint)
    config = {
        "features": features["signature"],
        "pairs_sha256": hashlib.sha256(pairs.tobytes()).hexdigest(),
        "weights_sha256": file_hash(weight),
        "confidence": CONFIDENCE,
        "keypoints": KEYPOINTS,
        "precision": "FP16 residuals/FP32 assignment"
        if production_amp
        else "FP32, flash disabled",
        "production_amp": production_amp,
        "all_layers": 9,
        "padding": "attention-and-assignment-masked",
        "uncomputed_pairs": "zero local matches",
    }
    signature = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    root = output / "pair_scores" / signature[:16]
    root.mkdir(parents=True, exist_ok=True)
    progress = root / "progress.json"
    start = json.loads(progress.read_text())["completed"] if progress.exists() else 0
    exists = (root / "scores.npy").exists()
    scores = np.lib.format.open_memmap(
        root / "scores.npy",
        mode="r+" if exists else "w+",
        dtype="float32",
        shape=(len(data), len(data)),
    )
    if not exists:
        scores[:] = 0
        np.fill_diagonal(scores, KEYPOINTS)
    if start == len(pairs) and (root / "manifest.json").exists():
        return scores, json.loads((root / "manifest.json").read_text())
    model = LightGlue(
        features="aliked",
        depth_confidence=-1,
        width_confidence=-1,
        mp=False,
        flash=production_amp,
    )
    if state is not None:
        model.load_state_dict(state, strict=True)
    engine = PaddedLightGlue(
        arrays, model=model, amp=production_amp, flash=production_amp
    )
    started = time.monotonic()
    for offset in range(start, len(pairs), batch_size):
        batch = pairs[offset : offset + batch_size]
        values = engine.count_matches(batch[:, 0], batch[:, 1])
        scores[batch[:, 0], batch[:, 1]] = values
        scores[batch[:, 1], batch[:, 0]] = values
        completed = offset + len(batch)
        if completed % (batch_size * 100) == 0 or completed == len(pairs):
            scores.flush()
            speed = (completed - start) / max(time.monotonic() - started, 1e-6)
            write_json(progress, {"signature": signature, "completed": completed})
            write_json(
                output / "status.json",
                {
                    "stage": "lightglue_pairs",
                    "completed": completed,
                    "total": len(pairs),
                    "pairs_per_second": speed,
                },
            )
            print(
                "ALIKED_LIGHTGLUE", completed, len(pairs), round(speed, 1), flush=True
            )
    manifest = {
        "status": "complete",
        "signature": signature,
        "config": config,
        "pairs": len(pairs),
        "root": str(root),
        "upstream_checks": checks,
        "elapsed_this_run_seconds": time.monotonic() - started,
    }
    write_json(root / "manifest.json", manifest)
    del engine, model
    torch.cuda.empty_cache()
    return scores, manifest
