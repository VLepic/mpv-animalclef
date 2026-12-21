"""Cached SuperPoint and batched LightGlue with correctly masked padding.

The pinned upstream transformer and assignment weights are reused. Padding is
excluded from attention AND assignment normalization, so images with fewer
keypoints do not acquire artificial matches or a different softmax denominator.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np

from baseline.features import write_json

LIGHTGLUE_COMMIT = "5a650c444718caffc2669dc0094cde908f42dd73"
MAX_KEYPOINTS = 256
MATCH_CONFIDENCE = .65


def extract_local(data, image_root, image_paths, output, name, source_signature):
    import torch
    from lightglue import SuperPoint
    from PIL import Image

    config = {"code_commit": LIGHTGLUE_COMMIT, "extractor": "SuperPoint", "keypoints": MAX_KEYPOINTS,
              "resize_long_edge": 1024, "detection_threshold": .0005, "source": source_signature,
              "image_ids": data.image_id.tolist(), "name": name}
    signature = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    root = Path(output) / "local_features" / (name + "-" + signature[:12])
    root.mkdir(parents=True, exist_ok=True)
    shape = (len(data), MAX_KEYPOINTS)
    progress_path = root / "progress.json"
    start = json.loads(progress_path.read_text()).get("completed", 0) if progress_path.exists() else 0
    mode = "r+" if (root / "descriptors.npy").exists() else "w+"
    arrays = {
        "descriptors": np.lib.format.open_memmap(root / "descriptors.npy", mode=mode, dtype="float16", shape=(*shape, 256)),
        "keypoints": np.lib.format.open_memmap(root / "keypoints.npy", mode=mode, dtype="float32", shape=(*shape, 2)),
        "counts": np.lib.format.open_memmap(root / "counts.npy", mode=mode, dtype="int32", shape=(len(data),)),
        "sizes": np.lib.format.open_memmap(root / "sizes.npy", mode=mode, dtype="float32", shape=(len(data), 2)),
    }
    if not 0 <= start <= len(data):
        raise ValueError("Invalid local-feature progress")
    extractor = None
    started = time.monotonic()
    for i in range(start, len(data)):
        if extractor is None:
            extractor = SuperPoint(max_num_keypoints=MAX_KEYPOINTS).eval().cuda()
        with Image.open(Path(image_root) / image_paths[i]) as image:
            rgb = np.asarray(image.convert("RGB")).copy()
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).float().cuda() / 255
        with torch.inference_mode():
            features = extractor.extract(tensor, resize=1024)
        n = features["keypoints"].shape[1]
        if n > MAX_KEYPOINTS:
            raise ValueError("Unexpected keypoint count")
        arrays["counts"][i] = n
        arrays["sizes"][i] = features["image_size"][0].cpu().numpy()
        arrays["keypoints"][i] = 0
        arrays["descriptors"][i] = 0
        arrays["keypoints"][i, :n] = features["keypoints"][0].cpu().numpy()
        arrays["descriptors"][i, :n] = features["descriptors"][0].cpu().numpy().astype("float16")
        if (i+1) % 32 == 0 or i+1 == len(data):
            for array in arrays.values():
                array.flush()
            write_json(progress_path, {"completed": i+1, "signature": signature})
            print(f"SUPERPOINT {name} {i+1}/{len(data)} elapsed={time.monotonic()-started:.1f}s", flush=True)
    manifest = {"status": "complete", "signature": signature, "config": config, "root": str(root),
                "empty_features": int((arrays["counts"] == 0).sum()),
                "mean_keypoints": float(arrays["counts"].mean())}
    write_json(root / "manifest.json", manifest)
    del extractor
    torch.cuda.empty_cache()
    return arrays, manifest


class PaddedLightGlue:
    def __init__(self, arrays, *, device="cuda", amp=True, flash=True, model=None):
        import torch
        from lightglue import LightGlue
        from lightglue.lightglue import normalize_keypoints

        self.torch = torch
        self.device = device
        self.amp = amp and device == "cuda"
        self.model = model or LightGlue(features="superpoint", depth_confidence=-1, width_confidence=-1, mp=False, flash=flash)
        self.model = self.model.eval().to(device).requires_grad_(False)
        self.descriptors = torch.as_tensor(np.asarray(arrays["descriptors"]).copy(), device=device, dtype=torch.float32)
        self.keypoints = torch.as_tensor(np.asarray(arrays["keypoints"]).copy(), device=device, dtype=torch.float32)
        self.sizes = torch.as_tensor(np.asarray(arrays["sizes"]).copy(), device=device, dtype=torch.float32)
        self.counts = torch.as_tensor(np.asarray(arrays["counts"]).copy(), device=device, dtype=torch.long)
        self.pose = {}
        if self.model.conf.add_scale_ori:
            self.pose = {
                name: torch.as_tensor(np.asarray(arrays[name]).copy(), device=device, dtype=torch.float32)
                for name in ("scales", "oris")
            }
        positions = normalize_keypoints(self.keypoints, self.sizes)
        if self.pose:
            positions = torch.cat([positions, *(values[..., None] for values in self.pose.values())], dim=-1)
        self.valid = torch.arange(self.descriptors.shape[1], device=device)[None] < self.counts[:, None]
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, enabled=self.amp):
            self.encoding = self.model.posenc(positions)
        self._function = self._forward

    def compile(self):
        import torch
        import torch._inductor.config

        torch._inductor.config.compile_threads = 4
        self._function = torch.compile(self._forward, mode="reduce-overhead", fullgraph=True)

    def _forward(self, left, right):
        torch = self.torch
        valid0, valid1 = self.valid[left], self.valid[right]
        raw0, raw1 = self.descriptors[left], self.descriptors[right]
        if self.amp:
            raw0, raw1 = raw0.half(), raw1.half()
        desc0 = self.model.input_proj(raw0)
        desc1 = self.model.input_proj(raw1)
        encoding0, encoding1 = self.encoding[:, left], self.encoding[:, right]
        for layer in self.model.transformers:
            desc0, desc1 = layer(desc0, desc1, encoding0, encoding1,
                                 mask0=valid0[:, None, :, None], mask1=valid1[:, None, :, None])
        assignment = self.model.log_assignment[-1]
        projected0, projected1 = assignment.final_proj(desc0), assignment.final_proj(desc1)
        scale = projected0.shape[-1]**.25
        similarity = (projected0/scale) @ (projected1/scale).transpose(-1, -2)
        # Normalize in fp32. A finite negative sentinel keeps all-padding rows
        # defined; invalid entries are excluded again before mutual matching.
        similarity = similarity.float().masked_fill(~(valid0[..., None] & valid1[:, None]), -1e9)
        log_probability = (
            torch.nn.functional.log_softmax(similarity, dim=2)
            + torch.nn.functional.log_softmax(similarity, dim=1)
            + torch.nn.functional.logsigmoid(assignment.matchability(desc0).float())
            + torch.nn.functional.logsigmoid(assignment.matchability(desc1).float()).transpose(1, 2)
        )
        log_probability = log_probability.masked_fill(~(valid0[..., None] & valid1[:, None]), -1e9)
        maximum0, index0 = log_probability.max(dim=2)
        index1 = log_probability.max(dim=1).indices
        mutual = index1.gather(1, index0) == torch.arange(index0.shape[1], device=index0.device)[None]
        probability = torch.where(mutual & valid0, maximum0.exp(), 0)
        return probability, index0

    def probabilities(self, left, right):
        torch = self.torch
        left = torch.as_tensor(left, device=self.device, dtype=torch.long)
        right = torch.as_tensor(right, device=self.device, dtype=torch.long)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, enabled=self.amp):
            return self._function(left, right)

    def count_matches(self, left, right):
        probabilities, _ = self.probabilities(left, right)
        return (probabilities >= MATCH_CONFIDENCE).sum(dim=1).cpu().numpy().astype("float32")

    def verify_against_upstream(self, pairs, *, fp32_tolerance=1e-5, decision_thresholds=()):
        """Check real pairs before a long run; catches padded-feature regressions."""
        torch = self.torch
        checks = []
        for left, right in pairs:
            n, m = int(self.counts[left]), int(self.counts[right])
            if not n or not m:
                continue
            data = {}
            for name, i, count in [("image0", left, n), ("image1", right, m)]:
                data[name] = {"keypoints": self.keypoints[i:i+1, :count], "descriptors": self.descriptors[i:i+1, :count], "image_size": self.sizes[i:i+1]}
                data[name].update({key: value[i:i+1, :count] for key, value in self.pose.items()})
            previous_mp = self.model.conf.mp
            previous_lengths = self.model.static_lengths
            self.model.conf.mp = self.amp
            if self.amp:
                # Match the upstream padded path: SDPA chooses numerically
                # different fp16 kernels for masked and unmasked attention.
                self.model.static_lengths = [self.descriptors.shape[1]]
            try:
                with torch.inference_mode():
                    reference = self.model(data)
            finally:
                self.model.conf.mp = previous_mp
                self.model.static_lengths = previous_lengths
            values, targets = self.probabilities([left], [right])
            reference_values = reference["matching_scores0"][0]
            actual = values[0, :n]
            errors = (actual-reference_values).abs()
            difference = float(errors.max())
            # Production AMP can change borderline confidences. The strict CPU
            # test uses fp32 and checks to 1e-5; GPU checks bound the discrepancy.
            tolerance = .01 if self.amp else fp32_tolerance
            checked_difference = difference
            evidence = {}
            if decision_thresholds:
                # The archive exports thresholded point indices and counts. Check
                # both at every cutoff, including borderline retained matches.
                for cutoff, inclusive in decision_thresholds:
                    accepted = actual >= cutoff if inclusive else actual > cutoff
                    expected = reference_values >= cutoff if inclusive else reference_values > cutoff
                    same_points = torch.equal(targets[0, :n][accepted], reference["matches0"][0][expected])
                    if not torch.equal(accepted, expected) or not same_points:
                        raise AssertionError(f"Different LightGlue point matches at {cutoff} for {left}, {right}")
                low = min(cutoff for cutoff, _ in decision_thresholds) - tolerance
                near = torch.maximum(actual, reference_values) >= low
                checked_difference = float(errors[near].max()) if near.any() else 0.
                evidence = {"max_near_retained_difference": checked_difference, "equal_point_matches": True}
            if checked_difference > tolerance:
                raise AssertionError(f"Batched LightGlue differs from upstream: {difference}")
            checks.append({"left": int(left), "right": int(right), "max_probability_difference": difference,
                           "reference": "upstream-padded-fp16" if self.amp else "upstream-unpadded-fp32", **evidence})
        return checks


def pairwise_scores(data, pairs, arrays, feature_manifest, output, name, *,
                    batch_size=32, compile_model=False, checkpoint=None, force_fp32=False):
    import torch

    fingerprint = hashlib.sha256(pairs.tobytes()).hexdigest()
    config = {"features": feature_manifest["signature"], "pairs_sha256": fingerprint,
              "confidence": MATCH_CONFIDENCE, "keypoints": MAX_KEYPOINTS,
              "all_transformer_layers": True, "padding": "attention-and-assignment-masked-v1",
              "precision": "fp16-residuals-fp32-assignment", "compiled": compile_model}
    if force_fp32:
        config["precision"] = "fp32-no-flash"
    if checkpoint is not None:
        with Path(checkpoint).open("rb") as handle:
            config["weights_sha256"] = hashlib.file_digest(handle, "sha256").hexdigest()
    signature = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    root = Path(output) / "pair_scores" / (name + "-" + signature[:12])
    root.mkdir(parents=True, exist_ok=True)
    progress_path = root / "progress.json"
    start = json.loads(progress_path.read_text())["completed"] if progress_path.exists() else 0
    score_path = root / "scores.npy"
    exists = score_path.exists()
    scores = np.lib.format.open_memmap(score_path, mode="r+" if exists else "w+", dtype="float32", shape=(len(data), len(data)))
    if not exists:
        scores[:] = np.nan
        np.fill_diagonal(scores, MAX_KEYPOINTS)
    if start == len(pairs) and (root / "manifest.json").exists():
        if not np.isfinite(scores[pairs[:, 0], pairs[:, 1]]).all():
            raise ValueError("Complete local-score cache has missing pairs")
        return scores, json.loads((root / "manifest.json").read_text())
    engine = None
    started = time.monotonic()
    verification = []
    for offset in range(start, len(pairs), batch_size):
        if engine is None:
            model = None
            if checkpoint is not None or force_fp32:
                from lightglue import LightGlue

                model = LightGlue(features="superpoint", depth_confidence=-1, width_confidence=-1,
                                  mp=False, flash=not force_fp32)
                if checkpoint is not None:
                    state = torch.load(checkpoint, map_location="cpu", weights_only=True)["model"]
                    model.load_state_dict(state, strict=True)
            engine = PaddedLightGlue(arrays, model=model, amp=not force_fp32, flash=not force_fp32)
            verification = engine.verify_against_upstream(
                pairs[:3], fp32_tolerance=1e-4 if force_fp32 else 1e-5,
            )
            if compile_model:
                engine.compile()
        batch = pairs[offset:offset+batch_size]
        if compile_model and len(batch) < batch_size:
            padded = np.concatenate([batch, np.repeat(batch[-1:], batch_size-len(batch), axis=0)])
            values = engine.count_matches(padded[:, 0], padded[:, 1])[:len(batch)]
        else:
            values = engine.count_matches(batch[:, 0], batch[:, 1])
        scores[batch[:, 0], batch[:, 1]] = values
        scores[batch[:, 1], batch[:, 0]] = values
        completed = offset + len(batch)
        if completed % (batch_size * 100) == 0 or completed == len(pairs):
            scores.flush()
            write_json(progress_path, {"completed": completed, "signature": signature})
            speed = (completed-start) / max(time.monotonic()-started, 1e-6)
            print(f"LIGHTGLUE {name} {completed}/{len(pairs)} {speed:.1f} pairs/s ETA={(len(pairs)-completed)/max(speed,1e-6):.0f}s", flush=True)
    if not np.isfinite(scores[pairs[:, 0], pairs[:, 1]]).all():
        raise ValueError("Some required image pairs were not matched")
    manifest = {"status": "complete", "signature": signature, "config": config, "pairs": len(pairs),
                "root": str(root), "upstream_verification": verification, "elapsed_this_run_seconds": time.monotonic()-started}
    write_json(root / "manifest.json", manifest)
    del engine
    torch.cuda.empty_cache()
    return scores, manifest
