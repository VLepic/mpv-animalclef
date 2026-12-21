"""Cached sparse SIFT/LightGlue evidence from our photos."""

from __future__ import annotations

import argparse
import hashlib
import threading
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch

from experiments.hsu_reproduction.data import (
    LYNX,
    OUTPUT,
    SALAMANDER,
    SPECIES,
    TURTLE,
    atomic_npz,
    load_image,
    splits,
    square,
)
from salamander.local import PaddedLightGlue

SIDE = 512
POINTS = 512
CALIBRATION_IMAGES = 160
WORKERS = 6
_thread = threading.local()


def calibration_rows(gallery, limit=CALIBRATION_IMAGES):
    multiple = gallery.loc[gallery.identity.duplicated(keep=False)]
    take = min(len(multiple), limit)
    sample = multiple.sample(take, random_state=42)
    if take < limit:
        other = gallery.loc[~gallery.index.isin(multiple.index)]
        import pandas as pd

        sample = pd.concat(
            [
                sample,
                other.sample(min(len(other), limit - take), random_state=42),
            ]
        )
    return sample.sort_index().reset_index(drop=True)


def _sift_photo(item):
    from lightglue import SIFT

    path, flip, points, side = item
    if getattr(_thread, "points", None) != points:
        _thread.extractor = SIFT(max_num_keypoints=points).eval()
        _thread.points = points
    rgb = np.array(square(load_image(path), side))
    if flip:
        rgb = np.ascontiguousarray(rgb[:, ::-1])
    tensor = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
    with torch.inference_mode():
        result = _thread.extractor.extract(tensor, resize=None)
    return {
        name: result[name][0].numpy()
        for name in ("keypoints", "descriptors", "scales", "oris")
    }


def sift_arrays(kind, split, rows, points, flip=False, *, side=SIDE, destination=OUTPUT):
    format_tag = "" if side == SIDE else f"_sz{side}"
    out = (
        destination
        / "sift"
        / kind
        / f"{split}_{points}{format_tag}{'_mirror' if flip else ''}.npz"
    )
    names = ("keypoints", "descriptors", "scales", "oris", "counts", "sizes")
    ids = rows.image_id.tolist()
    if out.exists():
        with np.load(out, allow_pickle=False) as saved:
            if saved["image_ids"].tolist() != ids:
                raise ValueError(f"SIFT IDs changed for {out}")
            return {name: saved[name] for name in names}
    count = len(rows)
    arrays = {
        "keypoints": np.zeros((count, points, 2), dtype=np.float32),
        "descriptors": np.zeros((count, points, 128), dtype=np.float32),
        "scales": np.zeros((count, points), dtype=np.float32),
        "oris": np.zeros((count, points), dtype=np.float32),
        "counts": np.zeros(count, dtype=np.int32),
        "sizes": np.full((count, 2), side, dtype=np.float32),
    }
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        for i, result in enumerate(
            pool.map(_sift_photo, [(path, flip, points, side) for path in rows.path])
        ):
            n = len(result["keypoints"])
            arrays["counts"][i] = n
            for name in result:
                arrays[name][i, :n] = result[name]
    atomic_npz(out, image_ids=np.asarray(ids, dtype=str), **arrays)
    print(
        f"SIFT {kind} {split} {side}px {points} points flip={flip} n={count}",
        flush=True,
    )
    return arrays


class LocalEvidence:
    """Compute each pair at most once, sharing evidence across stages and variants."""

    def __init__(self, kind, split, rows, points, flip=False, *, side=SIDE, destination=OUTPUT):
        self.arrays = sift_arrays(kind, split, rows, points, side=side, destination=destination)
        self.n = len(rows)
        self.flip = flip
        self.points = points
        if flip:
            mirror = sift_arrays(kind, split, rows, points, flip=True, side=side, destination=destination)
            self.arrays = {
                name: np.concatenate([array, mirror[name]])
                for name, array in self.arrays.items()
            }
        tag = hashlib.sha256(",".join(rows.image_id).encode()).hexdigest()[:12]
        format_tag = "" if side == SIDE else f"_sz{side}"
        self.path = (
            destination
            / "counts"
            / kind
            / f"{split}_{points}_{tag}{format_tag}{'_mirror' if flip else ''}.npz"
        )
        self.cache = np.full((self.n, self.n), -1, dtype=np.int16)
        if self.path.exists():
            with np.load(self.path, allow_pickle=False) as data:
                self.cache[:] = data["counts"]
        self.engine = None

    def counts(self, pairs):
        if len(pairs) == 0:
            return np.empty(0, dtype=np.int16)
        candidates = pairs if self.flip else np.sort(pairs, axis=1)
        left, right = candidates.T
        missing = np.unique(candidates[self.cache[left, right] < 0], axis=0)
        if len(missing):
            self.fill(missing)
        return self.cache[left, right]

    def fill(self, pairs):
        from lightglue import LightGlue

        if self.engine is None:
            arrays = self.arrays
            if self.points >= 1024:
                # Keep every extracted point and omit unused columns of padding.
                width = max(32, (int(arrays["counts"].max()) + 31) // 32 * 32)
                arrays = {
                    name: value if name in ("counts", "sizes") else value[:, :width]
                    for name, value in arrays.items()
                }
            model = LightGlue(
                features="sift",
                depth_confidence=-1,
                width_confidence=-1,
                flash=True,
                mp=False,
            )
            self.engine = PaddedLightGlue(arrays, model=model)
        print(f"MATCH {self.path.name} start {len(pairs)}", flush=True)
        batch_size = max(8, min(48, 32768 // self.points))
        since = 0
        for begin in range(0, len(pairs), batch_size):
            left, right = pairs[begin : begin + batch_size].T
            probabilities, _ = self.engine.probabilities(
                left, right + self.n if self.flip else right
            )
            self.cache[left, right] = (probabilities > 0.50).sum(dim=1).cpu().numpy()
            since += len(left)
            if since >= 12000:
                atomic_npz(self.path, counts=self.cache)
                print(
                    f"MATCH {self.path.name} {begin + len(left)}/{len(pairs)}",
                    flush=True,
                )
                since = 0
        atomic_npz(self.path, counts=self.cache)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--points", type=int, default=POINTS)
    parser.add_argument("--aligned", action="store_true")
    parser.add_argument("--split", choices=("holdout", "test", "both"), default="both")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    _, _, views = splits()
    points = 1024 if args.aligned else args.points
    for kind in SPECIES:
        for split, rows in views[kind].items():
            if split != "gallery" and args.split not in ("both", split):
                continue
            if len(rows):
                if split == "gallery":
                    rows = calibration_rows(
                        rows, 200 if args.aligned else CALIBRATION_IMAGES
                    )
                    split = "gallery200" if args.aligned else split
                sift_arrays(kind, split, rows, points)
                if kind == LYNX and split in ("test", "holdout"):
                    sift_arrays(kind, split, rows, points, flip=True)
                if args.aligned and split in ("test", "holdout"):
                    if kind == SALAMANDER:
                        sift_arrays(kind, split, rows, 2048, side=768)
                    elif kind == TURTLE:
                        sift_arrays(kind, split, rows, 1024, side=1024)


if __name__ == "__main__":
    main()
