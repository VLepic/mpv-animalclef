"""Measure registered scutes on every visible turtle pair in every full population."""

from concurrent.futures import ThreadPoolExecutor
from importlib import import_module
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

old = import_module("experiments.186_turtle_registered_scutes.registered")
DEST = Path(__file__).resolve().parent
STRIDE = 1_000_000
EXTRA = {"animals_a", "animals_b", "mixed_a", "mixed_b"}


def packed(a, b):
    return np.minimum(a, b) * STRIDE + np.maximum(a, b)


def build():
    meta, _, panels = old.parents_and_rows()
    banks = [old.head.inputs(), old.transfer.banks()]
    keys, photo_ids = [], []
    for panel, photos in panels.items():
        ids, _, _ = banks[int(panel in EXTRA)]
        selected = photos[photos.isin(ids)].to_numpy(dtype=np.int64)
        assert selected.min() >= 0 and selected.max() < STRIDE
        assert meta.date.loc[selected].notna().all()
        photo_ids.extend(selected)
        a, b = np.triu_indices(len(selected), 1)
        keys.append(packed(selected[a], selected[b]))
    unique = np.unique(np.concatenate(keys))
    ids = np.unique(photo_ids)
    print("All pairs", len(unique), "all valid photos", len(ids), flush=True)
    with np.load(old.DEST / "local.npz") as prev:
        have = pd.Index(prev["ids"])
        pos = have.get_indexer(ids)
        xy, desc, sc = [
            np.zeros((len(ids), *prev[k].shape[1:]), dtype=prev[k].dtype)
            for k in ("points", "desc", "scutes")
        ]
        for k, arr in zip(("points", "desc", "scutes"), (xy, desc, sc), strict=True):
            arr[pos >= 0] = prev[k][pos[pos >= 0]]
    paths = old.crop_sources()
    cv2.setNumThreads(1)

    def get(i):
        key = ids[i]
        with np.load(paths[key] if key in paths else old.crop_path(key)) as src:
            return old.descriptor(src["color"], src["mask"])

    missing = np.flatnonzero(pos < 0)
    with ThreadPoolExecutor(5) as pool:
        for i, arrays in zip(missing, pool.map(get, missing), strict=True):
            xy[i], desc[i], sc[i] = arrays
    print("New descriptors", len(missing), flush=True)
    # Archived results use the same canonical rising ID order and exactly the same algorithm.
    existing = [
        old.DEST / "geometry.csv.gz",
        old.DEST / "wider_geometry.csv.gz",
        old.DEST.parent / "192_turtle_within_group_heads/geometry.csv.gz",
    ]
    cache = pd.concat([pd.read_csv(p, usecols=["a", "b", *old.GEOM]) for p in existing])
    assert (cache.a < cache.b).all()
    cache = cache.drop_duplicates(["a", "b"])
    cache = cache.set_index(packed(cache.a, cache.b))
    loc = cache.index.get_indexer(unique)
    result = np.zeros((len(unique), len(old.GEOM)), np.float32)
    result[loc >= 0] = cache[old.GEOM].to_numpy(dtype=np.float32)[loc[loc >= 0]]
    todo = np.flatnonzero(loc < 0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    d = torch.from_numpy(desc).to(device=device, dtype=torch.float32)
    lookup = pd.Index(ids)
    a_index = lookup.get_indexer(unique // STRIDE)
    b_index = lookup.get_indexer(unique % STRIDE)
    for start in range(0, len(todo), 256):
        idx = todo[start : start + 256]
        a, b = a_index[idx], b_index[idx]
        sim = torch.bmm(d[a], d[b].transpose(1, 2))
        matches = old.indices(sim)
        n = np.bincount(matches[:, 0], minlength=len(idx))
        result[idx, 0] = n
        ends = n.cumsum()
        for j in np.flatnonzero(n >= 4):
            k = matches[ends[j] - n[j] : ends[j], 1:]
            result[idx[j]] = old.correspond(
                xy[a[j], k[:, 0]], xy[b[j], k[:, 1]], sc[a[j]], sc[b[j]]
            )
        if start % 65536 == 0:
            print(start, "/", len(todo), flush=True)
    np.savez_compressed(
        DEST / "geometry.npz", keys=unique, values=result, photo_ids=ids
    )
    print("End", len(todo), "new pairs", int((result[:, 5] >= 2).sum()), flush=True)


if __name__ == "__main__":
    build()
