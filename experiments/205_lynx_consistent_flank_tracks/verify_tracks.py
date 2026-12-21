"""Reproduce representative measured fits and save actual held-out coordinates and matrices."""

import json
from itertools import combinations

import cv2
import dense
import measure
import numpy as np
import pandas as pd

from experiments.graphs import ROOT

KEY = ["a", "b", "c"]
cv2.setNumThreads(1)
base = measure.DEST
manifest = ROOT / "outputs/animal_sam_ablation/LynxID2025/segmentation_manifest.json"
dense.DIR = type(base)(json.loads(manifest.read_text())["root"])
dense.RECORDS = {
    int(r["image_id"]): r for r in json.loads((dense.DIR / "records.json").read_text())
}
for folder in [base, base / "720"]:
    chosen = []
    for prefix, panel in [("", "test"), ("within_", "cal_0")]:
        m = pd.read_csv(folder / f"{prefix}measurements.csv.gz")
        tri = (
            pd.read_csv(folder / f"{prefix}shortlist.csv.gz")
            .query("panel==@panel")[KEY]
            .drop_duplicates()
        )
        current = m.merge(tri, on=KEY)
        if prefix:
            current = current.dropna(subset=["projection", "cycle"]).copy()
            current["max_error"] = current[["projection", "cycle"]].max(axis=1)
            current = current.nsmallest(2, "max_error")
        else:
            current = current[current.valid_edges.ge(2)]
        for row in current.itertuples():
            chosen.append(
                (
                    prefix or "cross",
                    panel,
                    tuple(int(getattr(row, k)) for k in KEY),
                    row,
                )
            )
    keys = {key for _, _, t, _ in chosen for key in t}
    if folder == base:
        measure.features()
    else:
        measure.POINTS = {k: dense.image_points(k)[1] for k in sorted(keys)}
    edges = sorted({e for _, _, t, _ in chosen for e in combinations(t, 2)})
    measure.MATCHES = dict(measure.match(e) for e in edges)
    records = []
    for role, panel, t, r in chosen:
        record = {"role": role, "panel": panel, "images": t}
        result = measure.triangle(t, record)
        assert np.allclose(
            result[3:],
            [r.valid_edges, r.central_tracks, r.spread, r.projection, r.cycle],
            equal_nan=True,
            atol=0.0002,
        )
        record["projection"] = None if not np.isfinite(r.projection) else r.projection
        record["cycle"] = None if not np.isfinite(r.cycle) else r.cycle
        records.append(record)
    (folder / "track_examples.json").write_text(
        json.dumps(records, indent=2, allow_nan=False) + "\n"
    )
    print(folder.name, len(records), "verified")
