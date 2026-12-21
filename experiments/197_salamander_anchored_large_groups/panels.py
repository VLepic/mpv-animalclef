"""Rebuild real 689-picture HDBSCAN populations with external physical references available."""

from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import pandas as pd
import torch
from scipy.sparse.csgraph import connected_components
from source import DEST, META, STRESS, designs, strict_edges

from experiments.hsu_reproduction.data import SALAMANDER, splits
from experiments.hsu_reproduction.local import LocalEvidence, calibration_rows
from experiments.hsu_reproduction.stage_a import fit_calibrations
from experiments.salamander_expanded_density import bank
from experiments.salamander_full_parent import disagreements
from experiments.salamander_gallery_panels import density


def run():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    rows = META[META.dataset.eq(SALAMANDER)].sort_index()
    train = rows[rows.split.eq("train")]
    dorsal = train.index[train.orientation == "top"]
    sides = train.index.difference(dorsal)
    _design, ctrl, target = designs()
    held = set(META.identity.loc[np.r_[ctrl, target]])
    ds = dorsal[META.identity.loc[dorsal].isin(held)]
    edges = strict_edges()
    edges = edges[edges.a.isin(ds) & edges.b.isin(ds)]
    ek = pd.Index(np.union1d(edges.a, edges.b))
    mat = np.zeros((len(ek), len(ek)), bool)
    mat[ek.get_indexer(edges.a), ek.get_indexer(edges.b)] = True
    _, labs = connected_components(mat, directed=False)
    units = [ek[labs == i] for i in np.unique(labs)]
    models, evidence = bank(rows)
    v = models["miew_ft"]["vectors"]
    v = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-8)
    sims = v @ v.T
    directory = DEST / "panels"
    directory.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=DEST) as temp:
        work = Path(temp)
        evidence.path = work / "counts.npz"
        with np.load(STRESS / "counts.npz") as data:
            evidence.cache = data["counts"]
        gallery = splits()[2][SALAMANDER]["gallery"]
        cal = fit_calibrations(
            SALAMANDER,
            gallery,
            LocalEvidence(SALAMANDER, "gallery", calibration_rows(gallery), 512),
        )
        prior = pd.read_csv(STRESS / "uniform_0.csv").set_index("image_id").cluster
        replay = density("draw", prior.index, rows, models, evidence, cal, work)
        delta = disagreements(prior, replay)
        print("uniform_0 reproduction", delta, flush=True)
        assert delta == 0
        for seed in range(8):
            rng = np.random.default_rng(19700 + seed)
            q = np.array([rng.choice(u) for u in units])
            within = ds.difference(ek)
            outside = dorsal.difference(ds)
            ref = sims[:, rows.index.get_indexer(q)].max(axis=1)
            hh = ref[rows.index.get_indexer(within)] + rng.normal(0, 0.05, len(within))
            ff = ref[rows.index.get_indexer(outside)] + rng.normal(
                0, 0.07, len(outside)
            )
            side = rng.choice(sides, 298, replace=False)
            for k, n in enumerate([40, 80, 140, len(within)]):
                chosen = np.r_[
                    q,
                    within[np.argsort(-hh)[:n]],
                    outside[np.argsort(ff)[: 391 - len(q) - n]],
                    side,
                ]
                ids = pd.Index(np.sort(chosen), name="image_id")
                assert len(ids) == len(ids.unique()) == 689 and len(
                    ek.intersection(ids)
                ) == len(units)
                path = directory / f"enriched_{seed}_{k}.csv"
                if path.exists():
                    continue
                lab = density("draw", ids, rows, models, evidence, cal, work)
                pd.DataFrame({"density": lab, "query": ids.isin(q)}).to_csv(path)
                print(seed, n, "largest", lab.value_counts().max(), flush=True)


if __name__ == "__main__":
    run()
