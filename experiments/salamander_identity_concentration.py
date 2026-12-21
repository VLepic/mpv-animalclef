"""Bound the size of one latent salamander identity using held groupwise recapture scores."""

import json
from hashlib import sha256
from itertools import combinations
from math import comb

import networkx as nx
import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_array

from experiments.graphs import META, OUT

DEST = OUT / "200_salamander_identity_concentration"
SOURCE = OUT / "197_salamander_anchored_large_groups"
BASE = OUT / "107_salamander_density_repeats" / "odevzdani"


def challenge_group():
    record = json.loads((BASE / "kaggle_result.json").read_text())
    path = BASE / record["fileName"]
    assert sha256(path.read_bytes()).hexdigest() == record["downloaded_sha256"]
    base = pd.read_csv(path).set_index("image_id").cluster
    base = base.loc[
        base.index.intersection(META.index[META.dataset.eq("SalamanderID2025")])
    ]
    group = base.index[base.eq(base.value_counts().idxmax())]
    assert len(group) == 52 and META.orientation.loc[group].eq("top").all()
    names = pd.read_csv(
        OUT / "195_salamander_physical_anchor_splits" / "test_names.csv"
    )
    anchors = (
        names.loc[names.stage.eq(107) & names.photo.isin(group)]
        .set_index("photo")
        .physical_name
    )
    assert len(anchors) == anchors.nunique() == 2
    return group, group.get_indexer(anchors.index)


def worst_subsets(matrix, ids, names, size, set_name):
    rows = []
    selected = META.loc[ids]
    selected = selected[selected.identity.isin(names)]
    for name, group in selected.groupby("identity"):
        if len(group) < size:
            continue
        photos = group.index.to_numpy()
        indices = ids.get_indexer(photos)
        subsets = np.asarray(list(combinations(range(len(photos)), size)))
        left, right = np.triu_indices(size, 1)
        support = matrix[indices[subsets[:, left]], indices[subsets[:, right]]].max(
            axis=1
        )
        weakest = subsets[support.argmin()]
        rows.append(
            {
                "role": set_name,
                "identity": name,
                "photos": len(group),
                "years": group.date.dropna().str[:4].nunique(),
                "subsets": len(support),
                "weakest": float(support.min()),
                "witness": " ".join(map(str, photos[weakest])),
            }
        )
    return pd.DataFrame(rows)


def size_limit(scores, threshold, size, anchors):
    n = len(scores)
    graph = nx.from_numpy_array(np.triu(scores < threshold, 1))
    cliques = [sorted(c) for c in nx.find_cliques(graph)]
    edges = [c for c in cliques if len(c) >= size]
    constraints = np.zeros((len(edges) + 1, n))
    for k, members in enumerate(edges):
        constraints[k, members] = 1
    constraints[-1, anchors] = 1
    limits = np.array([size - 1] * len(edges) + [1])
    fit = milp(
        -np.ones(n),
        integrality=np.ones(n),
        bounds=Bounds(0, 1),
        constraints=LinearConstraint(csr_array(constraints), -np.inf, limits),
        options={"time_limit": 45, "mip_rel_gap": 0},
    )
    witness = np.array([], dtype=int)
    if fit.x is not None:
        witness = np.flatnonzero(fit.x > 0.5)
        assert np.all(constraints[:, witness].sum(axis=1) <= limits)
    upper = n - 1
    if fit.mip_dual_bound is not None and np.isfinite(fit.mip_dual_bound):
        upper = min(upper, int(np.floor(-fit.mip_dual_bound + 1e-6)))
    assert upper >= len(witness)
    largest = max(map(len, cliques))
    return {
        "bound": upper,
        "feasible": len(witness),
        "exact": upper == len(witness),
        "clique_constraints": len(edges),
        "cutoff_edges": graph.number_of_edges(),
        "longest_clique": largest,
        "identity_minimum": max(2, int(np.ceil(largest / (size - 1)))),
        "true_pair_upper": (n // upper) * comb(upper, 2) + comb(n % upper, 2),
        "witness": witness,
        "solver_status": int(fit.status),
    }


def main():
    group, anchors = challenge_group()
    data = np.load(SOURCE / "pair_model.npz")
    ids = pd.Index(data["ids"])
    mats = data["values"]
    positions = ids.get_indexer(group)
    assert min(positions) >= 0
    roles = pd.read_csv(OUT / "151_salamander_connected_recaptures" / "splits.csv.gz")
    held = set(roles.loc[roles.role.isin(["control", "target"]), "identity"])
    experiment, animals = [], []
    for f, matrix in enumerate(mats):
        fold = f"fold{f}"
        calibration = set(
            roles.loc[roles.fold.eq(fold) & roles.role.eq("cal"), "identity"]
        )
        assert held.isdisjoint(roles.loc[roles.fold.eq(fold), "identity"])
        for size in (2, 3, 4):
            cal = worst_subsets(matrix, ids, calibration, size, "calibration")
            hold = worst_subsets(matrix, ids, held, size, "held")
            for table in (cal, hold):
                animals.append(table.assign(size=size, fold=fold))
            for q in (0.0, 0.1):
                threshold = float(np.quantile(cal.weakest, q, method="lower"))
                result = size_limit(
                    matrix[np.ix_(positions, positions)], threshold, size, anchors
                )
                members = group[result.pop("witness")]
                experiment.append(
                    dict(
                        fold=fold,
                        size=size,
                        quantile=q,
                        threshold=threshold,
                        calibration=len(cal),
                        rejected_cal=int((cal.weakest < threshold).sum()),
                        held=len(hold),
                        rejected_held=int((hold.weakest < threshold).sum()),
                        held_max_photos=int(hold.photos.max()),
                        **result,
                        feasible_photos=" ".join(map(str, members)),
                    )
                )
    results = pd.DataFrame(experiment)
    results.to_csv(DEST / "limits.csv", index=False)
    pd.concat(animals, ignore_index=True).to_csv(
        DEST / "subset_controls.csv", index=False
    )
    print(results.drop(columns="feasible_photos").to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
