"""Cross-check dorsal group diversity with the original unadapted image representations."""

from hashlib import sha256
from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.preprocessing import normalize

from experiments.graphs import BASE, META, OUT
from experiments.salamander_identity_concentration import (
    SOURCE,
    challenge_group,
    size_limit,
)

DEST = OUT / "201_salamander_frozen_concentration"


def folds(ids):
    names = (
        META.loc[ids]
        .groupby("identity")
        .agg(photos=("orientation", "size"), dates=("date", "nunique"))
    )
    names = names[names.photos >= 3].copy()
    names["draw"] = [
        sha256(("201-frozen-dorsal-" + name).encode()).hexdigest()
        for name in names.index
    ]
    # Adjacent animals have the same or similar depth of longitudinal coverage.
    ordered = names.sort_values(
        ["photos", "dates", "draw"], ascending=[False, False, True]
    ).copy()
    ordered["half"] = np.arange(len(ordered)) % 2
    return ordered.drop(columns="draw")


def banks(ids):
    with np.load(OUT / "138_salamander_masked_miew" / "vectors.npz") as data:
        loc = pd.Index(data["ids"]).get_indexer(ids)
        assert loc.min() >= 0
        body = normalize(data["body"][loc])
    rows = pd.read_csv(BASE / "rows.csv").set_index("image_id")
    loc = rows.index.get_indexer(ids)
    assert loc.min() >= 0
    mega = normalize(np.load(BASE / "embeddings.npy", mmap_mode="r")[loc])
    with np.load(SOURCE / "pair_model.npz") as evidence:
        loc = pd.Index(evidence["ids"]).get_indexer(ids)
        assert loc.min() >= 0
        pigment = evidence["pigment"][np.ix_(loc, loc)]
    return {"miew_body": body @ body.T, "mega": mega @ mega.T, "pigment": pigment}


def triplets(ids, membership, scores):
    rows = []
    for name in membership.index:
        meta = META.loc[ids]
        g = meta[meta.identity.eq(name)]
        for triplet in combinations(g.index, 3):
            loc = ids.get_indexer(triplet)
            left, right = np.triu_indices(3, 1)
            dates = g.loc[list(triplet), "date"].dropna()
            rows.append(
                dict(
                    identity=name,
                    half=membership.at[name, "half"],
                    photos=" ".join(map(str, triplet)),
                    distinct_days=dates.nunique(),
                    all_dated=len(dates) == 3,
                    years=" ".join(sorted(set(dates.str[:4]))),
                    **{
                        k: float(v[loc[left], loc[right]].max())
                        for k, v in scores.items()
                    },
                )
            )
    return pd.DataFrame(rows)


def main():
    ids = META.index[META.dataset.eq("SalamanderID2025") & META.orientation.eq("top")]
    membership = folds(ids)
    scores = banks(ids)
    data = triplets(ids, membership, scores)
    group, anchors = challenge_group()
    ix = ids.get_indexer(group)
    rows, checks = [], []
    for half in (0, 1):
        fit, hold = data[data.half.eq(half)], data[~data.half.eq(half)]
        thresholds = fit[list(scores)].min()
        for source in (*scores, "either_embedding"):
            keys = ("miew_body", "mega") if source == "either_embedding" else [source]
            weak = np.logical_and.reduce(
                [scores[k][np.ix_(ix, ix)] < thresholds[k] for k in keys]
            )
            passed = np.logical_or.reduce([hold[k] >= thresholds[k] for k in keys])
            result = size_limit((~weak).astype(float), 0.5, 3, anchors)
            rejected = hold.loc[~passed]
            witness = result.pop("witness")
            rows.append(
                dict(
                    calibration_half=half,
                    source=source,
                    calibration_animals=fit.identity.nunique(),
                    held=hold.identity.nunique(),
                    rejected=rejected.identity.nunique(),
                    triples=len(hold),
                    wrong_triples=len(rejected),
                    multiday=hold.distinct_days.eq(3).sum(),
                    wrong_multiday=rejected.distinct_days.eq(3).sum(),
                    **result,
                    thresholds=" ".join(f"{k}={thresholds[k]:.9g}" for k in keys),
                    feasible_photos=" ".join(map(str, group[witness])),
                )
            )
            for year in sorted(set(" ".join(hold.years).split())):
                present = hold.years.str.split().apply(
                    lambda years, selected=year: selected in years
                )
                checks.append(
                    {
                        "calibration_half": half,
                        "source": source,
                        "year": year,
                        "held": hold[present].identity.nunique(),
                        "observed": present.sum(),
                        "rejected": hold[present & ~passed].identity.nunique(),
                        "wrong": int((present & ~passed).sum()),
                    }
                )
    membership.to_csv(DEST / "animals.csv")
    data.to_csv(DEST / "all_known_triplets.csv", index=False)
    results = pd.DataFrame(rows)
    results.to_csv(DEST / "frozen_limits.csv", index=False)
    pd.DataFrame(checks).to_csv(DEST / "years.csv", index=False)
    print(
        results.drop(
            columns=["feasible_photos", "clique_constraints", "solver_status"]
        ).to_string(index=False)
    )


if __name__ == "__main__":
    main()
