"""Reproducible blind draw from the identity-disjoint exp52 evaluation split."""

from pathlib import Path

import numpy as np
import pandas as pd

from experiments.hsu_reproduction.data import DATA, ROOT

OUT = Path(__file__).resolve().parent
REVIEW = ROOT / "experiments/salamander_crossview_review"


def draw():
    split = pd.read_csv(ROOT / "experiments/salamander_unordered/split.csv")
    rows = split.merge(
        pd.read_csv(DATA / "metadata.csv"), on="image_id", validate="1:1"
    )
    known = pd.read_csv(REVIEW / "key.csv")
    pool = rows.query("role == 'eval' and orientation == 'top'")
    pool = pool[~pool.identity.isin(known.identity)].sort_values("image_id")
    rng = np.random.default_rng(54)
    ids = rng.choice(sorted(pool.identity.unique()), 16, replace=False)
    picks = [rng.choice(pool.loc[pool.identity == ident, "image_id"]) for ident in ids]
    return (
        pool.set_index("image_id")
        .loc[picks, ["identity", "role", "path"]]
        .reset_index()
    )


if __name__ == "__main__":
    draw().to_csv(OUT / "sample.csv", index=False)
