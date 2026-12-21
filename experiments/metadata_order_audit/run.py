"""Check ordering evidence against labelled references without using submission feedback."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from experiments.hsu_reproduction.data import DATA, OUTPUT, SALAMANDER

OUT = Path(__file__).resolve().parent


def load(role, name):
    with np.load(OUTPUT / "embeddings" / SALAMANDER / f"{role}_{name}.npz") as f:
        x = f["vectors"]
        return f["image_ids"].astype(int), x / np.linalg.norm(x, axis=1, keepdims=True)


def main():
    meta = pd.read_csv(DATA / "metadata.csv").set_index("image_id")
    rows = meta.loc[meta.dataset.eq(SALAMANDER)].sort_index()
    train = rows[rows.split == "train"]
    truth = train.identity.str.split("_").str[-1].astype(int)
    assert truth.is_monotonic_increasing
    names = rows.path.str.rsplit("/", n=1).str[-1]
    suffix = names.str.extract(r"_(\d+)\.jpg$", expand=False).astype(int)
    assert np.array_equal(suffix, names.rank().astype(int))
    for name in ("miew_ft", "dino"):
        ids, x = load("test", name)
        gallery, hold = (load(r, name) for r in ("gallery", "holdout"))
        ref = np.concatenate((gallery[0], hold[0]))
        assert len(np.unique(ref)) == len(ref) and set(ref) <= set(train.index)
        assert set(ids) == set(rows.index[rows.split.eq("test")])
        scores = x @ np.vstack((gallery[1], hold[1])).T
        idx = scores.argmax(1)
        result = pd.DataFrame(
            {
                "image_id": ids,
                "ref_id": ref[idx],
                "identity_number": truth.loc[ref[idx]].to_numpy(),
                "cosine": scores.max(1),
            }
        ).sort_values("image_id")
        result["top_decile"] = result.cosine >= result.cosine.quantile(0.9)
        result.to_csv(OUT / f"{name}_matches.csv", index=False)
        selected = result[result.top_decile]
        print(
            name,
            len(ref),
            len(selected),
            spearmanr(selected.image_id, selected.identity_number).statistic,
        )


if __name__ == "__main__":
    main()
