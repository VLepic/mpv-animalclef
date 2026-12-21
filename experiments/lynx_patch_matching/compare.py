"""Check complementary evidence against MiewID and archived SIFT/LightGlue."""

import json

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from experiments.hsu_reproduction.data import LYNX, OUTPUT
from experiments.lynx_patch_matching.run import DEST, merge, pair_metrics


def main():
    scores = pd.read_csv(DEST / "scores.csv")
    images = pd.read_csv(DEST / "images.csv", dtype={"image_id": str})
    pred = pd.read_csv(DEST / "partitions.csv", dtype={"image_id": str})
    hold = images[images.role == "holdout"]
    assert pred.image_id.tolist() == hold.image_id.tolist()
    primary = json.loads((DEST / "metrics.json").read_text())
    models = primary["methods"]
    chosen = max(
        (k for k in models if k.startswith("lynx_")), key=lambda k: models[k]["tune_ap"]
    )
    scores["miew_plus_patch"] = scores.miew + 0.05 * np.log1p(scores[chosen])
    tune = scores[scores.role == "tune"]
    h = scores[scores.role == "holdout"].copy()
    h[["i", "j"]] -= hold.idx.min()
    budget = int((~h.same).sum() * 0.01)
    threshold = np.nextafter(tune.loc[~tune.same, "miew_plus_patch"].max(), np.inf)
    new = merge(pred.baseline.to_numpy(), h, "miew_plus_patch", threshold)
    pred["miew_plus_patch"] = new
    pred.to_csv(DEST / "partitions.csv", index=False)
    changes = np.triu(
        (new[:, None] == new)
        & (pred.baseline.to_numpy()[:, None] != pred.baseline.to_numpy()),
        k=1,
    )
    correct = pred.identity.to_numpy()[:, None] == pred.identity.to_numpy()
    out = {
        "chosen_lynx": chosen,
        "budget": budget,
        "fusion_metrics": pair_metrics(h, "miew_plus_patch", budget),
        "threshold": threshold,
        "fusion_ari": adjusted_rand_score(pred.identity, new),
        "added_tp": int((changes & correct).sum()),
        "added_fp": int((changes & ~correct).sum()),
    }
    archive = OUTPUT / "counts" / LYNX / "holdout_512_97c16a56eb12.npz"
    counts = np.load(archive)["counts"]
    assert counts.shape == (len(hold), len(hold))
    h["lightglue"] = counts[h.i, h.j]
    archived = h.loc[h.lightglue >= 0].copy()
    archived["lightglue_plus_patch"] = np.log1p(archived.lightglue) + 0.25 * np.log1p(
        archived[chosen]
    )
    sub_budget = int((~archived.same).sum() * 0.01)
    out["archived_comparison"] = {
        "pairs": len(archived),
        "positives": int(archived.same.sum()),
        "budget": sub_budget,
        "methods": {
            k: pair_metrics(archived, k, sub_budget)
            for k in ["lightglue", chosen, "lightglue_plus_patch"]
        },
    }
    (DEST / "comparison.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
