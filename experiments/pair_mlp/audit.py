"""Check stored predictions and separate known-gallery from unseen identities."""

import json

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, average_precision_score

from experiments.hsu_reproduction.data import SALAMANDER, TURTLE, splits
from experiments.pair_mlp.features import RUN


def audit(kind, gallery):
    p = RUN / kind
    report = json.loads((p / "metrics.json").read_text())
    pred = pd.read_csv(p / "partitions.csv")
    known = pred.identity.isin(gallery.identity).to_numpy()
    f = pd.read_csv(p / "holdout/scores.csv")
    groups = {}
    for name, subset in [("gallery_known", known), ("gallery_unseen", ~known)]:
        k = np.flatnonzero(subset)
        keep = subset[f.i] & subset[f.j]
        rows = pred.iloc[k]
        groups[name] = {
            "images": len(rows),
            "ids": rows.identity.nunique(),
            "pairs": int(keep.sum()),
            "metrics": {},
        }
        for key in ["baseline", "hardnet_reference", *report["metrics"]]:
            data = {"ari": adjusted_rand_score(rows.identity, rows[key])}
            if key in report["metrics"]:
                data["second_ari"] = adjusted_rand_score(
                    rows.identity, rows["second_" + key]
                )
                if f.same[keep].nunique() == 2:
                    data["pair_ap"] = average_precision_score(
                        f.same[keep], f["score_" + key][keep]
                    )
            groups[name]["metrics"][key] = data
    for model, r in report["metrics"].items():
        for col, base, stage in [
            (model, "baseline", "from_hsu"),
            ("second_" + model, "hardnet_reference", "after_hardnet"),
        ]:
            val = pred[col].to_numpy()
            orig = pred[base].to_numpy()
            a, b = np.where(np.triu((val[:, None] == val) & (orig[:, None] != orig), 1))
            correct = pred.identity.to_numpy()[a] == pred.identity.to_numpy()[b]
            assert (correct.sum(), (~correct).sum()) == (
                r[stage]["added_tp"],
                r[stage]["added_fp"],
            )
            assert (
                abs(adjusted_rand_score(pred.identity, val) - r[stage]["ari"]) < 1e-12
            )
    (p / "gallery_audit.json").write_text(json.dumps(groups, indent=2) + "\n")


if __name__ == "__main__":
    views = splits()[2]
    for species in (TURTLE, SALAMANDER):
        audit(species, views[species]["gallery"])
