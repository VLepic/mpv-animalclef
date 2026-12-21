"""Recompute ARI and changes from saved image IDs, partitions, and true identities."""

import json

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from experiments.hsu_reproduction.data import ROOT, SALAMANDER, TURTLE
from experiments.salamander_turtle_patches.run import RUN


def main():
    lynx = pd.read_csv(
        ROOT / "experiments/lynx_patch_matching/run/partitions.csv",
        dtype={"image_id": str},
    )
    truth = [lynx.identity.to_numpy()]
    combined = {}
    report = {}
    for kind in (SALAMANDER, TURTLE):
        path = RUN / kind
        summary = json.loads((path / "metrics.json").read_text())
        images = {
            role: pd.read_csv(path / f"{role}_images.csv", dtype={"image_id": str})
            for role in ("tune", "holdout")
        }
        assert set(images["tune"].identity).isdisjoint(images["holdout"].identity)
        report[kind] = {}
        for role, rows in images.items():
            pairs = pd.read_csv(path / f"{role}_pairs.csv", dtype={"a": str, "b": str})
            assert np.array_equal(rows.image_id.to_numpy()[pairs.i], pairs.a)
            assert np.array_equal(rows.image_id.to_numpy()[pairs.j], pairs.b)
            assert np.array_equal(
                rows.identity.to_numpy()[pairs.i] == rows.identity.to_numpy()[pairs.j],
                pairs.same,
            )
            shortlisted = pairs[pairs.shortlist]
            report[kind][role] = {
                "images": len(rows),
                "identities": rows.identity.nunique(),
                "with_points": int((rows.points > 0).sum()),
                "pairs": len(pairs),
                "shortlist": len(shortlisted),
                "shortlist_positive": int(shortlisted.same.sum()),
            }
        p = pd.read_csv(path / "partitions.csv", dtype={"image_id": str})
        assert len(p) == 384 and np.array_equal(images["holdout"].image_id, p.image_id)
        truth.append(p.identity.to_numpy())
        ids = p.identity.to_numpy()
        base = p.baseline.to_numpy()
        old = base[:, None] == base
        for rule, metrics in summary.items():
            labels = p[rule].to_numpy()
            assert abs(adjusted_rand_score(ids, labels) - metrics["ari"]) < 1e-12
            add = np.triu((labels[:, None] == labels) & ~old, 1)
            correct = ids[:, None] == ids
            assert (add & correct).sum() == metrics["added_tp"] and (
                add & ~correct
            ).sum() == metrics["added_fp"]
            support = pd.Series(ids[np.where(add & correct)[0]]).value_counts()
            report[kind][rule] = {
                "identities_gaining_pairs": len(support),
                "top_gain": support.head(2).to_dict(),
            }
            combined.setdefault(
                rule,
                [
                    lynx.lightglue_plus_hardnet_10.astype(str)
                    .map(lambda x: "lynx_" + x)
                    .to_numpy()
                ],
            )
            combined[rule].append(np.array([kind + "_" + str(n) for n in labels]))
    report["combined"] = {
        key: adjusted_rand_score(np.concatenate(truth), np.concatenate(parts))
        for key, parts in combined.items()
    }
    (RUN / "verification.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
