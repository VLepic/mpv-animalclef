"""Estimate sensitivity of the unlabelled 52-image proposal using stored evidence."""

import json

import numpy as np
import pandas as pd

from experiments.post40.salamanders import ABL, OUT, separate


def main():
    report = json.loads((OUT / "metrics.json").read_text())
    rows = pd.read_csv(OUT / "test_groups.csv")
    rows = rows[rows.cluster == rows.cluster.value_counts().index[0]]
    pairs = pd.read_csv(OUT / "test_pairs.csv")
    pairs = pairs[
        pairs.image_a.isin(rows.image_id) & pairs.image_b.isin(rows.image_id)
    ].copy()
    d = (
        pd.read_csv(ABL / "competition_inference/salamander_predictions.csv")
        .set_index("image_id")
        .cluster
    )

    def partition(sample, cutoff):
        return separate(
            sample, pairs, "cluster", cutoff, report["spot_cutoff"], d
        ).to_numpy()

    cutoff = report["dice_cutoff"]
    full = rows.proposal.to_numpy()

    def differences(a, b):
        return int(np.triu((a[:, None] == a) != (b[:, None] == b), 1).sum())

    assert differences(partition(rows, cutoff), full) == 0
    cases = []
    for name in rows.image_id:
        keep = (rows.image_id != name).to_numpy()
        result = partition(rows.loc[keep], cutoff)
        cases.append(
            {
                "omitted": int(name),
                "changed_remaining_pairs": differences(result, full[keep]),
                "groups": len(set(result)),
            }
        )
    df = pd.DataFrame(cases)
    df.to_csv(OUT / "jackknife.csv", index=False)
    t = pd.read_csv(OUT / "calibration.csv")
    pos = t.loc[t.truth & (t.dice >= 0), "dice"]
    result = {}
    for q in (0.025, 0.05, 0.10):
        c = float(np.quantile(pos, q))
        labels = partition(rows, c)
        result[str(q)] = {
            "cutoff": c,
            "sizes": pd.Series(labels).value_counts().tolist(),
            "changed_vs_main": differences(labels, full),
        }
    groups = rows.set_index("image_id").proposal
    pairs["blocked"] = (
        (pairs.dice >= 0)
        & (pairs.dice < cutoff)
        & pairs.spots_comparable
        & (pairs.spot < report["spot_cutoff"])
        & (pairs.method_d < 24)
        & (pairs.image_a.map(d) != pairs.image_b.map(d))
    )
    pairs["across"] = pairs.image_a.map(groups) != pairs.image_b.map(groups)
    info = {
        "direct_contradictions": int(pairs.blocked.sum()),
        "giant_removed": int(pairs.across.sum()),
        "across_D24": int((pairs.across & (pairs.method_d >= 24)).sum()),
        "jackknife_cases_changed": int((df.changed_remaining_pairs > 0).sum()),
        "jackknife_median": float(df.changed_remaining_pairs.median()),
        "jackknife_max": int(df.changed_remaining_pairs.max()),
        "sensitivity": result,
    }
    (OUT / "stability.json").write_text(json.dumps(info, indent=2))
    print(info)


if __name__ == "__main__":
    main()
