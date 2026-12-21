"""Compare one and two independent cross-cluster confirmations, at frozen thresholds."""

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from experiments.hsu_reproduction.data import ROOT
from experiments.lynx_patch_matching.run import merge

OUT = Path(__file__).resolve().parent / "turtles"
MODEL = ROOT / "experiments/pair_mlp/run/SeaTurtleID2022"
PREV = ROOT / "experiments/salamander_turtle_patches/run/competition_turtle"


def run_rule(frame, base, key, cutoff, guard):
    selected = frame[frame[key] >= cutoff]
    links = {}
    size = Counter(base)
    for f in selected.itertuples():
        i, j = f.i, f.j
        a, b = base[i], base[j]
        if a == b:
            continue
        if a > b:
            a, b, i, j = b, a, j, i
        links.setdefault((a, b), []).append((float(getattr(f, key)), i, j, f.patch6))
    options = []
    for (a, b), observations in links.items():
        rows = sorted(observations, key=lambda x: -x[0])
        if not guard:
            strength = rows[0][0]
        elif min(size[a], size[b]) == 1:
            geometry = [s for s, _, _, p in rows if p >= 5]
            if not geometry:
                continue
            strength = max(geometry)
        else:
            # First feasible score in descending order is the best weaker confirmation.
            strength = next(
                (
                    s
                    for k, (s, i, j, _) in enumerate(rows)
                    if any(u != i and v != j for _, u, v, _ in rows[:k])
                ),
                None,
            )
            if strength is None or (
                guard == "two_plus_patch" and not any(p >= 5 for _, _, _, p in rows)
            ):
                continue
        options.append((a, b, strength, len(rows), sum(p >= 5 for _, _, _, p in rows)))
    used = set()
    labels = base.copy()
    chosen = []
    for a, b, strength, n, geo in sorted(options, key=lambda v: -v[2]):
        if a not in used and b not in used:
            labels[base == b] = a
            used.update((a, b))
            chosen.append((a, b, size[a], size[b], strength, n, geo))
    return labels, pd.DataFrame(
        chosen,
        columns=[
            "a",
            "b",
            "size_a",
            "size_b",
            "strength",
            "accepted_edges",
            "with_geometry",
        ],
    )


def main():
    OUT.mkdir(exist_ok=True)
    metrics = json.loads((MODEL / "metrics.json").read_text())["metrics"]
    report = {}
    for role in ("holdout", "test"):
        rows = pd.read_csv(MODEL / role / "images.csv", dtype={"image_id": str})
        frame = pd.read_csv(
            MODEL / role / "scores.csv", dtype={"image_a": str, "image_b": str}
        )
        assert np.array_equal(
            rows.image_id.to_numpy()[frame.i], frame.image_a
        ) and np.array_equal(rows.image_id.to_numpy()[frame.j], frame.image_b)
        if role == "holdout":
            prior = (
                pd.read_csv(MODEL / "partitions.csv", dtype={"image_id": str})
                .set_index("image_id")
                .loc[rows.image_id]
            )
            base = prior.hardnet_reference.to_numpy()
            frame["lr"] = frame.score_LR_B
        else:
            base = (
                pd.read_csv(PREV / "submission_turtle_hardnet6.csv", dtype=str)
                .set_index("image_id")
                .loc[rows.image_id, "cluster"]
                .to_numpy()
            )
            frame["lr"] = frame.score
        summary = {}
        pred = pd.DataFrame({"image_id": rows.image_id, "base": base})
        for name, key, cutoff, guard in [
            ("hardnet", "patch6", metrics["patch6"]["threshold"], None),
            ("miew", "miew_ft", metrics["miew_ft"]["threshold"], None),
            ("lr", "lr", metrics["LR_B"]["threshold"], None),
            ("two", "lr", metrics["LR_B"]["threshold"], "two"),
            ("two_plus_patch", "lr", metrics["LR_B"]["threshold"], "two_plus_patch"),
        ]:
            new, chosen = run_rule(frame, base, key, cutoff, guard)
            if not guard:
                official = merge(base, frame, key, cutoff)
                assert np.array_equal(
                    new[:, None] == new, official[:, None] == official
                )
            a, b = np.where(np.triu((new[:, None] == new) & (base[:, None] != base), 1))
            info = {"merges": len(chosen), "pairs": len(a)}
            if role == "holdout":
                ids = rows.identity.to_numpy()
                good = ids[a] == ids[b]
                info.update(
                    ari=adjusted_rand_score(ids, new),
                    tp=int(good.sum()),
                    fp=int((~good).sum()),
                    true_by_identity=Counter(ids[a[good]]),
                )
            summary[name] = info
            pred[name] = new
            chosen.to_csv(OUT / f"{role}_{name}_merges.csv", index=False)
        if role == "test":
            previous = (
                pd.read_csv(MODEL / "test/submission_turtle_lr_b.csv", dtype=str)
                .set_index("image_id")
                .loc[rows.image_id, "cluster"]
                .to_numpy()
            )
            assert np.array_equal(
                previous[:, None] == previous,
                pred.lr.to_numpy()[:, None] == pred.lr.to_numpy(),
            )
        pred.to_csv(OUT / f"{role}_groups.csv", index=False)
        report[role] = summary
    (OUT / "metrics.json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    main()
