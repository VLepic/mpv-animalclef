"""Apply predeclared cross-day gates on full archived 75 and 172 partitions."""

import json
from collections import defaultdict
from itertools import product

import numpy as np
import pandas as pd
from registered import DEST, GEOM, parents_and_rows
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BODY = ["miew", "miew_margin", "body", "body_margin"]
MODELS = {"body": BODY, "registrace": BODY + GEOM[:5], "stitky": BODY + GEOM}
NAMES = {"before": "75", "fixed_one_day": "172"}


def group_candidates(rows, parent, meta, method):
    groups = parent.groupby(parent).groups
    dates = {g: frozenset(meta.date.loc[members]) for g, members in groups.items()}
    edges = defaultdict(dict)
    for r in rows.itertuples(index=False):
        x, y = parent.at[r.a], parent.at[r.b]
        if (
            x == y
            or len(groups[x]) * len(groups[y]) > 24
            or not dates[x].isdisjoint(dates[y])
        ):
            continue
        if method != "body" and r.anchors < 4:
            continue
        if method == "stitky" and (r.scutes < 2 or r.advantage <= 0):
            continue
        if x > y:
            x, y = y, x
        edges[x, y][r.a, r.b] = r.score
    ranked = defaultdict(list)
    for (x, y), scores in edges.items():
        left, right = groups[x], groups[y]
        mat = np.array(
            [[scores.get(tuple(sorted((a, b))), -1) for b in right] for a in left]
        )
        strength = min(mat.max(axis=0).min(), mat.max(axis=1).min())
        if strength < 0:
            continue
        ranked[x].append((strength, y))
        ranked[y].append((strength, x))
    best = {}
    for group, options in ranked.items():
        ordered = sorted(options, reverse=True)
        if len(ordered) == 1 or ordered[0][0] > ordered[1][0]:
            best[group] = ordered[0]
    result = []
    for x, (strength, y) in best.items():
        if x < y and y in best and best[y][1] == x:
            result.append((x, y, strength))
    return result


def measure(parent, choices, meta):
    labels = parent.copy()
    known = meta.identity.loc[parent.index].dropna()
    groups = parent.groupby(parent).groups
    pairs = []
    for x, y, s in choices:
        left, right = groups[x], groups[y]
        labels.loc[right] = x
        for i, j in product(left, right):
            a, b = sorted((i, j))
            ta, tb = meta.identity.at[a], meta.identity.at[b]
            check = int(ta == tb) if pd.notna(ta) and pd.notna(tb) else None
            pairs.append(
                {
                    "a": a,
                    "b": b,
                    "small": min(len(left), len(right)),
                    "large": max(len(left), len(right)),
                    "days": abs(
                        (
                            pd.Timestamp(meta.date.at[a])
                            - pd.Timestamp(meta.date.at[b])
                        ).days
                    ),
                    "correct": check,
                    "animal": ta if check == 1 else None,
                    "score": s,
                }
            )
    assert labels.nunique() == parent.nunique() - len(choices)
    ka = known.index
    before = adjusted_rand_score(known, parent.loc[ka]) if len(known) else np.nan
    after = adjusted_rand_score(known, labels.loc[ka]) if len(known) else np.nan
    return (
        labels,
        pairs,
        {
            "pictures": len(parent),
            "known_pictures": len(ka),
            "groups": len(choices),
            "pairs": len(pairs),
            "known": sum(r["correct"] is not None for r in pairs),
            "correct": sum(r["correct"] == 1 for r in pairs),
            "animals": len({r["animal"] for r in pairs if r["correct"] == 1}),
            "base_ari": before,
            "ari": after,
            "delta": after - before,
            "macro": (after - before) / 4,
        },
    )


def eligible_calibration(choices, parents, meta):
    options = sorted(
        {0.5} | {s for points in choices.values() for _, _, s in points if s >= 0.5}
    )
    trace = []
    for cut in options:
        both = True
        for name, points in choices.items():
            _, _, r = measure(parents[name], [p for p in points if p[2] >= cut], meta)
            enough = (
                r["animals"] >= 3
                and r["known"] > 0
                and r["correct"] >= 0.95 * r["known"]
            )
            trace.append(dict(cut=cut, base=NAMES[name], valid=enough, **r))
            both &= enough
        if both:
            return cut, trace
    return None, trace


def audit_context(meta, parents, panels, raw):
    fit = set(meta.identity.loc[panels["fit"]])
    cal = set(meta.identity.loc[panels["cal"]])
    gallery = pd.read_csv(
        DEST.parent / "123_turtle_historical_head_lora/historical_photos.csv"
    )
    gallery = set(gallery.identity)
    assert fit.isdisjoint(cal)
    stats = []
    for panel, keys in panels.items():
        t = meta.loc[keys]
        ids = set(t.identity.dropna())
        days = t.date.to_numpy()
        identity = t.identity.to_numpy()
        a, b = np.triu_indices(len(t), 1)
        true = (
            (days[a] != days[b]) & (identity[a] == identity[b]) & pd.notna(identity[a])
        )
        if panel not in ("fit", "cal"):
            assert not (ids & (fit | cal | gallery))
        p = raw[raw.panel == panel]
        x, y = meta.identity.loc[p.a].to_numpy(), meta.identity.loc[p.b].to_numpy()
        for col in parents.get(panel, ["raw"]):
            different = np.ones(len(a), bool)
            available = np.ones(len(p), bool)
            if col != "raw":
                parent = parents[panel][col]
                v = parent.loc[keys].to_numpy()
                different = v[a] != v[b]
                dates = t.date.groupby(parent).agg(set)
                size = parent.value_counts().to_dict()
                allowed = {
                    tuple(sorted((i, j)))
                    for i in dates.index
                    for j in dates.index
                    if i < j
                    and dates[i].isdisjoint(dates[j])
                    and size[i] * size[j] <= 24
                }
                different = np.array(
                    [tuple(sorted((i, j))) in allowed for i, j in zip(v[a], v[b])]
                )
                available = np.array(
                    [
                        tuple(sorted((i, j))) in allowed
                        for i, j in zip(parent.loc[p.a], parent.loc[p.b])
                    ]
                )

            reg = p.anchors.to_numpy() >= 4
            sc = (p.scutes.to_numpy() >= 2) & (p.advantage.to_numpy() > 0)
            for tier, mask in [
                ("retrieval", available),
                ("registration", available & reg),
                ("scutes", available & reg & sc),
            ]:
                valid = mask & pd.notna(x) & pd.notna(y)
                good = valid & (x == y)
                n, k, c, animals = (
                    int(mask.sum()),
                    int(valid.sum()),
                    int(good.sum()),
                    len(set(x[good])),
                )
                stats.append(
                    {
                        "panel": panel,
                        "base": NAMES.get(col, col),
                        "tier": tier,
                        "all_photos": len(t),
                        "labelled_photos": t.identity.notna().sum(),
                        "held_ids": len(ids),
                        "shared_fit": len(ids & fit),
                        "shared_cal": len(ids & cal),
                        "shared_gallery": len(ids & gallery),
                        "eligible_true_pairs": int((true & different).sum()),
                        "eligible_true_animals": len(
                            set(identity[a[true & different]])
                        ),
                        "pairs": n,
                        "known": k,
                        "correct": c,
                        "animals": animals,
                    }
                )
    pd.DataFrame(stats).to_csv(DEST / "coverage.csv", index=False)


def check_reconstruction(meta, parents):
    checks = []
    for panel, frame in parents.items():
        if panel == "cal":
            continue
        path = DEST.parent / (
            "169_turtle_cross_side_transfer"
            if panel in ("animals_a", "animals_b", "mixed_a", "mixed_b")
            else "168_turtle_cross_side_heads"
        )
        fresh = path.name.startswith("169")
        f = pd.read_csv(
            path
            / (
                f"{panel}_after_season_predictions.csv"
                if fresh
                else f"{panel}_predictions.csv"
            ),
            dtype=str,
        ).set_index("image_id")
        f.index = f.index.astype(int)
        old = f["before" if fresh else "parent75"]
        after = f["directed" if fresh else "directed_fixed_zero"]
        pred = old.copy()
        for _, g in old.groupby(after):
            if g.nunique() > 1 and meta.date.loc[g.index].nunique() == 1:
                pred.loc[g.index] = g.iloc[0]
        for source, target in [(old, "before"), (pred, "fixed_one_day")]:
            l, r = source.loc[frame.index].to_numpy(), frame[target].to_numpy()
            assert np.array_equal(l[:, None] == l, r[:, None] == r)
            checks.append(
                {
                    "panel": panel,
                    "base": NAMES[target],
                    "photos": len(frame),
                    "different_pairs": 0,
                }
            )
    pd.DataFrame(checks).to_csv(DEST / "reproduction.csv", index=False)


def run():
    meta, parents, panels = parents_and_rows()
    check_reconstruction(meta, parents)
    raw = pd.read_csv(DEST / "retrieved.csv.gz").merge(
        pd.read_csv(DEST / "geometry.csv.gz"), on=["a", "b"], validate="many_to_one"
    )
    audit_context(meta, parents, panels, raw)
    fit = raw[raw.panel == "fit"]
    target = meta.identity.loc[fit.a].to_numpy() == meta.identity.loc[fit.b].to_numpy()
    scores = []
    records = []
    threshold = {}
    calibration = []
    coefficients = []
    proposals = []
    leave = []
    test_predictions = {}
    for kind, columns in MODELS.items():
        model = make_pipeline(
            StandardScaler(), LogisticRegression(C=0.3, max_iter=500)
        ).fit(fit[columns], target)
        coefficients.extend(
            {
                "method": kind,
                "feature": col,
                "coef": w,
                "mean": m,
                "scale": sc,
                "intercept": model[-1].intercept_[0],
            }
            for col, w, m, sc in zip(
                columns, model[-1].coef_[0], model[0].mean_, model[0].scale_
            )
        )
        raw["score"] = model.predict_proba(raw[columns])[:, 1]
        all_opts = {
            (panel, col): group_candidates(
                raw[raw.panel == panel], parent[col], meta, kind
            )
            for panel, parent in parents.items()
            for col in parent
        }
        cut, tr = eligible_calibration(
            {col: all_opts["cal", col] for col in parents["cal"]}, parents["cal"], meta
        )
        threshold[kind] = cut
        calibration.extend(dict(method=kind, **r) for r in tr)
        for (panel, col), opts in all_opts.items():
            parent = parents[panel][col]
            proposals.extend(
                {
                    "panel": panel,
                    "base": NAMES[col],
                    "method": kind,
                    "left": x,
                    "right": y,
                    "score": s,
                }
                for x, y, s in opts
            )
            for label, c in [("calibrated", cut), ("fixed_05", 0.5)]:
                selected = [p for p in opts if c is not None and p[2] >= c]
                pred, links, row = measure(parent, selected, meta)
                if panel == "test":
                    test_predictions[f"{NAMES[col]}_{kind}_{label}"] = pred
                prefix = {
                    "panel": panel,
                    "base": NAMES[col],
                    "method": kind,
                    "threshold": label,
                }
                scores.append(dict(**prefix, **row))
                records.extend(dict(**prefix, **r) for r in links)
                if kind == "stitky" and row["known_pictures"] and selected:
                    truth = meta.identity.loc[parent.index].dropna()
                    for animal in truth.unique():
                        t = truth[truth != animal]
                        d = adjusted_rand_score(t, pred[t.index]) - adjusted_rand_score(
                            t, parent[t.index]
                        )
                        leave.append(dict(**prefix, omitted=animal, macro=d / 4))
    outs = [
        ("evaluation.csv", scores),
        ("changed_pairs.csv.gz", records),
        ("calibration.csv", calibration),
        ("proposals.csv", proposals),
        ("coefficients.csv", coefficients),
        ("leave_one_out.csv", leave),
    ]
    for name, rows in outs:
        columns = (
            ["panel", "base", "method", "threshold", "omitted", "macro"]
            if name == "leave_one_out.csv"
            else None
        )
        pd.DataFrame(rows, columns=columns).to_csv(DEST / name, index=False)
    (DEST / "thresholds.json").write_text(
        json.dumps(threshold, indent=2, allow_nan=False) + "\n"
    )
    output = parents["test"].join(pd.DataFrame(test_predictions))
    output.to_csv(DEST / "test_partitions.csv")
    print(
        "fit pairs and positives",
        len(fit),
        int(target.sum()),
        "calibrated",
        threshold,
        flush=True,
    )


if __name__ == "__main__":
    run()
