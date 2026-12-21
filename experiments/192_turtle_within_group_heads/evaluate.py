"""Calibrate only on held-out development identities and replay each population."""

import json
from itertools import combinations, product

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score
from study import DEST, METHODS, local

CUTOFFS = [0, 0.5, 1, 1.5, 2, 3, 4, 6]


def photos(s):
    return list(map(int, str(s).split()))


def characterize():
    meta, _, _ = local.parents_and_rows()
    p = pd.read_csv(
        DEST / "proposals.csv.gz", dtype={"group": str, "base": str}
    ).fillna({"shape": ""})
    g = pd.read_csv(DEST / "geometry.csv.gz")
    edges = {
        tuple(v)
        for v in g.query("anchors>=4 and scutes>=2 and advantage>0")[
            ["a", "b"]
        ].to_numpy()
    }
    rows = []
    for r in p.itertuples(index=False):
        x, y = photos(r.left), photos(r.right)
        cross = [tuple(sorted((i, j))) for i, j in product(x, y)]
        known = [
            (meta.identity[i], meta.identity[j])
            for i, j in cross
            if pd.notna(meta.identity[i]) and pd.notna(meta.identity[j])
        ]
        correct = sum(i != j for i, j in known)
        one = meta.identity.loc[x].dropna()
        two = meta.identity.loc[y].dropna()
        whole = len(known) == len(cross)
        exact = (
            whole
            and one.nunique() == 1
            and two.nunique() == 1
            and one.iloc[0] != two.iloc[0]
        )
        dates_a = set(meta.date.loc[x])
        dates_b = set(meta.date.loc[y])
        a, b = sorted([len(x), len(y)])
        n1 = n2 = n3 = None
        if r.method == "guarded":
            n1 = len(set(combinations(sorted(x), 2)) & edges)
            n2 = len(set(combinations(sorted(y), 2)) & edges)
            n3 = len(set(cross) & edges)
        row = dict(
            **r._asdict(),
            removed=len(cross),
            known=len(known),
            correct=correct,
            harmed=len(known) - correct,
            exact=exact,
            identity_pair="|".join(sorted((one.iloc[0], two.iloc[0]))) if exact else "",
            cut_shape=f"{a}+{b}",
            days_a=len(dates_a),
            days_b=len(dates_b),
            shared_days=len(dates_a & dates_b),
            geom_a=n1,
            geom_b=n2,
            geom_across=n3,
        )
        row["pass_gate"] = r.method != "guarded" or n3 == 0
        rows.append(row)
        if r.method == "guarded":
            rows.append(
                dict(row, method="two_scutes", pass_gate=n3 == 0 and n1 > 0 and n2 > 0)
            )
    all_cuts = pd.DataFrame(rows)
    all_cuts.to_csv(DEST / "candidate_cuts.csv.gz", index=False)
    return all_cuts[all_cuts.pass_gate]


def calibrate(cases, all_cuts):
    dev = all_cuts[all_cuts.panel == "cal"]
    population = cases[cases.panel == "cal"]
    total_pure = (population.kind == "pure").sum()
    values = {}
    rows = []
    for method in METHODS:
        valid = []
        for cut in CUTOFFS:
            accepted = dev[(dev.method == method) & (dev.score >= cut)]
            synthetic = accepted[accepted.base == "local"]
            natural = accepted[accepted.base != "local"]
            removed = synthetic.known.sum()
            good = synthetic.correct.sum()
            pure = (synthetic.kind == "pure").sum()
            exact = synthetic[synthetic.exact].identity_pair.nunique()
            damaged = natural.harmed.sum()
            ok = (
                removed > 0
                and good >= 0.95 * removed
                and exact >= 5
                and pure <= 0.01 * total_pure
                and damaged == 0
            )
            if ok:
                valid.append(cut)
            rows.append(
                {
                    "method": method,
                    "cut": cut,
                    "local_mixed_exact_pairs": exact,
                    "known": removed,
                    "correct": good,
                    "pure_cut": pure,
                    "pure_controls": total_pure,
                    "natural_harmed": damaged,
                    "natural_correct": natural.correct.sum(),
                    "qualified": ok,
                }
            )
        values[method] = valid[0] if valid else None
    pd.DataFrame(rows).to_csv(DEST / "calibration.csv", index=False)
    (DEST / "thresholds.json").write_text(json.dumps(values, indent=2) + "\n")
    return values


def run():
    meta, parents, _ = local.parents_and_rows()
    cases = pd.read_csv(DEST / "populations.csv.gz", dtype={"base": str, "group": str})
    cuts = characterize()
    limits = calibrate(cases, cuts)
    stats = []
    challenge = []
    links = []
    details = []
    leave = []
    out = {}
    for panel, frame in parents.items():
        truth = meta.identity.loc[frame.index].dropna()
        pan = cuts[cuts.panel == panel]
        population = cases[cases.panel == panel]
        for method in METHODS:
            for branch, threshold in [
                ("calibrated", limits[method]),
                ("fixed_zero", 0),
            ]:
                accept = pan[
                    (pan.method == method)
                    & (pan.score >= (threshold if threshold is not None else np.inf))
                ]
                tag = {"panel": panel, "method": method, "selection": branch}
                for shape in ["any", "2+2", "2+3", "3+3", "2+4"]:
                    sc = population[population.base == "local"]
                    z = accept[accept.base == "local"]
                    if shape != "any":
                        sc = sc[sc["shape"] == shape]
                        z = z[z["shape"] == shape]
                    if len(sc):
                        challenge.append(
                            dict(
                                **tag,
                                shape=shape,
                                mixed_cases=(sc.kind == "mixed").sum(),
                                pure_cases=(sc.kind == "pure").sum(),
                                mixed_cut=(z.kind == "mixed").sum(),
                                pure_cut=(z.kind == "pure").sum(),
                                exact=z.exact.sum(),
                                correct=z.correct.sum(),
                                harmed=z.harmed.sum(),
                                identity_pairs=z[z.exact].identity_pair.nunique(),
                                exact_two_multiday=(
                                    z.exact & (z.days_a >= 2) & (z.days_b >= 2)
                                ).sum(),
                            )
                        )
                for col, base in [("before", "75"), ("fixed_one_day", "172")]:
                    parent = frame[col]
                    pred = parent.copy()
                    natural = accept[accept.base == base]
                    allgroups = population[population.base == base]
                    usable = allgroups[allgroups.usable]
                    removed = []
                    for row in natural.itertuples():
                        x, y = photos(row.left), photos(row.right)
                        assert parent.loc[x + y].nunique() == 1
                        pred.loc[y] = "cut_192_" + str(pred.at[x[0]])
                        for i, j in product(x, y):
                            a, b = sorted((i, j))
                            ta = meta.identity[a]
                            tb = meta.identity[b]
                            known = pd.notna(ta) and pd.notna(tb)
                            removed.append(
                                dict(
                                    **tag,
                                    base=base,
                                    group=row.group,
                                    a=a,
                                    b=b,
                                    known=known,
                                    correct=bool(ta != tb) if known else None,
                                    cut_shape=row.cut_shape,
                                )
                            )
                        details.append(
                            dict(
                                **tag,
                                base=base,
                                group=row.group,
                                left=row.left,
                                right=row.right,
                                score=row.score,
                                cut_shape=row.cut_shape,
                                correct=row.correct,
                                known=row.known,
                                harmed=row.harmed,
                                exact=row.exact,
                                identity_pair=row.identity_pair,
                                days_a=row.days_a,
                                days_b=row.days_b,
                                shared_days=row.shared_days,
                                geom_a=row.geom_a,
                                geom_b=row.geom_b,
                                geom_across=row.geom_across,
                            )
                        )
                    assert pred.nunique() == parent.nunique() + len(natural)
                    before = (
                        adjusted_rand_score(truth, parent.loc[truth.index])
                        if len(truth)
                        else np.nan
                    )
                    ari = (
                        adjusted_rand_score(truth, pred.loc[truth.index])
                        if len(truth)
                        else np.nan
                    )
                    cuts_in_known = natural.known.sum()
                    stats.append(
                        dict(
                            **tag,
                            base=base,
                            pictures=len(parent),
                            known_pictures=len(truth),
                            groups=len(parent.unique()),
                            size_4_12=allgroups.n.between(4, 12).sum(),
                            full_heads=len(usable),
                            known_mixed=(
                                (usable.known == usable.n) & (usable.animals >= 2)
                            ).sum(),
                            known_both_repeated=(
                                (usable.known == usable.n) & usable.both_repeated
                            ).sum(),
                            known_exact_shape=(
                                (usable.known == usable.n) & usable.pure_shape
                            ).sum(),
                            cuts=len(natural),
                            removed=len(removed),
                            known=cuts_in_known,
                            correct=natural.correct.sum(),
                            harmed=natural.harmed.sum(),
                            exact=natural.exact.sum(),
                            base_ari=before,
                            ari=ari,
                            macro=(ari - before) / 4,
                        )
                    )
                    links.extend(removed)
                    if panel == "test":
                        out[f"{base}_{method}_{branch}"] = pred
                    if len(truth) and cuts_in_known and method == "guarded":
                        for name in truth.unique():
                            t = truth[truth != name]
                            difference = (
                                adjusted_rand_score(t, pred.loc[t.index])
                                - adjusted_rand_score(t, parent.loc[t.index])
                            ) / 4
                            leave.append(
                                dict(**tag, base=base, omitted=name, macro=difference)
                            )
    for file, rows in [
        ("evaluation.csv", stats),
        ("local_transfer.csv", challenge),
        ("removed_pairs.csv.gz", links),
        ("applied_cuts.csv", details),
        ("leave_one_out.csv", leave),
    ]:
        cols = (
            ["panel", "method", "selection", "base", "omitted", "macro"]
            if file == "leave_one_out.csv"
            else None
        )
        pd.DataFrame(rows, columns=cols).to_csv(DEST / file, index=False)
    parents["test"].join(pd.DataFrame(out)).to_csv(DEST / "test_partitions.csv")
    print("thresholds", limits, flush=True)


if __name__ == "__main__":
    run()
