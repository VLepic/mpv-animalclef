"""Measure group-level incremental evidence; training and locked evaluation are separate."""

import json
from itertools import product

import numpy as np
import pandas as pd
from measure import DEST, NAMES, STAGES, panels
from sklearn.metrics import adjusted_rand_score

from experiments.graphs import META, OUT

KEY = ["a", "b", "c"]
RULES = ("two_edges", "three_edges", "cycle2", "cycle4", "cycle6")
CYCLE = RULES[2:]
P_COL = ["panel", "stage", "rule", "ga", "gb", "a", "b", "known", "correct", "identity"]
G_COL = [
    "panel",
    "stage",
    "rule",
    "ga",
    "gb",
    "left_size",
    "right_size",
    "coverage",
    "triangles",
    "error",
    "accepted",
]
TRAIN = [k for k in NAMES if k.startswith("train")]
CAL = [k for k in NAMES if k.startswith("cal")]
HELD = ["mixed", "full_capped", "unseen", "new_a", "new_b"]


def measurements(prefix=""):
    measured = pd.read_csv(DEST / f"{prefix}measurements.csv.gz")
    data = pd.read_csv(DEST / f"{prefix}shortlist.csv.gz").merge(
        measured, on=KEY, validate="many_to_one"
    )
    assert not measured.duplicated(KEY).any()
    true = np.stack(
        [META.identity.reindex(measured[k]).to_numpy() for k in KEY], axis=1
    )
    known = pd.notna(true).all(axis=1)
    equal = np.zeros(len(measured), dtype=bool)
    equal[known] = (true[known, 0] == true[known, 1]) & (
        true[known, 0] == true[known, 2]
    )
    measured["truth"] = np.select(
        [~known, equal], ["unknown", "same"], default="different"
    )
    for num in (2, 3):
        measured[f"{('two', 'three')[num - 2]}_edges"] = measured.valid_edges.ge(num)
    for cut in (2, 4, 6):
        measured[f"cycle{cut}"] = measured.projection.le(cut) & measured.cycle.le(cut)
    return data.merge(measured[[*KEY, "truth", *RULES]], on=KEY, validate="many_to_one")


def triangle_accuracy(data):
    families = {
        "train": TRAIN,
        "cal": CAL,
        "held": HELD,
        "complete_panels": HELD[:2],
        "mixed_with_test": HELD[-2:],
        "test": ["test"],
    }
    result = []
    for role, panels_ in families.items():
        sub = data[data.panel.isin(panels_)].drop_duplicates(KEY)
        for tri_truth, rows in sub.groupby("truth"):
            for rule in RULES:
                result.append(
                    {
                        "population": role,
                        "truth": tri_truth,
                        "rule": rule,
                        "all": len(rows),
                        "passing": int(rows[rule].sum()),
                        "central_two": int(rows.central_tracks.ge(2).sum()),
                        "spread12": int(rows.spread.ge(12).sum()),
                        "heldout_fits": int(rows.projection.notna().sum()),
                    }
                )
    return pd.DataFrame(result)


def apply(name, stage, rule, frame, measure):
    truth = META.identity.loc[frame.index]
    # Matching and selection below use no known names. Truth is accessed only for metrics.
    groups = frame.groupby(frame).groups
    proposals = {}
    for t in measure.loc[measure[rule]].itertuples():
        indices = (t.a, t.b, t.c)
        labels = tuple(frame[k] for k in indices)
        l, r = sorted(set(labels))
        assert len(set(labels)) == 2
        proposal = proposals.setdefault((l, r), [set(), set(), 0, np.inf])
        for k, g in zip(indices, labels, strict=True):
            proposal[int(g == r)].add(k)
        proposal[2] += 1
        if rule in CYCLE:
            proposal[3] = min(proposal[3], max(t.cycle, t.projection))
    scores = {}
    for (l, r), (left, right, n, error) in proposals.items():
        frac = min(len(left) / len(groups[l]), len(right) / len(groups[r]))
        if frac >= 0.5:
            scores[l, r] = (frac, n, -error)
    best = {}
    for (l, r), rank in scores.items():
        best.setdefault(l, []).append((rank, r))
        best.setdefault(r, []).append((rank, l))
    unique = {}
    for g, choices in best.items():
        choices.sort(reverse=True)
        if len(choices) == 1 or choices[0][0] != choices[1][0]:
            unique[g] = choices[0][1]
    result = frame.copy()
    grp = []
    pairs = []
    for (l, r), (left, right, n, error) in proposals.items():
        accepted = unique.get(l) == r and unique.get(r) == l
        frac = min(len(left) / len(groups[l]), len(right) / len(groups[r]))
        grp.append(
            (
                name,
                stage,
                rule,
                l,
                r,
                len(groups[l]),
                len(groups[r]),
                frac,
                n,
                error if np.isfinite(error) else np.nan,
                accepted,
            )
        )
        if not accepted:
            continue
        result.loc[groups[r]] = l
        for a, b in product(groups[l], groups[r]):
            a, b = sorted((a, b))
            known = pd.notna(truth[a]) and pd.notna(truth[b])
            same = (truth[a] == truth[b]) if known else None
            pairs.append(
                (name, stage, rule, l, r, a, b, known, same, truth[a] if same else "")
            )
    assert len({(p[5], p[6]) for p in pairs}) == len(pairs)
    keep = truth.notna()
    y = truth[keep]
    ari = (
        [adjusted_rand_score(y, v.loc[y.index]) for v in (frame, result)]
        if len(y)
        else [np.nan] * 2
    )
    delta = ari[1] - ari[0]
    changes = sum(len(g) * (len(g) - 1) // 2 for _, g in result.groupby(result)) - sum(
        len(g) * (len(g) - 1) // 2 for g in groups.values()
    )
    assert changes == len(pairs)
    row = {
        "panel": name,
        "stage": stage,
        "rule": rule,
        "proposals": len(grp),
        "merges": sum(g[-1] for g in grp),
        "added": len(pairs),
        "known": sum(p[-3] for p in pairs),
        "correct": sum(bool(p[-2]) for p in pairs),
        "wrong": sum(p[-3] and not p[-2] for p in pairs),
        "labelled": len(y),
        "ari_base": ari[0],
        "ari": ari[1],
        "delta": delta,
    }
    return row, grp, pairs, result


def pair_summary(pairs, which, stage, rule):
    f = pairs[pairs.panel.isin(which) & pairs.stage.eq(stage) & pairs.rule.eq(rule)]
    f = f.drop_duplicates(["a", "b"])
    known = f[f.known.eq(True)]
    good = known[known.correct.eq(True)]
    return {
        "pairs": len(f),
        "known": len(known),
        "correct": len(good),
        "wrong": len(known) - len(good),
        "animals": good.identity.nunique(),
    }


def compare_previous(pairs):
    seen = pairs[pairs.panel.eq("test")][["stage", "rule", "a", "b"]].copy()
    before = pd.read_csv(
        OUT / "185_lynx_verified_small_merges/test_predictions.csv"
    ).set_index("image_id")
    local = pd.read_csv(OUT / "114_lynx_registered_fur/test_predictions.csv").set_index(
        "image_id"
    )
    witnesses = pd.read_csv(
        OUT / "117_lynx_two_geometric_matches/test_predictions.csv"
    ).set_index("image_id")
    for label, series in [
        ("same84", before.parent84),
        ("same135", before.parent135),
        ("same189", before.main),
        ("same114_geometry", local.parent_geometry),
        ("same114_texture", local.parent_heldout),
        ("same117_independent", witnesses.independent),
    ]:
        seen[label] = series.loc[seen.a].to_numpy() == series.loc[seen.b].to_numpy()
    seen.to_csv(DEST / "previous_test_relations.csv", index=False)


def main():
    bases = panels()
    data = measurements()
    within = measurements("within_")
    triangle_accuracy(data).to_csv(DEST / "candidate_triplet_accuracy.csv", index=False)
    triangle_accuracy(within).to_csv(DEST / "within_triplet_accuracy.csv", index=False)
    all_truth = {
        name: set(META.identity.loc[base.index].dropna())
        for name, base in bases.items()
    }
    train_animals = set.union(*(all_truth[k] for k in TRAIN))
    cal_animals = set.union(*(all_truth[k] for k in CAL))
    assert train_animals.isdisjoint(cal_animals)
    overlap = []
    for name in NAMES:
        overlap.append(
            {
                "panel": name,
                "photos": len(bases[name]),
                "known_animals": len(all_truth[name]),
                "overlap_train": len(all_truth[name] & train_animals),
                "overlap_cal": len(all_truth[name] & cal_animals),
                "competition_photos": int(
                    META.identity.loc[bases[name].index].isna().sum()
                ),
            }
        )
        if name in HELD:
            assert not (all_truth[name] & train_animals) and not (
                all_truth[name] & cal_animals
            )
    pd.DataFrame(overlap).to_csv(DEST / "populations.csv", index=False)
    summary = []
    group_rows = []
    pair_rows = []
    preds = {}
    for name, stage in product(NAMES, STAGES):
        rows = data[data.panel.eq(name) & data.stage.eq(stage)]
        frame = bases[name][stage]
        for rule in RULES:
            result, g, p, pred = apply(name, stage, rule, frame, rows)
            summary.append(result)
            group_rows += g
            pair_rows += p
            preds[name, stage, rule] = pred
    sums = pd.DataFrame(summary)
    assert len(sums) == len(NAMES) * len(STAGES) * len(RULES)
    pairs = pd.DataFrame(pair_rows, columns=P_COL)
    grp = pd.DataFrame(group_rows, columns=G_COL)
    pairs.to_csv(DEST / "new_pairs.csv.gz", index=False)
    compare_previous(pairs)
    grp.to_csv(DEST / "groups.csv.gz", index=False)
    calibration = []
    for rule in CYCLE:
        for stage in STAGES:
            stats = pair_summary(pairs, TRAIN, stage, rule)
            delta = sums[
                sums.panel.isin(TRAIN) & sums.stage.eq(stage) & sums.rule.eq(rule)
            ].delta.min()
            passed = (
                stats["correct"] >= 0.95 * max(1, stats["known"])
                and stats["animals"] >= 2
                and delta >= -1e-12
            )
            calibration.append(
                dict(
                    rule=rule,
                    stage=stage,
                    minimum_delta=delta,
                    eligible=passed,
                    **stats,
                )
            )
    criteria = pd.DataFrame(calibration)
    criteria.to_csv(DEST / "training_choice.csv", index=False)
    possible = [r for r, g in criteria.groupby("rule") if g.eligible.all()]

    def key(rule):
        f = pairs[pairs.panel.isin(TRAIN) & pairs.rule.eq(rule)].drop_duplicates(
            ["a", "b"]
        )
        return (f.correct.eq(True).sum(), -f.correct.eq(False).sum(), -int(rule[-1]))

    active = max(possible, key=key) if possible else "parent"
    locked = []
    for name in NAMES:
        for stage in STAGES:
            frame = bases[name][stage]
            sub = sums[sums.panel.eq(name) & sums.stage.eq(stage)]
            if active == "parent":
                locked_row = sub.iloc[0].copy()
                for col in [
                    "proposals",
                    "merges",
                    "added",
                    "known",
                    "correct",
                    "wrong",
                ]:
                    locked_row[col] = 0
                locked_row["ari"] = locked_row["ari_base"]
                locked_row["delta"] = 0.0 if locked_row["labelled"] else np.nan
                prediction = frame
            else:
                locked_row = sub[sub.rule.eq(active)].iloc[0].copy()
                prediction = preds[name, stage, active]
            locked_row["rule"] = "locked"
            locked.append(locked_row)
            if name == "test":
                pd.DataFrame(
                    {
                        "base": frame,
                        "locked": prediction,
                        **{r: preds[name, stage, r] for r in CYCLE},
                    }
                ).to_csv(DEST / f"test_{stage}.csv")
    sums = pd.concat([sums, pd.DataFrame(locked)], ignore_index=True)
    sums.to_csv(DEST / "evaluation.csv", index=False)
    agg = []
    for role, panels_ in [
        ("train", TRAIN),
        ("cal", CAL),
        ("held", HELD),
        ("test", ["test"]),
    ]:
        for stage in STAGES:
            for rule in RULES:
                agg.append(
                    dict(
                        population=role,
                        stage=stage,
                        rule=rule,
                        **pair_summary(pairs, panels_, stage, rule),
                    )
                )
    pd.DataFrame(agg).to_csv(DEST / "unique_pair_evaluation.csv", index=False)
    final = []
    for stage in STAGES:
        ss = sums[
            sums.panel.isin(HELD) & sums.stage.eq(stage) & sums.rule.eq("locked")
        ].set_index("panel")
        attr = (
            pair_summary(pairs, HELD, stage, active)
            if active != "parent"
            else {"known": 0, "pairs": 0, "correct": 0, "wrong": 0, "animals": 0}
        )
        changed = sums[
            sums.panel.eq("test") & sums.stage.eq(stage) & sums.rule.eq("locked")
        ].added.item()
        candidate = bool(
            changed
            and all(ss.loc[n, "delta"] > 0 for n in HELD[:2])
            and ss.delta.min() >= -1e-12
            and attr["correct"] >= 0.95 * max(1, attr["known"])
            and attr["animals"] >= 3
        )
        final.append(
            dict(
                stage=stage,
                trained_tolerance=active,
                new_test_pairs=int(changed),
                qualified_before_historical_dedup=candidate,
                **attr,
            )
        )
    (DEST / "decision.json").write_text(json.dumps(final, indent=2) + "\n")
    print(json.dumps(final))
    print(criteria.to_string(index=False))
    print(pd.DataFrame(agg).query("population=='held'").to_string(index=False))


if __name__ == "__main__":
    main()
