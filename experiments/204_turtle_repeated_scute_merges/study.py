"""Audit and replay repeated anatomical evidence on complete turtle partitions."""

import hashlib
from collections import Counter

import numpy as np
import pandas as pd
from geometry import DEST, EXTRA, old, packed
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from sklearn.metrics import adjusted_rand_score

from experiments import visual_recaptures_eval as recapture

RULES = ["days", "photos"]
BASES = {"before": "75", "fixed_one_day": "172"}


def sided(left, right):
    side = np.full(len(left), "uncertain", dtype=object)
    side[left >= 0.65] = "left"
    side[right >= 0.65] = "right"
    return side


def relation(first, second):
    known = np.isin(first, ["left", "right"]) & np.isin(second, ["left", "right"])
    return np.where(known, np.where(first == second, "same", "opposite"), "uncertain")


def photo_evidence(panel, photos, banks, archive, meta):
    ids, vectors, pose = banks[int(panel in EXTRA)]
    keys, similarities = old.head.data_for(photos, ids, vectors, pose)
    a, b = np.triu_indices(len(keys), 1)
    first, second = keys.to_numpy()[a], keys.to_numpy()[b]
    codes = packed(first, second)
    pos = np.searchsorted(archive["keys"], codes)
    assert np.array_equal(archive["keys"][pos], codes)
    g = pd.DataFrame(archive["values"][pos], columns=old.GEOM)
    raw = (g.anchors >= 4) & (g.scutes >= 2) & (g.advantage > 0)
    # Embedding ranks are computed against all heads before selecting geometric positives.
    selected = similarities.loc[raw, ["body_margin", "miew_margin"]].reset_index(
        drop=True
    )
    near = selected.min(axis=1).to_numpy() >= -0.15
    a, b = a[raw], b[raw]
    estimates = sided(pose.left.loc[keys].to_numpy(), pose.right.loc[keys].to_numpy())
    actual = (
        meta.orientation.loc[keys].map(old.head.SIDES).fillna("uncertain").to_numpy()
    )
    names = meta.identity.loc[keys].to_numpy()
    dates = meta.date.loc[keys].to_numpy()
    judged = pd.notna(names[a]) & pd.notna(names[b])
    candidates = g.loc[raw].reset_index(drop=True)
    candidates["a"], candidates["b"] = keys.to_numpy()[a], keys.to_numpy()[b]
    candidates["same_day"] = dates[a] == dates[b]
    candidates["predicted_view"] = relation(estimates[a], estimates[b])
    candidates["true_view"] = relation(actual[a], actual[b])
    candidates["body"] = near
    candidates["body_margin"] = selected.body_margin
    candidates["miew_margin"] = selected.miew_margin
    candidates["witness"] = candidates.body & candidates.predicted_view.eq("same")
    candidates["known"] = judged
    candidates["correct"] = np.where(
        judged, (names[a] == names[b]).astype(float), np.nan
    )
    candidates["panel"] = panel
    return keys, candidates, int((g.anchors >= 4).sum())


def matching(left, right):
    a, aa = pd.factorize(left)
    b, bb = pd.factorize(right)
    graph = csr_matrix((np.ones(len(a)), (a, b)), shape=(len(aa), len(bb)))
    return int(np.sum(maximum_bipartite_matching(graph, perm_type="column") >= 0))


def fragment(base, dates, context):
    groups = base.astype(str).copy()
    if context == "original":
        return groups
    for name, members in base.groupby(base, sort=False).groups.items():
        local = dates.loc[members].astype(str)
        if context == "chronological":
            days = sorted(set(local))
            if len(days) < 4:
                continue
            rotate = local.isin(days[len(days) // 2 :])
            groups.loc[local.index[rotate]] = str(name) + "/fragment"
        elif len(members) >= 4:
            ids = sorted(
                members,
                key=lambda x: (
                    local.loc[x],
                    hashlib.sha256(f"204/{x}".encode()).digest(),
                ),
            )
            groups.loc[ids[1::2]] = str(name) + "/fragment"
    return groups


def external(group, clean, ambiguous):
    return {clean[i] for i in group if i in clean}, bool(set(group) & ambiguous)


def analyze_groups(base, candidates, clean, ambiguous, meta):
    dates, truth = meta.date.loc[base.index], meta.identity.loc[base.index]
    members = base.groupby(base, sort=False).groups
    ext = {name: external(g, clean, ambiguous) for name, g in members.items()}
    f = candidates.loc[candidates.witness, ["a", "b", "same_day", "correct"]].copy()
    f["ga"] = base.loc[f.a].to_numpy()
    f["gb"] = base.loc[f.b].to_numpy()
    f = f.loc[f.ga.ne(f.gb)].copy()
    change = f.ga > f.gb
    for i, j in [("ga", "gb"), ("a", "b")]:
        f.loc[change, [i, j]] = f.loc[change, [j, i]].to_numpy()
    all_options = []
    for (x, y), edges in f.groupby(["ga", "gb"], sort=False):
        a, b = members[x], members[y]
        first, second = dates.loc[edges.a], dates.loc[edges.b]
        a_counts, b_counts = truth.loc[a].value_counts(), truth.loc[b].value_counts()
        right = int(a_counts.mul(b_counts, fill_value=0).sum())
        nknown = int(a_counts.sum() * b_counts.sum())
        ex, xa = ext[x]
        ey, ya = ext[y]
        all_options.append(
            {
                "x": x,
                "y": y,
                "size_x": len(a),
                "size_y": len(b),
                "days_x": dates.loc[a].nunique(),
                "days_y": dates.loc[b].nunique(),
                "shared_days": len(set(dates.loc[a]) & set(dates.loc[b])),
                "edges": len(edges),
                "photo_matching": matching(edges.a, edges.b),
                "date_matching": matching(first, second),
                "cross_day": int((~edges.same_day).sum()),
                "witness_days_x": first.nunique(),
                "witness_days_y": second.nunique(),
                "known_witnesses": int(edges.correct.notna().sum()),
                "correct_witnesses": int(edges.correct.sum()),
                "added": len(a) * len(b),
                "known_added": nknown,
                "true_added": right,
                "false_added": nknown - right,
                "named_x": "|".join(sorted(ex)),
                "named_y": "|".join(sorted(ey)),
                "known_ids_x": len(a_counts),
                "known_ids_y": len(b_counts),
                "shared_known_ids": len(set(a_counts.index) & set(b_counts.index)),
                "ambiguous": xa or ya,
                "distinct_names": len(ex | ey) > 1,
            }
        )
    options = pd.DataFrame(all_options)
    if options.empty:
        return options
    rivals = Counter()
    for r in options.loc[options.photo_matching >= 2].itertuples():
        rivals[r.x] += 1
        rivals[r.y] += 1
    options["rival"] = [
        rivals[x] > 1 or rivals[y] > 1
        for x, y in zip(options.x, options.y, strict=True)
    ]
    options["photos"] = (
        (options.photo_matching >= 2)
        & ~options.rival
        & ~options.ambiguous
        & ~options.distinct_names
    )
    options["days"] = (
        options.photos & (options.date_matching >= 2) & (options.cross_day > 0)
    )
    return options


def quantify(base, truth, options, rule):
    selected = options[options[rule]] if len(options) else options
    pred = base.copy()
    for r in selected.itertuples():
        pred.loc[base == r.y] = r.x
    assert base.nunique() - pred.nunique() == len(selected)
    names = truth.dropna()
    before = adjusted_rand_score(names, base[names.index]) if len(names) else np.nan
    after = adjusted_rand_score(names, pred[names.index]) if len(names) else np.nan
    stats = {
        k: int(selected[k].sum()) if len(selected) else 0
        for k in ["added", "known_added", "true_added", "false_added", "edges"]
    }
    return pred, dict(
        before=before,
        after=after,
        delta=after - before,
        macro_delta=(after - before) / 4,
        accepted=len(selected),
        **stats,
    )


def group_coverage(base, keys, candidates, options, meta):
    rows = []
    for name, members in base.groupby(base).groups.items():
        group = set(members)
        mask = candidates.a.isin(group) ^ candidates.b.isin(group)
        w = candidates[mask & candidates.witness]
        others = (
            options[(options.x == name) | (options.y == name)]
            if len(options)
            else options
        )
        rows.append(
            {
                "group": name,
                "photos": len(group),
                "heads": len(group & set(keys)),
                "days": meta.date.loc[members].nunique(),
                "raw_external": int(mask.sum()),
                "external_witnesses": len(w),
                "witness_partners": len(others),
                "max_unique_photos": int(others.photo_matching.max())
                if len(others)
                else 0,
                "max_unique_dates": int(others.date_matching.max())
                if len(others)
                else 0,
                "accepted_days": int(others.days.sum()) if len(others) else 0,
                "accepted_photos": int(others.photos.sum()) if len(others) else 0,
            }
        )
    return rows


def main():
    meta, parents, panels = old.parents_and_rows()
    banks = [old.head.inputs(), old.transfer.banks()]
    with np.load(DEST / "geometry.npz") as data:
        archive = {"keys": data["keys"], "values": data["values"]}
    gallery = pd.read_csv(old.DEST.parent / "194_visual_recaptures/turtle_matches.csv")
    gallery = gallery[gallery.strict]
    all_edges, options_out, results, cover, groups, predictions = [], [], [], [], [], []
    for panel, photos in panels.items():
        keys, edges, reg = photo_evidence(panel, photos, banks, archive, meta)
        all_edges.append(edges)
        cover.append(
            {
                "panel": panel,
                "photos": len(photos),
                "heads": len(keys),
                "possible": len(photos) * (len(photos) - 1) // 2,
                "measured": len(keys) * (len(keys) - 1) // 2,
                "registrations": reg,
                "scutes": len(edges),
                "same_side": int(edges.predicted_view.eq("same").sum()),
                "body": int(edges.body.sum()),
                "witnesses": int(edges.witness.sum()),
            }
        )
        if panel == "fit":
            continue
        truth = meta.identity.loc[photos]
        _, clean, ambiguous, _, _ = recapture.evidence(parents[panel], gallery)
        if panel == "test":
            recapture.check_test("turtle", parents[panel])
        for column, label in BASES.items():
            original = parents[panel][column]
            for context in ["original", "chronological", "interleaved"]:
                base = fragment(original, meta.date, context)
                opts = analyze_groups(base, edges, clean, ambiguous, meta)
                common = {"panel": panel, "base": label, "context": context}
                if len(opts):
                    opts["same_original"] = [
                        (
                            original.at[base[base == x].index[0]]
                            == original.at[base[base == y].index[0]]
                        )
                        for x, y in zip(opts.x, opts.y, strict=True)
                    ]
                    options_out.append(opts.assign(**common))
                if panel == "test" and context == "original":
                    groups.extend(
                        [
                            {**r, **common}
                            for r in group_coverage(base, keys, edges, opts, meta)
                        ]
                    )
                for rule in RULES:
                    pred, stats = quantify(base, truth, opts, rule)
                    results.append(
                        dict(
                            **common,
                            rule=rule,
                            photos=len(photos),
                            known=truth.notna().sum(),
                            groups=base.nunique(),
                            introduced=base.nunique() - original.nunique(),
                            **stats,
                        )
                    )
                    if panel == "test" and context == "original":
                        predictions.append(
                            pd.DataFrame(
                                {
                                    "image_id": photos,
                                    "group": base.to_numpy(),
                                    "new": pred.to_numpy(),
                                }
                            ).assign(rule=rule, **common)
                        )
        print(
            panel,
            len(edges),
            "geometric positives",
            int(edges.witness.sum()),
            "witnesses",
            flush=True,
        )
    pd.concat(all_edges, ignore_index=True).to_csv(
        DEST / "witnesses.csv.gz", index=False
    )
    pd.concat(options_out, ignore_index=True).to_csv(
        DEST / "group_options.csv.gz", index=False
    )
    pd.DataFrame(results).to_csv(DEST / "results.csv", index=False)
    pd.DataFrame(cover).to_csv(DEST / "coverage.csv", index=False)
    pd.DataFrame(groups).to_csv(DEST / "test_group_coverage.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(
        DEST / "test_partitions.csv.gz", index=False
    )


if __name__ == "__main__":
    main()
