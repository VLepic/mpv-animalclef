"""Identity-disjoint ablation of salamander order decoding and registered spot evidence."""

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score, average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiments.hsu_reproduction.data import DATA, SALAMANDER
from experiments.metadata_order_audit.run import load
from experiments.post40.salamanders import alignment
from experiments.salamander_order.run import CSV as BASE
from experiments.salamander_order.run import decode, similarity

OUT = Path(__file__).resolve().parent
VISUAL = [
    "global_score",
    "same_view",
    "top_pair",
    "side_pair",
    "registered",
    "dice",
    "iou",
    "sift",
]
FEATURES = VISUAL + ["same_day"]
ROLES = ["fit", "tune", "eval"]


@dataclass
class Sequence:
    q: np.ndarray
    refs: np.ndarray
    states: np.ndarray


def episodes(rows):
    result = {}
    blocks = []
    for index, start in enumerate(range(1, int(rows.number.max()) + 1, 36)):
        # Rotate blocks across roles so that each role sees early and late identities.
        role = ROLES[(index % 3 + index // 3) % 3]
        states = np.arange(start, min(start + 36, rows.number.max() + 1))
        subset = rows[rows.number.isin(states)]
        blocks.append((role, states, subset))
    for ri, role in enumerate(ROLES):
        for seed in range(4 if role != "eval" else 6):
            for scenario in ("legacy", "multiple_known"):
                for index, (tag, states, subset) in enumerate(blocks):
                    if tag != role:
                        continue
                    rng = np.random.default_rng([48, ri, seed, index])
                    refs = []
                    query = []
                    sorted_query = []
                    for _, group in subset.groupby("number"):
                        ix = group.index.to_numpy()
                        if rng.random() < 0.18:
                            q, r = ix, []
                        elif len(ix) > 1 or rng.random() < 0.35:
                            count = (
                                max(1, len(ix) // 2)
                                if scenario == "multiple_known"
                                else 1
                            )
                            q = np.sort(rng.choice(ix, count, replace=False))
                            r = np.setdiff1d(ix, q)
                        else:
                            q, r = [], ix
                        query.extend(q)
                        refs.extend(r)
                        sorted_query.extend(sorted(q, key=lambda i: rows.path.iat[i]))
                    for order, q in (("original", query), ("filename", sorted_query)):
                        result.setdefault((role, seed, scenario, order), []).append(
                            Sequence(np.array(q, int), np.array(refs, int), states)
                        )
    mapping = {
        int(identity): role
        for role, _, sub in blocks
        for identity in sub.number.unique()
    }
    return result, mapping


def keys(a, b):
    return list(zip(np.minimum(a, b).tolist(), np.maximum(a, b).tolist()))


def boundary(seq):
    return keys(seq.q[:-1], seq.q[1:])


def visual_features(rows, sim, needed, path=OUT / "pair_features.csv"):
    frame = (
        pd.read_csv(path)
        if path.exists()
        else pd.DataFrame(columns=["i", "j", *FEATURES])
    )
    missing = sorted(needed - set(zip(frame.i, frame.j)))
    ids = rows.image_id.to_numpy()
    view = rows.orientation.fillna("").to_numpy()
    days = rows.date.fillna("").to_numpy()
    records = []
    for i, j in missing:
        top = view[i] == view[j] == "top"
        side = view[i] == view[j] and view[i] in ("left", "right")
        dice, iou, n = -1, 0, 0
        if top or side:
            (dice, iou, _, _), n = alignment(int(ids[i]), int(ids[j]))
        records.append(
            [
                i,
                j,
                sim[i, j],
                int(view[i] == view[j] and view[i] != ""),
                int(top),
                int(side),
                int(dice >= 0),
                max(dice, 0),
                iou,
                np.log1p(n),
                int(days[i] == days[j] and days[i] != ""),
            ]
        )
    if records:
        added = pd.DataFrame(records, columns=frame.columns)
        frame = added if frame.empty else pd.concat([frame, added], ignore_index=True)
        frame.to_csv(path, index=False)
    return frame.set_index(["i", "j"]).sort_index()


def retrieval_pairs(indices, sim):
    matrix = sim[np.ix_(indices, indices)].copy()
    np.fill_diagonal(matrix, -np.inf)
    order = np.argsort(-matrix, axis=1, kind="stable")[:, :12]
    return sorted(set(keys(np.repeat(indices, order.shape[1]), indices[order.ravel()])))


def score_partition(y, p):
    same = y[:-1] == y[1:]
    link = p[:-1] == p[1:]
    return int((same & ~link).sum()), int((~same & link).sum())


def main():
    cv2.setNumThreads(1)
    cv2.setRNGSeed(48)
    rows = (
        pd.read_csv(DATA / "metadata.csv")
        .loc[lambda x: x.dataset.eq(SALAMANDER)]
        .sort_values("image_id")
        .reset_index(drop=True)
    )
    rows["number"] = (
        rows.identity.str.extract(r"_(\d+)$", expand=False).fillna("-1").astype(int)
    )
    numbers = rows.number.to_numpy()
    train = rows.index[rows.split.eq("train")].to_numpy()
    test = rows.index[rows.split.eq("test")].to_numpy()
    sim = similarity(rows)
    eps, partition = episodes(rows)
    rows.loc[train, ["image_id", "number"]].assign(
        role=rows.loc[train, "number"].map(partition)
    ).to_csv(OUT / "split.csv", index=False)

    def unique_pairs(role):
        return sorted(
            {
                pair
                for k, seqs in eps.items()
                if k[0] == role
                for seq in seqs
                for pair in boundary(seq)
            }
        )

    fit_pairs = unique_pairs("fit")
    eval_idx = np.array([i for i in train if partition[numbers[i]] == "eval"])
    unordered = retrieval_pairs(eval_idx, sim)
    target = Sequence(test, train, np.arange(1, numbers.max() + 2))
    full_sequences = {}
    for _, seed, scenario, order in (k for k in eps if k[0] == "eval" and k[1] < 4):
        chunks = sorted(
            (seq for role in ROLES for seq in eps[role, seed, scenario, order]),
            key=lambda seq: seq.states[0],
        )
        full_sequences[seed, scenario, order] = Sequence(
            np.concatenate([seq.q for seq in chunks]),
            np.concatenate([seq.refs for seq in chunks]),
            target.states,
        )
    needed = set(unordered + boundary(target))
    for seq in full_sequences.values():
        needed.update(boundary(seq))
    for role in ROLES:
        needed.update(unique_pairs(role))
    print(f"{len(needed)} unique image pairs", flush=True)
    features = visual_features(rows, sim, needed)

    def truth(pairs):
        a, b = np.array(pairs).T
        return numbers[a] == numbers[b]

    yfit = truth(fit_pairs)

    def fit(cols):
        model = make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=1000))
        return model.fit(features.loc[fit_pairs, cols], yfit)

    model = fit(FEATURES)
    prior = np.log(yfit.mean() / (1 - yfit.mean()))
    features["llr"] = np.clip(
        model.decision_function(features[FEATURES]) - prior, -7, 7
    )

    context = ["global_score", "same_view", "top_pair", "side_pair", "same_day"]
    features["without_geometry"] = np.clip(
        fit(context).decision_function(features[context]) - prior, -7, 7
    )

    def evidence(seq, column="llr"):
        return features.loc[boundary(seq), column].to_numpy()

    def bench(role, variant, penalty, weight, column="llr"):
        result = []
        for (name, seed, scenario, order), seqs in eps.items():
            if name != role:
                continue
            gold = []
            groups = []
            split = merge = 0
            for seq in seqs:
                pair = weight * evidence(seq, column) if weight else None
                pred = decode(
                    rows,
                    sim,
                    seq.refs,
                    seq.q,
                    seq.states,
                    known_penalty=penalty,
                    pair_evidence=pair,
                )
                y = numbers[seq.q]
                s, m = score_partition(y, pred)
                split += s
                merge += m
                gold.extend(y)
                groups.extend(pred)
            result.append(
                {
                    "role": role,
                    "variant": variant,
                    "penalty": penalty,
                    "weight": weight,
                    "seed": seed,
                    "scenario": scenario,
                    "order": order,
                    "n": len(gold),
                    "ari": adjusted_rand_score(gold, groups),
                    "false_splits": split,
                    "false_merges": merge,
                }
            )
        return pd.DataFrame(result)

    grid = {
        "baseline": [(4.2, 0)],
        "length": [(p, 0) for p in (1.0, 2.0, 3.0)],
        "spots": [(4.2, w) for w in (0.5, 1.0, 2.0)],
        "both": [(p, w) for p in (1.0, 2.0, 3.0) for w in (0.5, 1.0, 2.0)],
    }
    tuning = pd.concat(
        [
            bench("tune", name, p, w)
            for name, options in grid.items()
            for p, w in options
        ],
        ignore_index=True,
    )
    tuning.to_csv(OUT / "tuning.csv", index=False)
    choices = {}
    for name in grid:
        ranking = (
            tuning[tuning.variant == name].groupby(["penalty", "weight"]).ari.mean()
        )
        choices[name] = tuple(map(float, ranking.idxmax()))
    chosen = max(
        choices,
        key=lambda name: tuning[
            (tuning.variant == name)
            & (tuning.penalty == choices[name][0])
            & (tuning.weight == choices[name][1])
        ].ari.mean(),
    )
    print("Selected on tuning:", chosen, choices, flush=True)
    evals = pd.concat(
        [bench("eval", name, *pw) for name, pw in choices.items()], ignore_index=True
    )
    # Diagnostic ablation, matched weights and penalty; excluded from model selection.
    ablation = bench(
        "eval", "both_no_geometry", *choices["both"], column="without_geometry"
    )
    evals = pd.concat([evals, ablation], ignore_index=True)
    evals.to_csv(OUT / "evaluation.csv", index=False)

    def means(df):
        return (
            df.groupby("variant")[["ari", "false_splits", "false_merges"]]
            .mean()
            .round(6)
        )

    print(means(evals))
    img = fit(VISUAL)
    yu = truth(unordered)
    u = features.loc[unordered]
    report = {
        "choices": choices,
        "chosen": chosen,
        "identity_counts": pd.Series(partition).value_counts().to_dict(),
        "fit_unique_pairs": len(yfit),
        "fit_positive_pairs": int(yfit.sum()),
        "unordered_pairs": len(yu),
        "unordered_positive": int(yu.sum()),
        "unordered_ap_global": float(average_precision_score(yu, u.global_score)),
        "unordered_ap_visual_model": float(
            average_precision_score(yu, img.decision_function(u[VISUAL]))
        ),
        "evaluation": means(evals).to_dict("index"),
    }
    # The inherited MiewID was tuned on the archived gallery. Report its overlap.

    gallery_ids, _ = load("gallery", "miew_ft")
    in_gallery = rows.loc[rows.image_id.isin(gallery_ids), "number"].unique()
    report["eval_identities_in_encoder_gallery"] = int(
        np.isin(np.unique(numbers[eval_idx]), in_gallery).sum()
    )
    report["geometry_available_fit_pairs"] = int(
        features.loc[fit_pairs, "registered"].sum()
    )
    report["geometry_available_test_neighbors"] = int(
        features.loc[boundary(target), "registered"].sum()
    )
    full_results = []
    for (seed, scenario, order), seq in full_sequences.items():
        keep = np.isin(seq.q, eval_idx)
        novel = keep & ~np.isin(numbers[seq.q], in_gallery)
        for name in ("baseline", chosen):
            pen, w = choices[name]
            pred = decode(
                rows,
                sim,
                seq.refs,
                seq.q,
                seq.states,
                known_penalty=pen,
                pair_evidence=w * evidence(seq) if w else None,
            )
            full_results.append(
                {
                    "seed": seed,
                    "scenario": scenario,
                    "order": order,
                    "variant": name,
                    "queries": int(keep.sum()),
                    "ari": adjusted_rand_score(numbers[seq.q][keep], pred[keep]),
                    "novel_queries": int(novel.sum()),
                    "novel_ari": adjusted_rand_score(
                        numbers[seq.q][novel], pred[novel]
                    ),
                }
            )
    continuous = pd.DataFrame(full_results)
    continuous.to_csv(OUT / "full_sequence.csv", index=False)
    report["full_sequence"] = (
        continuous.groupby("variant")[["ari", "novel_ari"]].mean().to_dict("index")
    )
    full = decode(rows, sim, train, test, target.states)
    base = pd.read_csv(BASE)
    assert np.array_equal(
        base.set_index("image_id")
        .loc[rows.image_id.iloc[test], "cluster"]
        .str.rsplit("_", n=1)
        .str[-1]
        .astype(int),
        full,
    )
    penalty, weight = choices[chosen]
    new = decode(
        rows,
        sim,
        train,
        test,
        target.states,
        known_penalty=penalty,
        pair_evidence=weight * evidence(target) if weight else None,
    )
    same = full[:, None] == full
    after = new[:, None] == new
    report.update(
        base_groups=len(set(full)),
        new_groups=len(set(new)),
        added_pairs=int(np.triu(~same & after, 1).sum()),
        removed_pairs=int(np.triu(same & ~after, 1).sum()),
        changed_boundaries=int(np.sum((np.diff(full) == 0) != (np.diff(new) == 0))),
    )
    if chosen != "baseline" and (report["added_pairs"] or report["removed_pairs"]):
        ids = rows.image_id.iloc[test]
        key = base.image_id.isin(ids)
        result = base.copy()
        result.loc[key, "cluster"] = result.image_id[key].map(
            pd.Series([f"cluster_{SALAMANDER}_order_{v}" for v in new], index=ids)
        )
        assert (
            result.image_id.equals(pd.read_csv(DATA / "sample_submission.csv").image_id)
            and result.notna().all().all()
            and base[~key].equals(result[~key])
        )
        result.to_csv(OUT / "submission_salamander_boundary.csv", index=False)
        assert result.equals(pd.read_csv(OUT / "submission_salamander_boundary.csv"))
    (OUT / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
