"""Decode contiguous blocks with visual, collection-date and numeric-order evidence."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from experiments.hsu_reproduction.data import DATA, ROOT, SALAMANDER
from experiments.metadata_order_audit.run import load

OUT = Path(__file__).resolve().parent
BASE = (
    ROOT
    / "experiments/post40/turtles/competition_hardnet2/submission_turtle_hardnet_second.csv"
)
CSV = OUT / "submission_salamander_metadata_order_v2.csv"


def similarity(rows, extra_embeddings=None):
    folder = ROOT / "outputs/baseline/cache/8bb81e21d7dd781741f8"
    ix = pd.Index(pd.read_csv(folder / "rows.csv").image_id).get_indexer(rows.image_id)
    assert min(ix) >= 0
    mega = np.load(folder / "embeddings.npy", mmap_mode="r")[ix]
    mega /= np.linalg.norm(mega, axis=1, keepdims=True)
    score = np.clip((mega @ mega.T - 0.57) * 12, -4, 5)
    archives = [load(role, "miew_ft") for role in ("gallery", "holdout", "test")]
    if extra_embeddings is not None:
        archives.append(extra_embeddings)
    ids = np.concatenate([a for a, _ in archives])
    loc = pd.Index(rows.image_id).get_indexer(ids)
    assert min(loc) >= 0 and len(set(loc)) == len(ids)
    x = np.vstack([v for _, v in archives])
    ft = x @ x.T
    # A strong frozen visual match should outweigh date and length preferences.
    score[np.ix_(loc, loc)] = 0.3 * score[np.ix_(loc, loc)] + np.clip(
        (ft - 0.48) * 19, -5, 10
    )
    return score


def decode(rows, sim, ref, query, states, *, known_penalty=4.2, pair_evidence=None):
    query = np.array(query)
    numbers = rows.number.to_numpy()
    dates = rows.date.fillna("").to_numpy()
    suffix = rows.path.str.extract(r"_(\d+)\.jpg$", expand=False).astype(int).to_numpy()
    d = len(query)
    qdates = dates[query]
    # Within each segment, adjacent photos provide a second source of evidence.
    inner = np.clip(sim[query[1:], query[:-1]], -3, 5)
    inner += 1.3 * ((qdates[1:] == qdates[:-1]) & (qdates[1:] != ""))
    if pair_evidence is not None:
        inner = np.asarray(pair_evidence, dtype=float).copy()
        assert inner.shape == (d - 1,) and np.isfinite(inner).all()
    inner -= 2.3 * (suffix[query[1:]] < suffix[query[:-1]])
    prefix = np.r_[0, np.cumsum(inner)]
    dp = np.full(d + 1, -np.inf)
    dp[0] = 0
    back = np.zeros((len(states), d + 1), dtype=np.uint8)
    for t, ident in enumerate(states):
        refs = ref[numbers[ref] == ident]
        known = len(refs) > 0
        if known:
            pair = sim[np.ix_(query, refs)]
            same_date = (qdates[:, None] == dates[refs]) & (qdates[:, None] != "")
            evidence = (pair + 2.6 * same_date).max(axis=1)
            evidence -= 0.35 * np.log(len(refs))
        else:
            evidence = np.zeros(d)
        total = np.r_[0, np.cumsum(evidence)]
        best = dp.copy()
        for length in range(1, min(24, d) + 1):
            within = prefix[length - 1 :] - prefix[: d - length + 1]
            if known:
                prior = 0.8 - known_penalty * (length - 1)
            else:
                prior = 0.6 - 0.38 * (length - 1)
            candidate = dp[:-length] + total[length:] - total[:-length] + within + prior
            win = candidate > best[length:]
            best[length:][win] = candidate[win]
            back[t, length:][win] = length
        dp = best
    assert np.isfinite(dp[-1])
    labels = np.zeros(d, dtype=int)
    end = d
    for t in reversed(range(len(states))):
        n = int(back[t, end])
        labels[end - n : end] = states[t]
        end -= n
    assert end == 0 and np.all(np.diff(labels) >= 0)
    return labels


def main():
    rows = (
        pd.read_csv(DATA / "metadata.csv")
        .loc[lambda frame: frame.dataset.eq(SALAMANDER)]
        .sort_values("image_id")
        .reset_index(drop=True)
    )
    rows["number"] = (
        rows.identity.str.extract(r"_(\d+)$", expand=False).fillna("-1").astype(int)
    )
    train = rows.index[rows.split == "train"].to_numpy()
    test = rows.index[rows.split == "test"].to_numpy()
    sim = similarity(rows)
    numbers = rows.number.to_numpy()
    states = np.arange(1, numbers.max() + 2)
    # Simulate a mix of entirely withheld identities and one query per known animal.
    rng = np.random.default_rng(45)
    mini_ref, mini_q, sorted_q = [], [], []
    for _, group in rows.iloc[train].groupby("number"):
        ix = group.index.to_numpy()
        if rng.random() < 0.18:
            q, r = ix, []
        elif len(ix) > 1 or rng.random() < 0.35:
            q = rng.choice(ix, 1)
            r = np.setdiff1d(ix, q)
        else:
            q, r = [], ix
        mini_ref.extend(r)
        mini_q.extend(q)
        sorted_q.extend(sorted(q, key=lambda j: rows.path.iat[j]))
    report = {}
    for key, q in (("original_order", mini_q), ("sorted_within_identity", sorted_q)):
        pred = decode(rows, sim, np.array(mini_ref), q, states)
        y = numbers[q]
        report[key] = {
            "queries": len(q),
            "ari": adjusted_rand_score(y, pred),
            "actual_groups": len(set(y)),
            "predicted_groups": len(set(pred)),
        }
    labels = decode(rows, sim, train, test, states)
    matches = pd.read_csv(
        ROOT / "experiments/metadata_order_audit/miew_ft_matches.csv"
    ).query("top_decile")
    mapping = pd.Series(labels, index=rows.image_id.iloc[test])
    anchors = int(
        (mapping.loc[matches.image_id].to_numpy() == matches.identity_number).sum()
    )
    assert (
        hashlib.sha256(BASE.read_bytes()).hexdigest()
        == "98b4dae52abcd6366e6c1ea19eef7151f3978163b54f48f1d63b808ea95c473f"
    )
    base = pd.read_csv(BASE)
    out = base.copy()
    idx = out.image_id.isin(mapping.index)
    out.loc[idx, "cluster"] = f"cluster_{SALAMANDER}_order_" + out.loc[
        idx, "image_id"
    ].map(mapping).astype(str)
    sample = pd.read_csv(DATA / "sample_submission.csv")
    assert out.cluster.str.extract(r"^cluster_([^_]+)_")[0].equals(
        sample.cluster.str.extract(r"^cluster_([^_]+)_")[0]
    )
    assert out.image_id.equals(sample.image_id) and list(out) == list(sample)
    assert (
        out.image_id.is_unique
        and len(out) == 2409
        and idx.sum() == 689
        and out.notna().all().all()
    )
    assert out[~idx].equals(base[~idx]) and set(out.cluster[idx]).isdisjoint(
        out.cluster[~idx]
    )
    out.to_csv(CSV, index=False)
    assert pd.read_csv(CSV).equals(out)
    report.update(
        test_groups=len(set(labels)),
        old_groups=base.loc[idx, "cluster"].nunique(),
        anchors_consistent=anchors,
        anchor_count=len(matches),
        other_rows=int((~idx).sum()),
        sha256=hashlib.sha256(CSV.read_bytes()).hexdigest(),
    )
    (OUT / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
