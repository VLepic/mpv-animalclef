"""Locked wider-retrieval diagnostic after the primary negative test."""

import argparse
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pandas as pd
import registered as reg
import torch
from evaluate import NAMES, group_candidates, measure
from registered import DEST, GEOM


def allowed_keys(keys, frame, meta):
    n = len(keys)
    keep = np.zeros((n, n), bool)
    for col in frame:
        full = frame[col]
        days = meta.date.loc[full.index].groupby(full).agg(frozenset)
        size = full.value_counts()
        code, group = pd.factorize(full.loc[keys])
        eligible = np.zeros((len(group), len(group)), bool)
        for i, k in enumerate(group):
            for j in range(i):
                alt = group[j]
                eligible[i, j] = eligible[j, i] = size[k] * size[alt] <= 24 and days[
                    k
                ].isdisjoint(days[alt])
        keep |= eligible[code[:, None], code[None, :]]
    return keep


def retrieve():
    meta, parents, panels = reg.parents_and_rows()
    banks = [reg.head.inputs(), reg.transfer.banks()]
    blocks = []
    for panel, photos in panels.items():
        ids, bank, pose = banks[
            int(panel in ("animals_a", "animals_b", "mixed_a", "mixed_b"))
        ]
        keys, pairs = reg.head.data_for(photos, ids, bank, pose)
        days = meta.date.loc[keys].to_numpy()
        allowed = days[:, None] != days[None, :]
        a, b = np.triu_indices(len(keys), 1)
        votes = {}
        for field in ("miew", "body", "historical", "cross"):
            mat = np.zeros((len(keys), len(keys)), np.float32)
            mat[a, b] = mat[b, a] = pairs[field]
            mat[~allowed] = -np.inf
            top = np.argpartition(mat, -24, axis=1)[:, -24:]
            hits = np.zeros_like(allowed)
            np.put_along_axis(hits, top, True, axis=1)
            votes[field] = hits | hits.T
        possible = np.logical_or.reduce(list(votes.values())) & allowed
        if panel not in ("fit", "cal"):
            possible &= allowed_keys(keys, parents[panel], meta)
        mask = possible[a, b]
        x, y = keys.to_numpy()[a[mask]], keys.to_numpy()[b[mask]]
        blocks.append(
            pd.DataFrame(
                {
                    "panel": panel,
                    "a": np.minimum(x, y),
                    "b": np.maximum(x, y),
                    "body24": (votes["miew"] & votes["body"])[a[mask], b[mask]],
                }
            )
        )
    out = pd.concat(blocks, ignore_index=True)
    out.to_csv(DEST / "wider_retrieved.csv.gz", index=False)
    print("wider candidate occurrences", len(out), flush=True)


def match():
    cv2.setNumThreads(1)
    t = (
        pd.read_csv(DEST / "wider_retrieved.csv.gz", usecols=["a", "b"])
        .drop_duplicates()
        .sort_values(["a", "b"])
        .reset_index(drop=True)
    )
    old = pd.read_csv(DEST / "geometry.csv.gz")
    missing = t.merge(old[["a", "b"]].assign(ready=True), on=["a", "b"], how="left")
    new = missing[missing.ready.isna()]
    need = np.union1d(new.a, new.b)
    with np.load(DEST / "local.npz") as data:
        keys = data["ids"]
        x = data["points"]
        d = data["desc"]
        s = data["scutes"]
    extra = np.setdiff1d(need, keys)
    paths = reg.crop_sources()
    if len(extra):

        def read(key):
            with np.load(paths[key] if key in paths else reg.crop_path(key)) as src:
                return reg.descriptor(src["color"], src["mask"])

        with ThreadPoolExecutor(5) as pool:
            xx, dd, ss = map(np.stack, zip(*pool.map(read, extra)))
        keys = np.r_[keys, extra]
        x = np.concatenate([x, xx])
        d = np.concatenate([d, dd])
        s = np.concatenate([s, ss])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    vect = torch.from_numpy(d).to(device=device, dtype=torch.float32)
    index = pd.Index(keys)
    xs = index.get_indexer(new.a)
    ys = index.get_indexer(new.b)
    results = []
    print(
        "wider unique",
        len(t),
        "reused",
        len(t) - len(new),
        "extra images",
        len(extra),
        flush=True,
    )
    for start in range(0, len(new), 192):
        a, b = xs[start : start + 192], ys[start : start + 192]
        found = reg.indices(torch.bmm(vect[a], vect[b].transpose(1, 2)))
        blocks = np.split(
            found[:, 1:], np.cumsum(np.bincount(found[:, 0], minlength=len(a)))[:-1]
        )
        for i, k in enumerate(blocks):
            results.append(
                reg.correspond(x[a[i], k[:, 0]], x[b[i], k[:, 1]], s[a[i]], s[b[i]])
            )
    new = new[["a", "b"]].copy()
    new[GEOM] = np.array(results)
    out = t.merge(pd.concat([old, new]), on=["a", "b"], validate="one_to_one")
    assert len(out) == len(t)
    out.to_csv(DEST / "wider_geometry.csv.gz", index=False)


def evaluate():
    meta, parents, _panels = reg.parents_and_rows()
    data = pd.read_csv(DEST / "wider_retrieved.csv.gz").merge(
        pd.read_csv(DEST / "wider_geometry.csv.gz"),
        on=["a", "b"],
        validate="many_to_one",
    )
    stats = []
    evaluations = []
    links = []
    test = parents["test"].copy()
    records = []
    for panel, p in data.groupby("panel"):
        p = p.copy()
        p["score"] = p.advantage + 0.99 * (p.quality / (1 + p.quality))
        ta = meta.identity.loc[p.a].to_numpy()
        tb = meta.identity.loc[p.b].to_numpy()
        known = pd.notna(ta) & pd.notna(tb)
        correct = known & (ta == tb)
        regok = p.anchors.to_numpy() >= 4
        sok = regok & (p.scutes.to_numpy() >= 2) & (p.advantage.to_numpy() > 0)
        for gate, keep in [
            ("geometry", np.ones(len(p), bool)),
            ("body24", p.body24.to_numpy()),
        ]:
            for col in parents.get(panel, ["raw"]):
                if panel == "fit":
                    ok = np.ones(len(p), bool)
                else:
                    frame = parents[panel][[col]]
                    keys = frame.index
                    elig = allowed_keys(keys, frame, meta)
                    ok = elig[keys.get_indexer(p.a), keys.get_indexer(p.b)]
                for level, accept in [
                    ("retrieval", keep & ok),
                    ("registration", keep & ok & regok),
                    ("scutes", keep & ok & sok),
                ]:
                    stats.append(
                        {
                            "panel": panel,
                            "base": NAMES.get(col, col),
                            "method": gate,
                            "tier": level,
                            "pairs": accept.sum(),
                            "known": (known & accept).sum(),
                            "correct": (correct & accept).sum(),
                            "animals": len(set(ta[correct & accept])),
                        }
                    )
                if panel == "fit":
                    continue
                choices = group_candidates(p[keep], frame[col], meta, "stitky")
                pred, pairs, row = measure(frame[col], choices, meta)
                tag = {"panel": panel, "base": NAMES[col], "method": gate}
                evaluations.append(dict(**tag, **row))
                links.extend(dict(**tag, **k) for k in pairs)
                for v in p[keep & ok & sok].itertuples():
                    records.append(
                        dict(
                            **tag,
                            a=v.a,
                            b=v.b,
                            anchors=v.anchors,
                            scutes=v.scutes,
                            wrong_shift=v.wrong_shift,
                            score=v.score,
                        )
                    )
                if panel == "test":
                    test[f"{NAMES[col]}_{gate}"] = pred
    results = [
        ("wider_coverage.csv", stats),
        ("wider_evaluation.csv", evaluations),
        ("wider_changed_pairs.csv", links),
        ("wider_direct_matches.csv", records),
    ]
    for name, rows in results:
        columns = (
            [
                "panel",
                "base",
                "method",
                "a",
                "b",
                "small",
                "large",
                "days",
                "correct",
                "animal",
                "score",
            ]
            if name == "wider_changed_pairs.csv"
            else None
        )
        pd.DataFrame(rows, columns=columns).to_csv(DEST / name, index=False)
    test.to_csv(DEST / "wider_test_partitions.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["all", "retrieve", "match", "evaluate"])
    stage = parser.parse_args().stage
    for action in (retrieve, match, evaluate):
        if stage in (action.__name__, "all"):
            action()
