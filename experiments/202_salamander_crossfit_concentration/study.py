"""Fit pair models exclusively on fixed image measurements and cross-fit all identities."""

from hashlib import sha256
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, normalize

from experiments import local_reference, pattern_clusters
from experiments.graphs import META, OUT
from experiments.salamander_identity_concentration import challenge_group, size_limit

DEST = Path(__file__).resolve().parent
BODY = "frozen_body"
PIG = "body_pigment"
BOTH = "body_pigment_glands"
NAMES = [BODY, PIG, BOTH]


def assignments(known):
    g = (
        META.loc[known]
        .groupby("identity")
        .agg(photos=("orientation", "size"), dates=("date", "nunique"))
    )
    g["order"] = [
        sha256(("202-salamander-images-" + name).encode()).hexdigest()
        for name in g.index
    ]
    g["bucket"] = np.select(
        [g.dates >= 3, g.photos >= 3, g.photos == 2],
        ["multiday", "triplet", "pair"],
        default="single",
    )
    g["part"] = -1
    # Consecutive similar identities rotate across parts; carry the offset to balance all eligible animals.
    offset = 0
    for category in ["multiday", "triplet", "pair", "single"]:
        sub = g[g.bucket == category].sort_values(
            ["photos", "dates", "order"], ascending=[False, False, True]
        )
        g.loc[sub.index, "part"] = (np.arange(len(sub)) + offset) % 3
        offset = (offset + len(sub)) % 3
    assert (
        (g.part >= 0).all()
        and (g.photos >= 3).sum() == 69
        and (g.dates >= 3).sum() == 29
    )
    g.drop(columns="order").to_csv(DEST / "identity_folds.csv")
    return g


def indices(data, key, ids):
    pos = pd.Index(data[key]).get_indexer(ids)
    assert pos.min() >= 0
    return pos


def features(ids):
    a, b = np.triu_indices(len(ids), 1)
    base = {}
    extra = {}
    body = {}
    with np.load(OUT / "138_salamander_masked_miew/vectors.npz") as data:
        pos = indices(data, "ids", ids)
        for name in ["whole", "body"]:
            x = normalize(data[name][pos].astype("f"))
            body[name] = (x @ x.T)[a, b]
    with np.load(local_reference.DEST / "scores.npz") as data:
        pos = indices(data, "image_id", ids)
        raw = data["spots"][pos[a], pos[b]].astype("f")
        count_file = next(
            (local_reference.SOURCE / "local_features").glob("D_spots*/counts.npy")
        )
        counts = np.load(count_file).astype("f")
        assert len(counts) == len(data["image_id"])
        base["spots"] = np.log1p(raw)
        base["fraction"] = raw / np.sqrt(np.maximum(1, counts[pos[a]] * counts[pos[b]]))
    with np.load(OUT / "63_salamander_pattern/ribbons.npz") as data:
        pos = indices(data, "image_id", ids)
        assert data["valid"][pos].all()
        raw = data["patterns"][pos]
        means = raw.mean(axis=(1, 2))
        sd = raw.std(axis=(1, 2))
        x = np.ascontiguousarray(
            (raw - means[:, None, None]) / np.maximum(0.08, sd[:, None, None])
        )
        sc = pattern_clusters.ribbon_similarity(x, a, b)
        base["elastic"] = sc[:, 0]
        base["rigid"] = sc[:, 1]
        base["density"] = -np.abs(means[a] - means[b])
        base["contrast"] = -np.abs(sd[a] - sd[b])
    with np.load(OUT / "106_salamander_dorsal_landmarks/similarities.npz") as data:
        pos = indices(data, "image_id", ids)
        for k in range(4):
            v = np.maximum(
                data[f"oriented{k}"][pos[a], pos[b]], data[f"mirror{k}"][pos[a], pos[b]]
            )
            vis = v > -1.5
            base[f"zone{k}"] = np.where(vis, v, 0)
            base[f"visible{k}"] = vis
    with np.load(OUT / "158_salamander_bilateral_pores/similarities.npz") as data:
        pos = indices(data, "ids", ids)
        for name in data.files:
            if name != "ids":
                extra[name] = data[name][pos[a], pos[b]]
    for key in ["peak", "texture", "weaker"]:
        extra["worse_" + key] = np.minimum(extra["left_" + key], extra["right_" + key])
        extra["specific_" + key] = (
            extra["left_" + key] + extra["right_" + key]
        ) / 2 - extra["opposite_" + key]
    frame = pd.DataFrame(body | base | extra)
    cols = {BODY: list(body), PIG: [*body, *base], BOTH: list(frame)}
    ok = (extra["left_valid"] >= 0.999) & (extra["right_valid"] >= 0.999)
    assert np.isfinite(frame).all().all()
    return frame, cols, ok, a, b


def triplets(matrix, ids, names, rotation, view, domain):
    out = []
    for animal in sorted(names):
        subset = ids[META.identity.loc[ids] == animal]
        if len(subset) < 3:
            continue
        pos = ids.get_indexer(subset)
        all_tri = np.array(list(combinations(range(len(subset)), 3)))
        d = META.date.loc[subset].to_numpy()
        t, u, v = all_tri.T
        both = (
            pd.notna(d[t])
            & pd.notna(d[u])
            & pd.notna(d[v])
            & (d[t] != d[u])
            & (d[u] != d[v])
            & (d[t] != d[v])
        )
        each = np.maximum.reduce(
            [matrix[pos[t], pos[u]], matrix[pos[u], pos[v]], matrix[pos[v], pos[t]]]
        )
        for i, k in enumerate(each):
            out.append(
                {
                    "rotation": rotation,
                    "view": view,
                    "role": domain,
                    "identity": animal,
                    "different_days": bool(both[i]),
                    "photos": len(subset),
                    "days": pd.Series(d).nunique(),
                    "value": k,
                    "a": subset[t[i]],
                    "b": subset[u[i]],
                    "c": subset[v[i]],
                }
            )
    return out


def solver(matrix, threshold, scope, group, anchors):
    m = matrix.copy()
    if scope == "distinct_days":
        d = META.date.loc[group].to_numpy()
        allowed = (
            (d[:, None] != d[None, :]) & pd.notna(d[:, None]) & pd.notna(d[None, :])
        )
        m[~allowed] = max(m.max(), threshold) + 1
    res = size_limit(m, threshold, 3, anchors)
    res["witness"] = " ".join(map(str, group[res.pop("witness")]))
    return res


def run():
    group, anchors = challenge_group()
    known = META.index[
        (META.dataset == "SalamanderID2025")
        & (META.orientation == "top")
        & META.identity.notna()
    ]
    ids = known.union(group)
    assert len(known) == 784 and len(ids) == 836
    n = len(ids)
    g = assignments(known)
    f, cols, good, a, b = features(ids)
    identity = META.identity.loc[ids].to_numpy()
    same = (identity[a] == identity[b]) & pd.notna(identity[a])
    dst = ids.get_indexer(group)
    rows = []
    weights = []
    tri = []
    test_m = {}
    cuts = {}
    coverage = []
    retrieval = []
    for rot in range(3):
        fit = set(g.index[g.part == rot])
        cal = set(g.index[g.part == (rot + 1) % 3])
        held = set(g.index[g.part == (rot + 2) % 3])
        assert fit.isdisjoint(cal | held) and cal.isdisjoint(held)
        fitpair = np.isin(identity[a], list(fit)) & np.isin(identity[b], list(fit))
        heldpair = np.isin(identity[a], list(held)) & np.isin(identity[b], list(held))
        fallback = None
        for name in NAMES:
            columns = cols[name]
            valid = good if name == BOTH else np.ones(len(f), bool)
            train = fitpair & valid
            model = make_pipeline(
                StandardScaler(), LogisticRegression(C=0.3, max_iter=500)
            ).fit(f.loc[train, columns], same[train])
            scores = (
                np.zeros(len(f))
                if fallback is None or name != BOTH
                else fallback.copy()
            )
            scores[valid] = model.decision_function(f.loc[valid, columns])
            if name == PIG:
                fallback = scores.copy()
            matrix = np.zeros((n, n))
            matrix[a, b] = matrix[b, a] = scores
            test_m[rot, name] = matrix[np.ix_(dst, dst)]
            if name in (PIG, BOTH):
                kept = ids[ids.isin(group) | META.identity.loc[ids].isin(held)]
                loc = ids.get_indexer(kept)
                np.savez_compressed(
                    DEST / f"held_{rot}_{name}.npz",
                    ids=kept.to_numpy(),
                    scores=matrix[np.ix_(loc, loc)],
                )
            coverage.append(
                {
                    "rotation": rot,
                    "view": name,
                    "fit_ids": len(fit),
                    "cal_ids": len(cal),
                    "held_ids": len(held),
                    "fit_pairs": train.sum(),
                    "fit_positives": same[train].sum(),
                    "fit_images": np.isin(identity, list(fit)).sum(),
                    "held_images": np.isin(identity, list(held)).sum(),
                    "held_pairs": heldpair.sum(),
                    "held_fallback": (heldpair & ~valid).sum(),
                }
            )
            retrieval.append(
                {
                    "rotation": rot,
                    "view": name,
                    "held_pairs": heldpair.sum(),
                    "positives": same[heldpair].sum(),
                    "held_pair_ap": average_precision_score(
                        same[heldpair], scores[heldpair]
                    ),
                }
            )
            weights.extend(
                {
                    "rotation": rot,
                    "view": name,
                    "field": field,
                    "coef": coef,
                    "mean": mean,
                    "scale": sd,
                    "intercept": model[-1].intercept_[0],
                }
                for field, coef, mean, sd in zip(
                    columns, model[-1].coef_[0], model[0].mean_, model[0].scale_
                )
            )
            part = pd.DataFrame(
                triplets(matrix, ids, cal, rot, name, "cal")
                + triplets(matrix, ids, held, rot, name, "held")
            )
            tri.append(part)
            for scope in ["all", "distinct_days"]:
                sample = part if scope == "all" else part[part.different_days]
                c = sample[sample.role == "cal"]
                h = sample[sample.role == "held"]
                cut = c.value.min()
                cuts[rot, name, scope] = cut
                bad = h.value < cut
                tag = {
                    "rotation": str(rot),
                    "view": name,
                    "scope": scope,
                    "threshold": cut,
                    "cal_animals": c.identity.nunique(),
                    "cal_triplets": len(c),
                    "held_animals": h.identity.nunique(),
                    "held_triplets": len(h),
                    "bad_animals": h.loc[bad, "identity"].nunique(),
                    "bad_triplets": bad.sum(),
                }
                rows.append(tag | solver(test_m[rot, name], cut, scope, group, anchors))
        print("finished rotation", rot, flush=True)
    for name in NAMES:
        for scope in ["all", "distinct_days"]:
            margins = np.stack(
                [test_m[rot, name] - cuts[rot, name, scope] for rot in range(3)]
            )
            for combine, arr in [
                ("any_model", margins.max(axis=0)),
                ("all_models", margins.min(axis=0)),
            ]:
                rows.append(
                    {
                        "rotation": combine,
                        "view": name,
                        "scope": scope,
                        "threshold": 0.0,
                    }
                    | solver(arr, 0.0, scope, group, anchors)
                )
    result = pd.DataFrame(rows)
    result.to_csv(DEST / "limits.csv", index=False)
    all_tri = pd.concat(tri, ignore_index=True).sort_values(
        ["rotation", "view", "role", "identity", "a", "b", "c"]
    )
    all_tri.to_csv(
        DEST / "triplets.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )
    pd.DataFrame(weights).to_csv(DEST / "weights.csv", index=False)
    pd.DataFrame(coverage).to_csv(DEST / "coverage.csv", index=False)
    pd.DataFrame(retrieval).to_csv(DEST / "pair_retrieval.csv", index=False)
    np.savez_compressed(
        DEST / "competition_scores.npz",
        ids=group.to_numpy(),
        **{f"rotation{rot}_{name}": arr for (rot, name), arr in test_m.items()},
    )
    summary = []
    fail = []
    for (name, scope), v in result[result.rotation.isin(["0", "1", "2"])].groupby(
        ["view", "scope"]
    ):
        detail = all_tri[(all_tri.role == "held") & (all_tri["view"] == name)]
        detail = detail if scope == "all" else detail[detail.different_days]
        assert (
            len(detail.drop_duplicates(["identity", "rotation"]))
            == detail.identity.nunique()
            == (69 if scope == "all" else 29)
        )
        assert not detail.duplicated(["a", "b", "c"]).any()
        bad = detail[
            detail.value
            < detail.rotation.map({r: cuts[r, name, scope] for r in range(3)})
        ]
        fail.extend(
            {
                "scope": scope,
                "view": name,
                "identity": animal,
                "rotation": int(s.rotation.iloc[0]),
                "bad_triplets": len(s),
                "photos": int(s.photos.iloc[0]),
                "days": int(s.days.iloc[0]),
            }
            for animal, s in bad.groupby("identity")
        )
        summary.append(
            {
                "view": name,
                "scope": scope,
                "held_animals": detail.identity.nunique(),
                "bad_animals": bad.identity.nunique(),
                "held_triplets": len(detail),
                "bad_triplets": len(bad),
                "fold_bounds": " ".join(map(str, v.bound)),
                "any_model": int(
                    result.query(
                        "rotation=='any_model' and view==@name and scope==@scope"
                    ).bound.iloc[0]
                ),
                "all_models": int(
                    result.query(
                        "rotation=='all_models' and view==@name and scope==@scope"
                    ).bound.iloc[0]
                ),
            }
        )
    pd.DataFrame(summary).to_csv(DEST / "summary.csv", index=False)
    pd.DataFrame(fail).to_csv(DEST / "failed_identities.csv", index=False)
    print(pd.DataFrame(summary).to_string(index=False), flush=True)


if __name__ == "__main__":
    run()
