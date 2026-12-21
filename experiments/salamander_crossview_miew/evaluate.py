"""Equal-budget shortlist and calibrated, additive top/right cluster merges."""

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from experiments.hsu_reproduction.data import ROOT
from experiments.lynx_patch_matching.run import merge
from experiments.metadata_order_audit.run import load
from experiments.salamander_crossview_miew.train import OUT, PREV, rows_for_run
from experiments.salamander_unordered.run import count_pairs


def archived_score(rows):
    folder = ROOT / "outputs/baseline/cache/8bb81e21d7dd781741f8"
    ix = pd.Index(pd.read_csv(folder / "rows.csv").image_id).get_indexer(rows.image_id)
    assert min(ix) >= 0
    m = np.load(folder / "embeddings.npy", mmap_mode="r")[ix]
    m /= np.linalg.norm(m, axis=1, keepdims=True)
    ars = [load(role, "miew_ft") for role in ("holdout", "gallery")]
    with np.load(PREV / "embeddings/SalamanderID2025/extra_miew_ft.npz") as z:
        x = z["vectors"]
        ars.append(
            (z["image_ids"].astype(int), x / np.linalg.norm(x, axis=1, keepdims=True))
        )
    ix = pd.Index(np.concatenate([ids for ids, _ in ars])).get_indexer(rows.image_id)
    assert min(ix) >= 0
    f = np.vstack([x for _, x in ars])[ix]
    return 0.3 * np.clip((m @ m.T - 0.57) * 12, -4, 5) + np.clip(
        (f @ f.T - 0.48) * 19, -5, 10
    )


def shortlist(global_score, model_score, v, reserve):
    cross = ((v[:, None] == "top") & (v == "right")) | (
        (v[:, None] == "right") & (v == "top")
    )
    opposite = np.where(cross, model_score, -np.inf)
    by_other = np.argsort(-opposite, axis=1, kind="stable")
    same_policy = global_score.copy()
    np.fill_diagonal(same_policy, -np.inf)
    marked = np.zeros(cross.shape, bool)
    for i in range(len(v)):
        other = by_other[i, :reserve]
        other = other[cross[i, other]]
        marked[i, other] = True
        same_policy[i, other] = -np.inf
        rest = np.argsort(-same_policy[i], kind="stable")[: 12 - len(other)]
        marked[i, rest] = True
    assert (marked.sum(axis=1) == 12).all() and not np.diag(marked).any()
    # Margin against the next four candidates in each direction reduces hub effects.
    refs = np.where(
        cross.any(axis=1),
        np.where(np.isfinite(opposite), opposite, 0)[
            np.arange(len(v))[:, None], by_other[:, 1:5]
        ].mean(axis=1),
        0,
    )
    margin = model_score - (refs[:, None] + refs) / 2
    i, j = np.triu_indices(len(v), 1)
    mutual = cross[i, j] & (by_other[i, 0] == j) & (by_other[j, 0] == i)
    return pd.DataFrame(
        {
            "i": i,
            "j": j,
            "cross": cross[i, j],
            "candidate": (marked | marked.T)[i, j],
            "mutual": mutual,
            "score": margin[i, j],
            "cosine": model_score[i, j],
        }
    )


def cutoff(cal):
    ranked = cal.sort_values("score", ascending=False, kind="stable")
    n = np.arange(1, len(ranked) + 1)
    valid = ranked[
        (n >= 3)
        & (ranked.same.cumsum() / n >= 0.95)
        & ~ranked.score.duplicated(keep="last")
    ]
    return np.inf if valid.empty else float(valid.score.iloc[-1])


def main():
    rows = rows_for_run()
    with np.load(OUT / "vectors.npz") as z:
        assert np.array_equal(z["image_id"], rows.image_id)
        scores = {k: z[k] @ z[k].T for k in ("frozen", "projection", "lastblock")}
    scores["archive"] = archived_score(rows)
    held = pd.read_csv(PREV / "holdout.csv").set_index("image_id")
    names = [
        ("archive", 0),
        ("archive", 6),
        ("frozen", 6),
        ("projection", 6),
        ("lastblock", 6),
    ]
    report, decisions = [], []
    for name, reserve in names:
        result = {"model": name, "reserved": reserve}
        for role in ("cal", "eval"):
            ids = np.flatnonzero(rows.role == role)
            g = rows.iloc[ids]
            mat = np.ix_(ids, ids)
            edges = shortlist(
                scores["archive"][mat],
                scores[name][mat],
                g.orientation.to_numpy(),
                reserve,
            )
            y = g.identity.to_numpy()
            edges["same"] = y[edges.i] == y[edges.j]
            opp = edges[edges.cross]
            eligible = opp[opp.mutual & opp.candidate].sort_values(
                "score", ascending=False, kind="stable"
            )
            result[role + "_cross_ap"] = average_precision_score(opp.same, opp.cosine)
            result[role + "_mutual_true"] = int(eligible.same.sum())
            result[role + "_mutual_total"] = len(eligible)
            if role == "cal":
                cut = cutoff(eligible)
                result.update(
                    cut=cut,
                    cal_accepted=int((eligible.score >= cut).sum()),
                    cal_correct=int(eligible.loc[eligible.score >= cut, "same"].sum()),
                )
                continue
            base = held.loc[g.image_id, "split_veto"].to_numpy()
            initial = count_pairs(y, base)
            outside = base[edges.i] != base[edges.j]
            residual = outside & edges.same
            result.update(
                candidates=int(edges.candidate.sum()),
                residual_all=int(residual.sum()),
                residual_cross=int((residual & edges.cross).sum()),
                found_all=int((edges.candidate & residual).sum()),
                found_cross=int((edges.candidate & residual & edges.cross).sum()),
                candidate_false_cross=int(
                    (edges.candidate & edges.cross & ~edges.same).sum()
                ),
                baseline_ari=initial["ari"],
            )
            for mode, chosen in (
                ("calibrated", eligible[eligible.score >= cut]),
                ("three", eligible[base[eligible.i] != base[eligible.j]].head(3)),
            ):
                pred = merge(base, chosen, "score", -np.inf)
                metric = count_pairs(y, pred)
                result.update(
                    {
                        mode + "_ari": metric["ari"],
                        mode + "_new_tp": metric["tp"] - initial["tp"],
                        mode + "_new_fp": metric["fp"] - initial["fp"],
                        mode + "_merges": initial["groups"] - metric["groups"],
                    }
                )
                for row in chosen.itertuples():
                    decisions.append(
                        {
                            "model": name,
                            "reserved": reserve,
                            "mode": mode,
                            "image_a": g.image_id.iloc[row.i],
                            "image_b": g.image_id.iloc[row.j],
                            "score": row.score,
                            "same_identity": row.same,
                        }
                    )
        report.append(result)
    pd.DataFrame(decisions).to_csv(OUT / "decisions.csv", index=False)
    pd.DataFrame(report).to_csv(OUT / "evaluation.csv", index=False)
    print(pd.DataFrame(report).to_string(index=False))


if __name__ == "__main__":
    main()
