"""Test the spot verifier on unordered salamander clusters."""

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score, average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiments.hsu_reproduction.data import DATA, OUTPUT, ROOT, SALAMANDER
from experiments.hsu_reproduction.features import MIEW_SIZE, Miew, embed
from experiments.lynx_patch_matching.run import merge
from experiments.metadata_order_audit.run import load
from experiments.salamander_boundary.run import VISUAL, retrieval_pairs, visual_features
from experiments.salamander_order.run import BASE, similarity

OUT = Path(__file__).resolve().parent
PART = ROOT / "experiments/salamander_turtle_patches/run" / SALAMANDER / "partitions.csv"
MODELS = {"global_view": VISUAL[:4], "spots": VISUAL}


def full_similarity(rows):
    known = np.concatenate(
        [load(r, "miew_ft")[0] for r in ("gallery", "holdout", "test")]
    )
    missing = rows[~rows.image_id.isin(known)].copy()
    if missing.empty:
        return similarity(rows)
    missing.image_id = missing.image_id.astype(str)
    path = OUT / "embeddings" / SALAMANDER / "extra_miew_ft.npz"
    if not path.exists():
        model = Miew().cuda().eval()
        model.load_state_dict(
            torch.load(OUTPUT / "weights" / f"{SALAMANDER}.pt", weights_only=True),
            strict=False,
        )
        embed(
            "miew_ft", model, missing, SALAMANDER, "extra", MIEW_SIZE, destination=OUT
        )
    with np.load(path) as f:
        assert list(f["image_ids"]) == list(missing.image_id)
        vectors = f["vectors"]
        extra = (
            f["image_ids"].astype(int),
            vectors / np.linalg.norm(vectors, axis=1, keepdims=True),
        )
    return similarity(rows, extra)


def partition(rows, held):
    dev = rows[rows.split.eq("train") & ~rows.identity.isin(held.identity)]
    sizes = dev.groupby("identity", sort=False).size().sample(frac=1, random_state=49)
    ranked = sizes.sort_values(kind="stable").index
    return {
        "fit": rows.index[rows.identity.isin(ranked[::2])].to_numpy(),
        "cal": rows.index[rows.identity.isin(ranked[1::2])].to_numpy(),
        "eval": rows.index[rows.image_id.isin(held.image_id)].to_numpy(),
        "test": rows.index[rows.split.eq("test")].to_numpy(),
    }


def make_edges(rows, indices, sim, role, pairs=None):
    if pairs is None:
        pairs = retrieval_pairs(indices, sim)
    data = (
        visual_features(rows, sim, set(pairs), OUT / f"{role}_features.csv")
        .loc[pairs]
        .reset_index()
    )
    local = pd.Index(indices)
    for c in ("i", "j"):
        data[c] = local.get_indexer(data[c])
    assert (data.i < data.j).all()
    return data


def clusters(n, pairs, cut):
    edges = pairs[pairs.score >= cut]
    graph = coo_matrix((np.ones(len(edges)), (edges.i, edges.j)), shape=(n, n))
    return connected_components(graph, directed=False)[1]


def within_groups(labels, indices):
    i, j = np.triu_indices(len(labels), 1)
    same = labels[i] == labels[j]
    return list(zip(indices[i[same]], indices[j[same]], strict=True))


def split_veto(rows, indices, sim, model, labels, cut, role):
    pairs = within_groups(labels, indices)
    edges = make_edges(rows, indices, sim, role, pairs)
    probability = model.predict_proba(edges[VISUAL])[:, 1]
    veto = edges.registered.eq(1) & (probability < cut)
    pred = clusters(len(labels), edges.assign(score=~veto), 1)
    return pred, int(veto.sum())


def count_pairs(y, pred):
    i, j = np.triu_indices(len(y), 1)
    match = y[i] == y[j]
    link = pred[i] == pred[j]
    return {
        "ari": float(adjusted_rand_score(y, pred)),
        "groups": len(set(pred)),
        "tp": int((match & link).sum()),
        "fp": int((~match & link).sum()),
        "fn": int((match & ~link).sum()),
    }


def main():
    cv2.setNumThreads(1)
    cv2.setRNGSeed(49)
    hashes = pd.read_csv(ROOT / "outputs/salamander_ablation/mask_qc.csv")[
        ["image_id", "source_sha256"]
    ]
    rows = (
        pd.read_csv(DATA / "metadata.csv")
        .query("dataset == @SALAMANDER")
        .merge(hashes, validate="one_to_one")
    )
    assert (
        len(rows) == len(hashes) == 2077
        and rows.source_sha256.is_unique
        and rows.source_sha256.notna().all()
    )
    rows = rows.sort_values("source_sha256").reset_index(drop=True)
    rows["date"] = ""
    held = pd.read_csv(PART)
    roles = partition(rows, held)
    split_manifest = pd.concat(
        [
            rows.iloc[ix][["image_id", "source_sha256"]].assign(role=k)
            for k, ix in roles.items()
        ]
    )
    manifest = OUT / "split.csv"
    if manifest.exists():
        assert split_manifest.reset_index(drop=True).equals(pd.read_csv(manifest))
    split_manifest.to_csv(manifest, index=False)
    sim = full_similarity(rows)
    y = {role: rows.identity.iloc[idx].to_numpy() for role, idx in roles.items()}
    assert set(y["fit"]).isdisjoint(y["cal"]) and set(y["eval"]).isdisjoint(
        [*y["fit"], *y["cal"]]
    )
    aligned = held.set_index("image_id").loc[rows.image_id.iloc[roles["eval"]]]
    assert np.array_equal(aligned.identity.to_numpy(), y["eval"])
    base = aligned.baseline.to_numpy()
    hardnet = aligned.patch10.to_numpy()
    edges = {}
    report = {"baseline": count_pairs(y["eval"], base), "splits": {}, "models": {}}
    report["hardnet_baseline"] = count_pairs(y["eval"], hardnet)
    ids_gallery = load("gallery", "miew_ft")[0]
    report["holdout_identities_in_encoder_gallery"] = len(
        set(y["eval"]) & set(rows[rows.image_id.isin(ids_gallery)].identity)
    )
    for role in ("fit", "cal", "eval"):
        idx = roles[role]
        print(role, len(idx), flush=True)
        edges[role] = e = make_edges(rows, idx, sim, role)
        e["same"] = y[role][e.i] == y[role][e.j]
        report["splits"][role] = {
            "images": len(idx),
            "identities": len(set(y[role])),
            "pairs": len(e),
            "positives": int(e.same.sum()),
        }
    hold_preds = {}
    for name, cols in MODELS.items():
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
        model.fit(edges["fit"][cols], edges["fit"].same)
        cal, ev = [
            edges[k].assign(score=model.predict_proba(edges[k][cols])[:, 1])
            for k in ("cal", "eval")
        ]
        cuts = [*np.arange(0.05, 1, 0.05), 0.975, 0.99, 1.0]
        standalone_cut = max(
            cuts,
            key=lambda t: (
                adjusted_rand_score(y["cal"], clusters(len(y["cal"]), cal, t)),
                t,
            ),
        )
        # Maximum calibrated coverage subject to >=99% empirical precision and >=20 edges.
        ranked = cal.sort_values("score", ascending=False)
        coverage = np.arange(1, len(ranked) + 1)
        eligible = ranked[
            (coverage >= 20)
            & (ranked.same.cumsum() / coverage >= 0.99)
            & ~ranked.score.duplicated(keep="last")
        ]
        cut = 1.0 if eligible.empty else float(eligible.score.iloc[-1])
        merged = merge(base, ev, "score", cut)
        alone = clusters(len(base), ev, standalone_cut)
        hold_preds[name] = merged
        report["models"][name] = {
            "ap": float(average_precision_score(ev.same, ev.score)),
            "cut": cut,
            "cal_accepted": int((cal.score >= cut).sum()),
            "cal_false": int(((cal.score >= cut) & ~cal.same).sum()),
            "standalone_cut": float(standalone_cut),
            "standalone": count_pairs(y["eval"], alone),
            "merged": count_pairs(y["eval"], merged),
        }
        cross = base[ev.i] != base[ev.j]
        accepted = ev.score >= cut
        report["models"][name]["holdout_edges"] = {
            "accepted": int(accepted.sum()),
            "accepted_true": int((accepted & ev.same).sum()),
            "accepted_cross_cluster": int((accepted & cross).sum()),
            "available_cross_cluster_positives": int((cross & ev.same).sum()),
            "available_cross_cluster_pairs": int(cross.sum()),
        }
        report["models"][name]["hardnet_merged"] = count_pairs(
            y["eval"], merge(hardnet, ev, "score", cut)
        )
        if name == "spots":
            pairs = within_groups(y["cal"], roles["cal"])
            same = make_edges(rows, roles["cal"], sim, "cal", pairs)
            matched = same[same.registered.eq(1)]
            veto_cut = (
                float(model.predict_proba(matched[cols])[:, 1].min())
                if len(matched) >= 20
                else 0.0
            )
            refined, vetoed = split_veto(
                rows, roles["eval"], sim, model, base, veto_cut, "eval"
            )
            hold_preds["split_veto"] = refined
            report["veto"] = {
                "cal_positives_registered": len(matched),
                "cut": veto_cut,
                "vetoed_pairs": vetoed,
                **count_pairs(y["eval"], refined),
            }
            refined_hardnet, _ = split_veto(
                rows, roles["eval"], sim, model, hardnet, veto_cut, "eval"
            )
            report["veto"]["hardnet"] = count_pairs(y["eval"], refined_hardnet)
        if name == "spots" and report["veto"]["ari"] > report["baseline"]["ari"]:
            original = pd.read_csv(BASE)
            ids = rows.image_id.iloc[roles["test"]]
            old = original.set_index("image_id").cluster.loc[ids].to_numpy()
            parts, vetoed = split_veto(
                rows, roles["test"], sim, model, old, veto_cut, "test"
            )
            new = old.copy()
            for group in pd.unique(old):
                members = old == group
                if len(np.unique(parts[members])) > 1:
                    new[members] = [f"{group}_part{v}" for v in parts[members]]
            result = original.copy()
            mask = result.image_id.isin(ids)
            result.loc[mask, "cluster"] = result.image_id[mask].map(
                pd.Series(new, index=ids)
            )
            sample = pd.read_csv(DATA / "sample_submission.csv")
            assert result.columns.equals(sample.columns) and result.image_id.equals(
                sample.image_id
            )
            assert (
                result.image_id.is_unique
                and mask.sum() == 689
                and result.notna().all().all()
                and result[~mask].equals(original[~mask])
            )
            result.to_csv(OUT / "submission_unordered_spots.csv", index=False)
            assert result.equals(pd.read_csv(OUT / "submission_unordered_spots.csv"))
            report["test"] = {
                "old_groups": len(set(old)),
                "new_groups": len(set(new)),
                "vetoed_edges": vetoed,
                "added_pairs": count_pairs(old, new)["fp"],
                "removed_pairs": count_pairs(old, new)["fn"],
            }
    pd.DataFrame(
        {
            "image_id": rows.image_id.iloc[roles["eval"]],
            "identity": y["eval"],
            "baseline": base,
            **hold_preds,
        }
    ).to_csv(OUT / "holdout.csv", index=False)
    (OUT / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
