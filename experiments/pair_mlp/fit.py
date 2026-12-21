"""Fit and compare pair scorers using a fit set, calibration identities and holdout."""

import json

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score, average_precision_score
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.nn import functional as F

from experiments.hsu_reproduction.data import SALAMANDER, TURTLE
from experiments.lynx_patch_matching.run import merge
from experiments.pair_mlp.features import PREVIOUS, RUN, SEED, embeddings

ROLES = ("train", "tune", "holdout")
A = [
    "miew_ft",
    "dino",
    "lg",
    "patch6",
    "inliers6",
    "hull6",
    "patch10",
    "inliers10",
    "hull10",
]


def input_matrix(kind, role, variant, rows, f, projections):
    features = f[A].to_numpy(dtype=np.float32)
    features[:, 2:] = np.log1p(
        features[:, 2:] * np.array([1, 1, 1, 100, 1, 1, 100], np.float32)
    )
    blocks = [features]
    if variant != "A":
        for model in ("miew_ft", "dino"):
            vec = embeddings(kind, role, rows, model)
            if variant == "B32":
                if role == "train":
                    projections[model] = PCA(
                        n_components=32, svd_solver="randomized", random_state=SEED
                    ).fit(vec)
                vec = projections[model].transform(vec)
            left, right = vec[f.i], vec[f.j]
            blocks.extend([np.abs(left - right), left * right])
    return np.ascontiguousarray(np.column_stack(blocks), dtype=np.float32)


def inputs(kind, variant, rows, pairs):
    arrays = {}
    projections = {}
    for role in ROLES:
        f = pairs[role]
        arrays[role] = input_matrix(kind, role, variant, rows[role], f, projections)
    scaler = StandardScaler().fit(arrays["train"])
    arrays = {
        role: np.ascontiguousarray(scaler.transform(x).clip(-8, 8))
        for role, x in arrays.items()
    }
    return arrays, scaler, projections


def mlp_scores(arrays, y, path):
    torch.manual_seed(SEED)
    n = arrays["train"].shape[1]
    model = nn.Sequential(nn.Linear(n, 32), nn.ReLU(), nn.Linear(32, 1))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    x = torch.from_numpy(arrays["train"])
    target = torch.from_numpy(y.astype(np.float32))
    weight = torch.tensor(float((~y).sum() / y.sum()))
    for _ in range(30):
        for ix in torch.randperm(len(x)).split(128):
            logits = model(x[ix]).flatten()
            loss = F.binary_cross_entropy_with_logits(
                logits, target[ix], pos_weight=weight
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    torch.save(model.state_dict(), path)
    with torch.no_grad():
        return {
            role: model(torch.from_numpy(x)).flatten().numpy().astype(float)
            for role, x in arrays.items()
        }


def counts(labels, original, truth):
    changed = np.triu((labels[:, None] == labels) & (original[:, None] != original), 1)
    a, b = np.where(changed)
    assert not np.any((labels[:, None] != labels) & (original[:, None] == original))
    good = truth[a] == truth[b]
    gains = pd.Series(truth[a[good]]).value_counts()
    return {
        "ari": adjusted_rand_score(truth, labels),
        "clusters": len(set(labels)),
        "added_tp": int(good.sum()),
        "added_fp": int((~good).sum()),
        "gain_by_identity": gains.to_dict(),
    }


def fit(kind):
    path = RUN / kind
    rows = {
        role: pd.read_csv(path / role / "images.csv", dtype={"image_id": str})
        for role in ROLES
    }
    pairs = {
        role: pd.read_csv(
            path / role / "features.csv", dtype={"image_a": str, "image_b": str}
        )
        for role in ROLES
    }
    hold_archive = pd.read_csv(
        PREVIOUS / kind / "partitions.csv", dtype={"image_id": str}
    )
    assert hold_archive.image_id.tolist() == rows["holdout"].image_id.tolist()
    original = hold_archive.baseline.to_numpy()
    control = "patch6" if kind == TURTLE else "patch10"
    prior = hold_archive[control].to_numpy()
    prior_threshold = json.loads((PREVIOUS / kind / "metrics.json").read_text())[
        control
    ]["threshold"]
    truth = hold_archive.identity.to_numpy()
    for role, r in rows.items():
        f = pairs[role]
        ids = r.identity.to_numpy()
        assert np.array_equal(ids[f.i] == ids[f.j], f.same)
        assert np.array_equal(r.image_id.to_numpy()[f.i], f.image_a) and np.array_equal(
            r.image_id.to_numpy()[f.j], f.image_b
        )
        assert all(
            set(r.identity).isdisjoint(o.identity) for s, o in rows.items() if s != role
        )
    hold = pairs["holdout"]
    reference = merge(original, hold, control, prior_threshold)
    assert np.array_equal(reference[:, None] == reference, prior[:, None] == prior)
    scores = {
        key: {role: f[key].to_numpy(dtype=float) for role, f in pairs.items()}
        for key in (control, "miew_ft", "dino")
    }
    y = pairs["train"].same.to_numpy()
    for variant in ("A", "B", "B32"):
        arrays, scaler, projections = inputs(kind, variant, rows, pairs)
        logistic = LogisticRegression(
            C=1.0, class_weight="balanced", max_iter=500, random_state=SEED
        ).fit(arrays["train"], y)
        scores[f"LR_{variant}"] = {
            role: logistic.decision_function(x).astype(float)
            for role, x in arrays.items()
        }
        scores[f"MLP_{variant}"] = mlp_scores(arrays, y, path / f"mlp_{variant}.pt")
        joblib.dump(
            {"scaler": scaler, "pca": projections, "logistic": logistic},
            path / f"preprocessing_lr_{variant}.joblib",
        )
        print(kind, variant, arrays["train"].shape, flush=True)
    metrics = {}
    partitions = hold_archive[["image_id", "identity", "baseline"]].copy()
    partitions["hardnet_reference"] = prior
    shortlist_prior_same = prior[hold.i] == prior[hold.j]
    for name, score in scores.items():
        cal = score["tune"]
        tune_y = pairs["tune"].same.to_numpy()
        threshold = (
            prior_threshold
            if name == control
            else float(np.nextafter(cal[~tune_y].max(), np.inf))
        )
        out = score["holdout"]
        assert np.isfinite(out).all()
        # Floating-point decisions use float64 in both calibration and deployment.
        frame = hold.assign(score=out)
        labels = merge(original, frame, "score", threshold)
        after = merge(prior, frame, "score", threshold)
        partitions[name] = labels
        partitions["second_" + name] = after
        accepted = out >= threshold
        proposal = (~shortlist_prior_same) & accepted
        h_y = hold.same.to_numpy()
        metrics[name] = {
            "threshold": threshold,
            "tune_ap": average_precision_score(tune_y, cal),
            "tune_fp": int(((cal >= threshold) & ~tune_y).sum()),
            "holdout_ap": average_precision_score(h_y, out),
            "pair_tp_at_zero_holdout_fp": int(((out > out[~h_y].max()) & h_y).sum()),
            "accepted_tp": int((accepted & h_y).sum()),
            "accepted_fp": int((accepted & ~h_y).sum()),
            "direct_new_tp": int((proposal & h_y).sum()),
            "direct_new_fp": int((proposal & ~h_y).sum()),
            "from_hsu": counts(labels, original, truth),
            "after_hardnet": counts(after, prior, truth),
        }
        for role in ROLES:
            pairs[role]["score_" + name] = score[role]
    best_cal = max(
        (k for k in metrics if k.startswith(("LR", "MLP"))),
        key=lambda k: metrics[k]["tune_ap"],
    )
    report = {
        "reference": counts(prior, original, truth),
        "prior_threshold": prior_threshold,
        "selected_by_calibration_ap": best_cal,
        "metrics": metrics,
        "splits": {
            k: {
                "images": len(rows[k]),
                "ids": rows[k].identity.nunique(),
                "pairs": len(f),
                "positive": int(f.same.sum()),
            }
            for k, f in pairs.items()
        },
    }
    for role, f in pairs.items():
        f.to_csv(path / role / "scores.csv", index=False)
    partitions.to_csv(path / "partitions.csv", index=False)
    (path / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(kind, "calibration choice", best_cal, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    for species in (TURTLE, SALAMANDER):
        fit(species)
