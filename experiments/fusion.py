"""Combine frozen visual similarity matrices, labelled gallery support and encounter cues."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import adjusted_rand_score, average_precision_score
from sklearn.preprocessing import normalize

from experiments import graphs

OUT = Path(__file__).resolve().parent
OLD = OUT.parent / "outputs"


def matrix_for(rows, ids, path):
    index = pd.Index(rows).get_indexer(ids)
    assert np.all(index >= 0)
    return np.asarray(np.load(path, mmap_mode="r")[np.ix_(index, index)], dtype=np.float32)


def sources(kind, ids, banks):
    result = {}
    for name, bank in zip(("mega", "miew", "dino"), banks, strict=True):
        vectors = normalize(np.stack([bank[i] for i in ids]))
        result[name] = vectors @ vectors.T
    if kind == "salamander":
        base = OLD / "salamander_ablation"
        order = pd.read_csv(base / "input_rows.csv").image_id
        for pattern in ("C_sam_local", "D_spots_local"):
            path, = (base / "pair_scores").glob(pattern + "-*/scores.npy")
            result[pattern] = matrix_for(order, ids, path)
        result["head"] = matrix_for(order, ids, OLD / "salamander_head_lightglue/head_validation_scores.npy")
    else:
        for directory in ("lynx_finetune", "lynx_strong_augmentation"):
            base = OLD / directory
            rows = pd.read_csv(base / "frozen_rows.csv")
            pos = pd.Index(rows.image_id).get_indexer(ids)
            assert np.all(pos >= 0)
            x = normalize(np.load(base / "evaluated_embeddings.npy", mmap_mode="r")[pos])
            result[directory] = x @ x.T
        base = OLD / "lynx_wildfusion"
        path, = (base / "pair_scores").glob("*/scores.npy")
        result["aliked"] = matrix_for(pd.read_csv(base / "frozen_rows.csv").image_id, ids, path)
    return result


def pair_features(ids, gallery, matrices, date):
    n = len(ids)
    a, b = np.triu_indices(n, 1)
    result = []
    order = np.argsort(graphs.META.loc[gallery, "identity"].to_numpy(), kind="stable")
    labels = graphs.META.loc[gallery[order], "identity"].to_numpy()
    starts = np.r_[0, np.flatnonzero(labels[1:] != labels[:-1]) + 1]
    frame = graphs.META.loc[ids]
    view = frame.orientation.fillna("unknown").to_numpy()
    for matrix in matrices.values():
        direct = matrix[:n, :n].copy()
        refs = matrix[:n, n:]
        np.fill_diagonal(direct, -np.inf)
        if not (np.isfinite(direct[a,b]).all() and np.isfinite(refs).all()):
            raise ValueError("Missing query or gallery score")
        cls = np.maximum.reduceat(refs[:,order], starts, axis=1)
        top = cls.argmax(axis=1)
        best = cls.max(axis=1)
        second = np.partition(cls,-2,axis=1)[:,-2]
        cross = np.minimum(cls[a,top[b]], cls[b,top[a]])
        nearest = np.partition(direct, -4, axis=1)[:,-4]
        val = direct[a,b]
        result.extend([val, val-np.maximum(nearest[a], nearest[b]), cross,
                       np.minimum(best[a],best[b]), np.maximum(best[a],best[b]),
                       np.minimum(best[a]-second[a],best[b]-second[b]), top[a]==top[b]])
        # A reference identity can support both images using different reference views.
        shared = np.full(len(a), -np.inf, np.float32)
        for start in range(0,len(a),2048):
            idx = slice(start,start+2048)
            shared[idx] = np.minimum(cls[a[idx]],cls[b[idx]]).max(axis=1)
        result.append(shared)
    result.extend([view[a]==view[b], (view[a]=="unknown") | (view[b]=="unknown")])
    if date:
        days = frame.date.fillna("").to_numpy()
        result.append((days[a]!="") & (days[a]==days[b]))
    return np.column_stack(result).astype(np.float32), a, b


def classify(features, targets):
    pos = targets.mean()
    model = HistGradientBoostingClassifier(max_iter=125, max_leaf_nodes=9,
        l2_regularization=7, min_samples_leaf=24, early_stopping=False, random_state=56)
    return model.fit(features, targets, sample_weight=np.where(targets, 1., min(1.,8*pos)))


def group_predictions(scores, method, cuts):
    scores = (scores + scores.T) / 2
    distance = np.clip(1.-scores,0.,1.)
    tree = linkage(squareform(distance,checks=False), method=method)
    return [fcluster(tree,1.-cut,criterion="distance") for cut in cuts]


def fit_run(kind, extension=None, use_date=True):
    ev, cal, gal, banks = graphs.read(kind)
    assert not(set(cal)&set(ev) or set(gal)&set(ev) or set(gal)&set(cal))
    gids = graphs.META.loc[cal, "identity"]
    assert set(gids).isdisjoint(graphs.META.loc[ev,"identity"])
    def data(ids):
        all_ids = np.r_[ids,gal]
        matrices = sources(kind,all_ids,banks)
        if extension:
            matrices.update(extension(kind,all_ids))
        return pair_features(ids,gal,matrices,use_date and kind=="salamander")
    x,a,b = data(cal)
    folds = np.full(len(cal),-1)
    for f,group in graphs.episodes(cal,kind):
        folds[pd.Index(cal).get_indexer(group)] = f
    assert (folds >= 0).all()
    y = gids.to_numpy()
    targets = y[a]==y[b]
    cuts = np.arange(.05,.96,.025)
    results = []
    for f in range(3):
        keep = (folds[a]!=f)&(folds[b]!=f)
        test = (folds[a]==f)&(folds[b]==f)
        classifier = classify(x[keep],targets[keep])
        scores = np.zeros((len(cal),len(cal)),np.float64)
        scores[a[test],b[test]] = classifier.predict_proba(x[test])[:,1]
        scores += scores.T
        part = folds==f
        for method in ["average","single","complete"]:
            for cut,pred in zip(cuts,group_predictions(scores[np.ix_(part,part)],method,cuts),strict=True):
                results.append(dict(fold=f,method=method,cut=cut,ari=adjusted_rand_score(y[part],pred)))
    sweep = pd.DataFrame(results)
    means = sweep.groupby(["method","cut"]).ari.mean()
    method,cut = means.idxmax()
    classifier = classify(x,targets)
    x,a,b = data(ev)
    pred = classifier.predict_proba(x)[:,1]
    scores = np.zeros((len(ev),len(ev)))
    scores[a,b] = pred
    scores += scores.T
    clusters, = group_predictions(scores,method,[cut])
    truth = graphs.META.loc[ev,"identity"].to_numpy()
    same = truth[a]==truth[b]
    joined = clusters[a]==clusters[b]
    metrics = dict(method=method,cut=float(cut),cal_ari=float(means.max()),
        ari=adjusted_rand_score(truth,clusters),ap=average_precision_score(same,pred),
        correct_pairs=int((joined&same).sum()), false_pairs=int((joined&~same).sum()),
        missed_pairs=int((~joined&same).sum()), calibration=len(cal),holdout=len(ev),gallery=len(gal))
    return metrics, pd.DataFrame(dict(image_id=ev,cluster=clusters)), sweep


def save(folder, kind, output):
    folder.mkdir(parents=True,exist_ok=True)
    metrics,pred,sweep = output
    (folder/f"{kind}_metrics.json").write_text(json.dumps(metrics,indent=2)+"\n")
    pred.to_csv(folder/f"{kind}_holdout.csv",index=False)
    sweep.to_csv(folder/f"{kind}_calibration.csv",index=False)
    print(kind,metrics,flush=True)


if __name__=="__main__":
    for kind in ("lynx","salamander"):
        save(OUT/"56_fusion",kind,fit_run(kind))
