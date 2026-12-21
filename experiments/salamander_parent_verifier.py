"""Recalibrate the archived unordered visual veto on the opposite identities."""
import cv2
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiments.hsu_reproduction.data import DATA, SALAMANDER
from experiments.salamander_boundary.run import VISUAL, retrieval_pairs, visual_features
from experiments.salamander_unordered import run as unordered
from experiments.graphs import ROOT
from experiments.salamander_full_parent import DEST, SOURCE


def folds():
    table = pd.read_csv(SOURCE/'pattern_fit.csv.gz')
    original = pd.read_csv(unordered.OUT/'split.csv')
    calibration = {'original':{k:pd.Index(group.image_id) for k,group in original.groupby('role')}}
    for role, panel in table.groupby('role'):
        calibration[role] = {k:pd.Index(g.image_id) for k,g in panel.groupby('stage')}
    return calibration


def inputs():
    hashes = pd.read_csv(ROOT/'outputs/salamander_ablation/mask_qc.csv', usecols=['image_id','source_sha256'])
    rows = pd.read_csv(DATA/'metadata.csv').query('dataset == @SALAMANDER').merge(hashes, validate='one_to_one')
    rows = rows.sort_values('source_sha256').reset_index(drop=True)
    rows['date'] = ''
    return rows, unordered.full_similarity(rows)


def positions(rows, keys):
    indices = pd.Index(rows.image_id).get_indexer(keys)
    assert np.min(indices) >= 0
    return np.sort(indices)


def cached_features(rows, sim, pairs):
    path = DEST/'registration.csv'
    if not path.exists():
        seed = pd.concat([pd.read_csv(unordered.OUT/f'{k}_features.csv') for k in ('fit','cal','eval','test')])
        seed = seed.drop_duplicates(['i','j'])
        assert np.allclose(sim[seed.i,seed.j], seed.global_score, atol=1e-4)
        seed.to_csv(path, index=False)
    return visual_features(rows, sim, set(pairs), path).loc[pairs].reset_index()


def verifier(rows, sim, role, design):
    ix = positions(rows, design['fit'])
    edges = cached_features(rows, sim, retrieval_pairs(ix,sim))
    identities = rows.identity.to_numpy()
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    model.fit(edges[VISUAL], identities[edges.i] == identities[edges.j])
    ix = positions(rows, design['cal'])
    positives = cached_features(rows, sim, unordered.within_groups(identities[ix], ix))
    matched = positives[positives.registered.eq(1)]
    floor = float(model.predict_proba(matched[VISUAL])[:,1].min()) if len(matched)>=20 else 0.
    print(role, len(matched), floor, flush=True)
    return model, floor


def apply(rows, sim, before, model, floor):
    indices = positions(rows, before.index)
    index = pd.Index(rows.image_id.iloc[indices], name='image_id')
    labels = before.loc[index].to_numpy()
    edges = cached_features(rows, sim, unordered.within_groups(labels, indices))
    veto = edges.registered.eq(1) & (model.predict_proba(edges[VISUAL])[:,1] < floor)
    loc = pd.Index(indices)
    edges = edges.assign(i=loc.get_indexer(edges.i), j=loc.get_indexer(edges.j), score=~veto)
    return pd.Series(unordered.clusters(len(indices),edges,1), index=index).loc[before.index].astype(str)


if __name__ == '__main__':
    cv2.setNumThreads(1)
    cv2.setRNGSeed(49)
    rows, sim = inputs()
    for role, design in folds().items():
        verifier(rows,sim,role,design)
