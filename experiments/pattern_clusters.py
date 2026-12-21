"""Fit two same-view pair verifiers and apply matched repairs to salamander groups."""
import ctypes
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score, average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, normalize

from experiments.graphs import META, OUT, ROOT
from experiments.straighten_pattern import DEST


def ribbon_similarity(patterns, a, b):
    with tempfile.TemporaryDirectory() as work:
        lib = Path(work)/'pattern.so'
        subprocess.run(['g++', '-O3', '-std=c++17', '-fopenmp', '-shared', '-fPIC',
                        str(DEST/'pattern_distance.cpp'), '-o', str(lib)], check=True)
        func = ctypes.CDLL(str(lib)).evaluate
        ptr = np.ctypeslib.ndpointer
        func.argtypes = [ptr(np.float32, flags='C_CONTIGUOUS'), ptr(np.int32, flags='C_CONTIGUOUS'),
                         ptr(np.int32, flags='C_CONTIGUOUS'), ctypes.c_int, ptr(np.float32, flags='C_CONTIGUOUS')]
        features = np.empty((len(a), 2), dtype='f')
        func.restype = None
        func(patterns, a.astype('i'), b.astype('i'), len(a), features)
    return -features


def pair_data():
    parts = pd.read_csv(ROOT/'experiments/salamander_unordered/split.csv').set_index('image_id')
    table = META.loc[parts.index].join(parts.role.rename('part'))
    labels = [set(table[table.part.eq(k)].identity.dropna()) for k in ('fit','cal','eval')]
    assert all(labels[i].isdisjoint(labels[j]) for i,j in [(0,1),(1,2),(0,2)])
    emb = []
    for path, names in [(OUT/'62_reference_gallery/salamander/miew.npz', ['vectors']),
                        (OUT/'60_species_lora/salamander/vectors.npz', ['frozen', 'adapted'])]:
        with np.load(path) as data:
            pos = pd.Index(data['image_id']).get_indexer(table.index)
            assert (pos >= 0).all()
            emb.extend(normalize(data[name][pos]) for name in names)
    with np.load(DEST/'ribbons.npz') as data:
        pos = pd.Index(data['image_id']).get_indexer(table.index)
        assert (pos >= 0).all() and data['valid'][pos].all()
        raw = data['patterns'][pos]
    means = raw.mean(axis=(1,2))
    spread = raw.std(axis=(1,2))
    ribbons = np.ascontiguousarray((raw-means[:,None,None])/np.maximum(.08,spread[:,None,None]))
    a,b = np.triu_indices(len(table),1)
    view = table.orientation.to_numpy()
    part = table.part.to_numpy()
    keep = (part[a]==part[b]) & (view[a]==view[b]) & np.isin(view[a],['top','right'])
    a,b = a[keep],b[keep]
    all_pairs = pd.DataFrame({'a':table.index[a], 'b':table.index[b], 'view':view[a], 'part':part[a]})
    for name,v in zip(('miew','frozen','lora'),emb,strict=True):
        sim = v@v.T
        all_pairs[name] = sim[a,b]
    all_pairs[['elastic','rigid']] = ribbon_similarity(ribbons,a,b)
    all_pairs['density'] = -np.abs(means[a]-means[b])
    all_pairs['contrast'] = -np.abs(spread[a]-spread[b])
    y = table.identity.to_numpy()
    all_pairs['match'] = np.where(part[a]=='test', np.nan, (y[a]==y[b]).astype(float))
    return table, all_pairs


def calibrate(cal):
    ranked = cal.sort_values('score',ascending=False)
    precision = ranked.match.cumsum() / np.arange(1,len(ranked)+1)
    keep = (precision>=.97) & (ranked.match.cumsum()>=10) & ~ranked.score.duplicated(keep='last')
    merge = float(ranked.score[keep].min()) if keep.any() else 1.01
    return dict(merge=merge, floor=float(cal.loc[cal.match.eq(1),'score'].quantile(.05)))


def repair(original, views, pairs, config):
    idx = original.index
    a,b = idx.get_indexer(pairs.a),idx.get_indexer(pairs.b)
    assert min(a.min(),b.min()) >= 0
    sim = np.zeros((len(idx),len(idx)))
    sim[a,b] = sim[b,a] = pairs.score
    labels = original.to_numpy().copy()
    for g, members in original.groupby(original).indices.items():
        if len(members)<2:
            continue
        v = np.unique(views[members])
        if len(v)!=1 or v[0] not in config:
            continue
        sub = sim[np.ix_(members,members)]
        tree = linkage(squareform(1-sub,checks=False),method='average')
        pieces = fcluster(tree,1-config[v[0]]['floor'],criterion='distance')
        if len(set(pieces))>1:
            labels[members] = [f'{g}_part_{j}' for j in pieces]
    split = labels.copy()
    used = set()
    for p in pairs.sort_values('score',ascending=False).itertuples():
        threshold = config[p.view]['merge']
        if p.score < threshold:
            continue
        i,j = idx.get_loc(p.a),idx.get_loc(p.b)
        left,right = labels[i],labels[j]
        if left==right or left in used or right in used:
            continue
        one,two = np.flatnonzero(labels==left),np.flatnonzero(labels==right)
        if len(one)*len(two)>64 or np.any(views[one]!=p.view) or np.any(views[two]!=p.view):
            continue
        if min(len(one),len(two))>1:
            corroboration = sim[np.ix_(one,two)]>=threshold
            if min(corroboration.any(0).sum(),corroboration.any(1).sum())<2:
                continue
        labels[two] = left
        used.update((left,right))
    return split,labels


def audit(base, pred, y):
    a,b = np.triu_indices(len(base),1)
    old = base[a]==base[b]
    new = pred[a]==pred[b]
    add,drop = new & ~old, old & ~new
    out = dict(groups=len(set(pred)),added=int(add.sum()),removed=int(drop.sum()))
    if y is not None:
        match = y[a]==y[b]
        wanted = (add & match) | (drop & ~match)
        out.update(ari=adjusted_rand_score(y,pred),correct_added=int((add & match).sum()),
                   wrong_removed=int((drop & ~match).sum()), beneficiaries=len(set(y[a[wanted]])|set(y[b[wanted]])))
    return out


def main():
    table,edges = pair_data()
    old = OUT/'60_species_lora'
    parent = pd.read_csv(old/'autonomous.csv').set_index('image_id').cluster
    base = pd.read_csv(old/'salamander/common_clusters.csv').set_index('image_id').frozen_base.astype(str)
    test = parent.loc[table.index[table.part.eq('test')]]
    records, checks, rules = [], [], {}
    for variant, columns in [('embeddings', ['miew','frozen','lora']),
                             ('pattern', ['miew','frozen','lora','elastic','rigid','density','contrast'])]:
        rules[variant] = {}
        predictions = []
        for view,group in edges.groupby('view'):
            train = group[group.part.eq('fit')]
            model = make_pipeline(StandardScaler(), LogisticRegression(C=.5, max_iter=500))
            model.fit(train[columns], train.match)
            p = group.assign(score=model.predict_proba(group[columns])[:,1])
            cal = p[p.part.eq('cal')]
            rule = calibrate(cal)
            rules[variant][view] = rule
            for role in ['cal','eval']:
                subset = p[p.part.eq(role)]
                checks.append(dict(variant=variant,view=view,role=role,pairs=len(subset),positive=int(subset.match.sum()),
                                   ap=average_precision_score(subset.match,subset.score),
                                   accepted=int((subset.score>=rule['merge']).sum())))
            predictions.append(p)
        scored = pd.concat(predictions,ignore_index=True)
        for role,original in [('eval',base),('test',test)]:
            obs = table.loc[original.index]
            truth = obs.identity.to_numpy() if role=='eval' else None
            sub, full = repair(original, obs.orientation.to_numpy(), scored[scored.part.eq(role)],rules[variant])
            assignments = pd.DataFrame({'base':original,'split':sub,'repaired':full},index=original.index)
            assignments.to_csv(DEST/f'{role}_{variant}.csv')
            for stage in assignments:
                records.append(dict(variant=variant,role=role,stage=stage,
                                    **audit(original.to_numpy(),assignments[stage].to_numpy(),truth)))
    pd.DataFrame(checks).to_csv(DEST/'pair_quality.csv',index=False)
    (DEST/'thresholds.json').write_text(json.dumps(rules,indent=2)+'\n')
    result = pd.DataFrame(records)
    result.to_csv(DEST/'evaluation.csv',index=False)
    print(result.to_string(index=False),flush=True)


if __name__ == '__main__':
    main()
