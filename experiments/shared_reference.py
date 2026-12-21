"""Use a labelled gallery as soft pair evidence for mixed-view salamander identification."""
import json

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import adjusted_rand_score, average_precision_score
from sklearn.preprocessing import normalize

from experiments.graphs import OUT, ROOT
from experiments.local_reference import load, pool, episode, spot_baseline
from experiments.reference_gallery import hidden_labels
from experiments.pattern_clusters import audit

DEST = OUT/'67_shared_reference'
CUTS = np.r_[np.arange(.10,1.,.05),.97,.99,.999,1.01]


def direct_features(rows, matrices, ids):
    a,b = np.triu_indices(len(ids),1)
    orient = rows.loc[ids].orientation.fillna('').to_numpy()
    view = orient[a]==orient[b]
    columns = [view,view & (orient[a]=='top'),view & (orient[a]=='right')]
    q = rows.index.get_indexer(ids)
    for matrix in matrices:
        sim = matrix[np.ix_(q,q)].copy()
        np.fill_diagonal(sim,-np.inf)
        near = np.partition(sim,-5,axis=1)[:,-5]
        columns.extend((sim[a,b], sim[a,b]-np.maximum(near[a],near[b])))
    return np.column_stack(columns).astype('f'), a,b,view


def support_columns(pool_scores, a, b):
    result = []
    for scores in pool_scores:
        rival = np.partition(scores,-2,axis=1)[:,-2:]
        first = scores.argmax(axis=1)
        # A class compared to its strongest alternative on this particular photo.
        contrast = scores-rival[:,1,None]
        contrast[np.arange(len(scores)),first] = rival[:,1]-rival[:,0]
        # Scale a score range by variation across gallery classes for this photo.
        scale = np.maximum(scores.std(axis=1,keepdims=True),.025)
        posterior = normalize(np.exp(np.clip(2*(scores-rival[:,1,None])/scale,-50,0)))
        affinity = posterior@posterior.T
        shared = np.empty((len(a),2),dtype='f')
        for start in range(0,len(a),1500):
            batch = slice(start,start+1500)
            for col,data in enumerate((scores,contrast)):
                shared[batch,col] = np.minimum(data[a[batch]],data[b[batch]]).max(axis=1)
        result.extend((shared[:,0],shared[:,1],affinity[a,b],(first[a]==first[b]).astype('f')))
    return np.column_stack(result)


def inputs(rows, matrices, q, ref, hidden, direct):
    if direct:
        return direct_features(rows, matrices, q)[0]
    local,a,b,_ = direct_features(rows,matrices,q)
    labels,scores = pool(rows,matrices,q,ref)
    keep = ~np.isin(labels,hidden)
    return np.column_stack((local,support_columns([s[:,keep] for s in scores],a,b)))


def union_once(base, sim, cut):
    raw = base.to_numpy(dtype=object)
    labels, index = np.unique(raw,return_inverse=True)
    a,b = np.where(np.triu(sim>=cut,1))
    crossing = index[a]!=index[b]
    a,b = a[crossing],b[crossing]
    sizes = np.bincount(index)
    # Edges are kept per group pair; require two distinct endpoints on both sides when possible.
    groups = {}
    for p in np.argsort(-sim[a,b],kind='stable'):
        i,j = a[p],b[p]
        g,h = index[i],index[j]
        if sizes[g]*sizes[h]>36:
            continue
        if g>h:
            g,h,i,j = h,g,j,i
        groups.setdefault((g,h),[]).append((i,j,sim[i,j]))
    proposals = []
    for (g,h), edges in groups.items():
        i,j,score = edges[0]
        if min(sizes[g],sizes[h])>1:
            candidates = [s for u,v,s in edges[1:] if u!=i and v!=j]
            if not candidates:
                continue
            score = max(candidates)
        proposals.append((score,g,h))
    mapping = np.arange(len(labels))
    used = set()
    for _,g,h in sorted(proposals,reverse=True):
        if g not in used and h not in used:
            mapping[h] = g
            used.update((g,h))
    return labels[mapping[index]]


def fit_parts(rows, raw, matrices, splits, direct):
    fit,cal = splits['fit'],splits['cal']
    xs,ys = [],[]
    for seed in range(671,675):
        q,refs = episode(fit,rows,seed)
        x = inputs(rows,matrices,q,cal.union(refs),[],direct)
        y = rows.loc[q].identity.to_numpy()
        i,j = np.triu_indices(len(q),1)
        xs.append(x)
        ys.append(y[i]==y[j])
    y = np.concatenate(ys)
    model = HistGradientBoostingClassifier(max_iter=70,max_leaf_nodes=9,min_samples_leaf=40,
                                           l2_regularization=7,early_stopping=False,random_state=67)
    model.fit(np.concatenate(xs),y,sample_weight=np.where(y,1.,min(1.,8*y.mean())))
    scores = []
    for seed in range(681,685):
        q,refs = episode(cal,rows,seed)
        refs = fit.union(refs)
        base = spot_baseline(rows,raw,q,refs)
        sim = probabilities(model,inputs(rows,matrices,q,refs,[],direct),len(q))
        tree = linkage(squareform(1-sim,checks=False),method='average')
        truth = rows.loc[q].identity
        for cut in CUTS:
            merged = union_once(base,sim,cut)
            predicted = fcluster(tree,1-cut,criterion='distance')
            scores.extend([(seed,cut,'merge',adjusted_rand_score(truth,merged)),
                           (seed,cut,'full',adjusted_rand_score(truth,predicted))])
    trials = pd.DataFrame(scores,columns=['seed','cut','stage','ari'])
    cuts = {}
    for stage,g in trials.groupby('stage'):
        avg = g.groupby('cut').ari.mean()
        cuts[stage] = float(avg[avg>=avg.max()-.001].index.max())
    return model,cuts,trials


def probabilities(model,x,n):
    sim = np.eye(n,dtype='f')
    a,b = np.triu_indices(n,1)
    sim[a,b] = sim[b,a] = model.predict_proba(x)[:,1]
    return sim


def main():
    rows,raw,matrices = load()
    splits = {k:pd.Index(g.image_id) for k,g in pd.read_csv(ROOT/'experiments/salamander_unordered/split.csv').groupby('role')}
    earlier = OUT/'65_local_reference'
    bases = {k:pd.read_csv(earlier/f'{k}_spots_all.csv',dtype={'base':str}).set_index('image_id').base
             for k in ('common','extra','test')}
    train = rows.index[rows.split.eq('train')]
    refs = train.difference(bases['common'].index.union(bases['extra'].index))
    records, cal_tables = [],[]
    for method in ('direct','bridge'):
        direct = method=='direct'
        model,cuts,trials = fit_parts(rows,raw,matrices,splits,direct)
        cal_tables.append(trials.assign(method=method))
        print(method,cuts,flush=True)
        for part,base in bases.items():
            q = base.index
            truth = None if part=='test' else rows.loc[q].identity.to_numpy()
            cases = {'all':[]}
            if truth is not None:
                cases['unknown'] = np.unique(truth)
                cases.update({f'mixed{i}':hidden_labels(truth,905+i) for i in range(4)})
            a,b = np.triu_indices(len(q),1)
            ori = rows.loc[q].orientation.to_numpy()
            cross = (ori[a]!=ori[b]) & np.isin(ori[a],['top','right']) & np.isin(ori[b],['top','right'])
            for case,hidden in cases.items():
                if method=='bridge' or case=='all':
                    x = inputs(rows,matrices,q,train if part=='test' else refs,hidden,direct)
                    sim = probabilities(model,x,len(q))
                    tree = linkage(squareform(1-sim,checks=False),method='average')
                    resolved = {'merge':union_once(base,sim,cuts['merge']),
                                'full':fcluster(tree,1-cuts['full'],criterion='distance')}
                save = pd.DataFrame({'base':base,**resolved},index=q)
                save.to_csv(DEST/f'{part}_{method}_{case}.csv',index_label='image_id')
                for stage,p in resolved.items():
                    stats = audit(base.to_numpy(),np.asarray(p),truth)
                    if truth is not None:
                        matched = truth[a]==truth[b]
                        stats['delta'] = stats['ari']-adjusted_rand_score(truth,base)
                        stats['cross_ap'] = average_precision_score(matched[cross],sim[a[cross],b[cross]])
                        stats['pair_ap'] = average_precision_score(matched,sim[a,b])
                        before = base.to_numpy()[a]==base.to_numpy()[b]
                        after = np.asarray(p)[a]==np.asarray(p)[b]
                        stats['cross_added'] = int((cross & ~before & after).sum())
                        stats['cross_correct_added'] = int((cross & matched & ~before & after).sum())
                    records.append(dict(method=method,part=part,case=case,stage=stage,cut=cuts[stage],**stats))
    table = pd.DataFrame(records)
    pd.concat(cal_tables).to_csv(DEST/'calibration.csv',index=False)
    table.to_csv(DEST/'evaluation.csv',index=False)
    decisions = []
    for (method,stage), frame in table.groupby(['method','stage']):
        mix = frame[frame.case.str.startswith('mixed')]
        common,extra = [mix[mix.part.eq(k)] for k in ('common','extra')]
        unknown = frame.query("part=='common' and case=='unknown'").iloc[0]
        test = frame.query("part=='test'").iloc[0]
        base_pairs = sum(n*(n-1)//2 for n in bases['test'].value_counts())
        ratio = (base_pairs+test.added-test.removed)/base_pairs
        precision = common.correct_added.sum()/max(1,common.added.sum())
        gain,extra_gain = common.delta.mean(),extra.delta.mean()
        wins = (common.delta>0).sum()
        eligible = wins>=3 and unknown.delta>=-.002 and test.added+test.removed>0
        if stage=='full':
            eligible &= gain>=.01 and extra_gain>=.005 and .55<=ratio<=1.45
        else:
            eligible &= gain>=.002 and extra_gain>0 and precision>=.80
        decisions.append(dict(method=method,stage=stage,wins=int(wins),mean_delta=gain,extra_delta=extra_gain,
                              unknown_delta=unknown.delta,added_precision=precision,test_pair_ratio=ratio,eligible=bool(eligible)))
    (DEST/'decisions.json').write_text(json.dumps(decisions,indent=2)+'\n')
    print(pd.DataFrame(decisions).to_string(index=False),flush=True)


if __name__ == '__main__':
    main()
