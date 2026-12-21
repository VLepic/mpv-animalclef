"""Protect connectivity of recurring animals while testing the purity of large dorsal groups."""
import json

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage
from scipy.sparse.csgraph import connected_components
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiments import salamander_same_partition as prior
from experiments.graphs import META,OUT
from experiments.salamander_connected_training import DEST,STRESS,designs
from experiments.salamander_large_dorsal import COLS
from experiments.salamander_mixed_vote import prepare

QUANTILES = (.02,.05,.10)


def context(required,extra,seed):
    pool = extra[META.orientation.loc[extra].eq('top')].difference(required)
    rng = np.random.default_rng(seed)
    needed = 391-len(required)
    assert 0<=needed<=len(pool)
    return required.union(rng.choice(pool,needed,replace=False)).sort_values()


def matrix(index,model,ids,features):
    f = prior.feature_table(index,ids,features)
    a,b = np.triu_indices(len(index),1)
    p = model.predict_proba(f[COLS])[:,1]
    result = np.eye(len(index),dtype=float)
    result[a,b] = result[b,a] = p
    return result


def topology(scores):
    a,b = np.triu_indices(len(scores),1)
    return 1-float(linkage(1-scores[a,b],method='single')[-1,2])


def partition(scores,raw,cutoffs,q):
    keep = raw>=24
    for fold,p in scores.items():
        keep |= p>=cutoffs[fold,q]
    return connected_components(keep,directed=False)[1]


def measure(group,part,known,panel,ident,q):
    a,b = np.triu_indices(len(group),1)
    edited = part[a]!=part[b]
    record = dict(panel=panel,group=str(ident),q=q,photos=len(group),pairs=len(a),after_clusters=len(set(part)),
                  removed=int(edited.sum()),largest=int(np.bincount(part).max()))
    pairs = pd.DataFrame(dict(panel=panel,group=str(ident),q=q,a=group[a],b=group[b],removed=edited))
    if known:
        y = META.identity.loc[group].to_numpy(dtype=str)
        day = pd.to_datetime(META.date.loc[group]).dt.year
        yy = day.fillna(-1).to_numpy()
        between = (yy[a]!=yy[b])&(yy[a]>=0)&(yy[b]>=0)
        t = y[a]==y[b]
        pairs['same'] = t
        pairs['between_years'] = between
        record.update(identities=len(set(y)),true_pairs=int(t.sum()),lost=int((t&edited).sum()),
                      different_pairs=int((~t).sum()),correct_removed=int((~t&edited).sum()),
                      between_years=int((t&between).sum()),lost_between_years=int((t&between&edited).sum()))
    return record,pairs


def main():
    design,control,target = designs()
    chosen = pd.read_csv(STRESS/'selected_groups.csv',dtype={'cluster':str})
    parents,groups = {},{}
    for r in chosen.itertuples():
        source = pd.read_csv(DEST/f'{r.panel}_stages.csv',dtype={'density107':str}).set_index('image_id').density107
        q = pd.Index(np.fromstring(r.members,sep=',',dtype=int))
        parents[r.panel] = source
        groups[r.panel] = {}
        for label,group in source.groupby(source).groups.items():
            if len(group.intersection(q)):
                # Evaluate only intact target subgroups, with known identity exclusivity.
                if len(group)>=12 and set(group).issubset(q):
                    groups[r.panel][label] = group
    test = pd.read_csv(OUT/'148_salamander_joint_ari/test_density107.csv').set_index('image_id').after
    parents['test'] = test
    groups['test'] = {k:v for k,v in test.groupby(test).groups.items() if len(v)>=12 and META.orientation.loc[v].eq('top').all()}
    assert len(groups['test'])==1 and len(next(iter(groups['test'].values())))==52
    control_top = control[META.orientation.loc[control].eq('top')]
    dev = design['fold0']['cal'].union(design['fold0']['fit'])
    control_idx = context(control_top,dev,15120)
    rankings = {k:p.index[META.orientation.loc[p.index].eq('top')] for k,p in parents.items()}
    rankings['control'] = control_idx
    groups['control'] = {k:v for k,v in META.loc[control_top].groupby('identity').groups.items() if len(v)>=2}
    assert set(META.identity.loc[target]).isdisjoint(groups['control'])
    ids,features = prepare()
    rows,raw,_ = prior.load()
    assert ids.equals(rows.index)
    scores = {k:{} for k in rankings}
    cutoff,cal_records = {},[]
    with np.load(DEST/'adapted.npz') as data:
        loc = pd.Index(data['ids']).get_indexer(ids)
        assert loc.min()>=0
        for num,(fold,s) in enumerate(design.items()):
            v = data[fold][loc]
            features['adapted'] = v@v.T
            fit = s['fit'][META.orientation.loc[s['fit']].eq('top')]
            train = prior.feature_table(fit,ids,features)
            y = META.identity.loc[fit].to_numpy()
            a,b = np.triu_indices(len(y),1)
            model = make_pipeline(StandardScaler(),LogisticRegression(C=.3,max_iter=500)).fit(train[COLS],y[a]==y[b])
            cal = s['cal'][META.orientation.loc[s['cal']].eq('top')]
            index = context(cal,fit,15110+num)
            pc = matrix(index,model,ids,features)
            floors = []
            for name,group in META.loc[cal].groupby('identity').groups.items():
                if len(group)>=2:
                    ix = index.get_indexer(group)
                    threshold = topology(pc[np.ix_(ix,ix)])
                    floors.append(threshold)
                    cal_records.append(dict(fold=fold,identity=name,photos=len(group),floor=threshold))
            for q in QUANTILES:
                cutoff[fold,q] = float(np.quantile(floors,q,method='lower'))
            for name,ix in rankings.items():
                scores[name][fold] = matrix(ix,model,ids,features)
    pd.DataFrame(cal_records).to_csv(DEST/'recurrence_calibration.csv',index=False)
    pd.DataFrame([dict(fold=f,q=q,cut=t) for (f,q),t in cutoff.items()]).to_csv(DEST/'thresholds.csv',index=False)
    records,edges = [],[]
    for name,panel in rankings.items():
        output = parents[name].to_frame('before') if name in parents else None
        for q in QUANTILES:
            if output is not None:
                output[str(q)] = output.before.copy()
            for group_name,group in groups[name].items():
                ix,pos = panel.get_indexer(group),ids.get_indexer(group)
                assert min(ix.min(),pos.min())>=0
                sub = {k:p[np.ix_(ix,ix)] for k,p in scores[name].items()}
                part = partition(sub,raw[np.ix_(pos,pos)],cutoff,q)
                score,pairs = measure(group,part,name!='test',name,group_name,q)
                records.append(score)
                edges.append(pairs)
                if output is not None and len(set(part))>1:
                    main_label = np.bincount(part).argmax()
                    output.loc[group,str(q)] = [str(group_name) if c==main_label else f'{group_name}_opak151_{c}' for c in part]
        if output is not None:
            output.to_csv(DEST/f'{name}_predictions.csv')
    stats = pd.DataFrame(records)
    stats.to_csv(DEST/'evaluation.csv',index=False)
    all_edges = pd.concat(edges,ignore_index=True)
    all_edges.to_csv(DEST/'pair_decisions.csv.gz',index=False)
    selected = all_edges[all_edges.q.eq(.05)]
    e = selected[~selected.panel.isin(['test','control'])]
    # For overlaps, a wrong cut counts even if another panel retained the pair.
    u = e.groupby(['a','b']).agg(removed=('removed','any'),same=('same','first'))
    controls = stats[stats.panel.eq('control') & stats.q.eq(.05)]
    observed = stats[~stats.panel.isin(['test','control']) & stats.q.eq(.05)]
    rich = set(chosen[chosen['mode'].ne('uniform')].panel)
    ok = set(observed.loc[observed.correct_removed.gt(0),'panel']).issuperset(rich)
    removed = u[u.removed]
    cut_precision = (~removed.same.astype(bool)).mean() if len(removed) else 0
    retained = 1-u[u.same.astype(bool)].removed.mean() if u.same.any() else 0
    control_retained = 1-controls.lost.sum()/controls.true_pairs.sum()
    connected = controls.after_clusters.eq(1).mean()
    ok = bool(ok and cut_precision>=.95 and retained>=.90 and len(controls)>=20 and control_retained>=.95 and connected>=.90
              and stats[stats.panel.eq('test') & stats.q.eq(.05)].removed.sum()>0)
    decision = dict(transfer_pass=ok,unique_removed=int(u.removed.sum()),unique_correct_cuts=int((u.removed & ~u.same.astype(bool)).sum()),
                    true_pairs=int(u.same.sum()),true_retained=int((~u.removed&u.same.astype(bool)).sum()),cut_precision=float(cut_precision),
                    control_identities=len(controls),connected_fraction=float(connected),control_pair_retention=float(control_retained))
    (DEST/'decision.json').write_text(json.dumps(decision,indent=2)+'\n')
    print(stats[(stats.q==.05)&(stats.panel!='control')].to_string(index=False),decision,flush=True)


if __name__=='__main__':
    main()
