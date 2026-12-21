"""Measure whether a large dorsal component contains evidence for one or many animals."""
import json

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage,fcluster
from scipy.sparse.csgraph import connected_components
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiments import salamander_same_partition as prior
from experiments.graphs import META,OUT
from experiments.salamander_consensus_predictions import HELD
from experiments import salamander_consensus_training as extra
from experiments import salamander_mixed_vote as mixed

DEST = OUT/'149_salamander_large_dorsal'
CHANNELS = [('matches',k) for k in (4,8,16)]+[('score',k) for k in (.005,.02,.08,.23,.5)]
CATEGORIES = ('same_day','same_era','cross_era','missing_date')
COLS = ['same_day','log_days','missing_day']+[c for n in prior.SETS['adapted'] for c in (n,n+'_margin')]


def profiles():
    orig = prior.splits()
    more,_ = extra.designs()
    routes = {}
    factors = {}
    for folder,defs in [(prior.DEST,orig),(extra.DEST,more)]:
        settings = json.loads((folder/('rules.json' if folder==prior.DEST else 'partition_rules.json')).read_text())
        for fold,split in defs.items():
            first = fold.split('_')[0]
            options = settings[fold]
            if folder==prior.DEST:
                options = options['adapted']
            factors[fold] = (folder,split,options['top'])
            for name in (HELD[first],HELD[first]+'_uniform',HELD[first]+'_neighbours'):
                routes.setdefault(name,[]).append(fold)
            if folder==prior.DEST:
                routes.setdefault('test',[]).append(fold)
    assert all(len(value)==3 for value in routes.values())
    return factors,routes


def parents(scenario):
    if scenario in ('test','new0','new1','holdout'):
        path = OUT/f'146_salamander_majority/{scenario}_predictions.csv'
    else:
        path = OUT/f'147_salamander_mixed_panels/{scenario}_predictions.csv'
    frame = pd.read_csv(path,dtype={'majority':str}).set_index('image_id')
    return frame.majority


def pair_fields(ix,global_ids,raw):
    a,b = np.triu_indices(len(ix),1)
    pos = global_ids.get_indexer(ix)
    assert pos.min()>=0
    day = META.date.loc[ix]
    year = pd.to_datetime(day).dt.year
    v = day.to_numpy()
    era = year.ge(2022).to_numpy()
    category = np.select([day.isna().to_numpy()[a]|day.isna().to_numpy()[b],v[a]==v[b],era[a]==era[b]],
                         ['missing_date','same_day','same_era'],default='cross_era')
    known = META.identity.loc[ix]
    y = known.fillna('').to_numpy()
    return pd.DataFrame(dict(a=ix[a],b=ix[b],matches=raw[pos[a],pos[b]],category=category,
                             labelled=known.notna().to_numpy()[a]&known.notna().to_numpy()[b],same=(y[a]==y[b])&(y[a]!='')))


def features(index, ids,matrices, raw):
    ix = index[META.orientation.loc[index].eq('top')]
    frame = prior.feature_table(ix,ids,matrices)
    return ix,frame[COLS],pair_fields(ix,ids,raw)


def detectors(fit,cal):
    rng = np.random.default_rng(149)
    specs = {}
    rows = []
    for category in CATEGORIES:
        f = fit[fit.category.eq(category)]
        eligible = []
        if f.same.any() and (~f.same).any():
            for field,cut in CHANNELS:
                hit = f[field].ge(cut)
                sensitivity = hit[f.same].mean()
                if sensitivity>=.5:
                    eligible.append((hit[~f.same].mean()/sensitivity,field,cut))
        field,cut = min(eligible)[1:] if eligible else ('matches',4)
        true = cal[cal.same & cal.category.eq(category)].copy()
        true['hit'] = true[field].ge(cut)
        true['identity'] = META.identity.loc[true.a].to_numpy()
        counts = true.groupby('identity').hit.agg(['sum','size'])
        lower = 0.
        if len(counts)>=8 and eligible:
            pick = rng.integers(len(counts),size=(2000,len(counts)))
            recall = counts['sum'].to_numpy()[pick].sum(1)/counts['size'].to_numpy()[pick].sum(1)
            lower = float(np.quantile(recall,.05))
        specs[category] = field,cut,.75*lower
        rows.append(dict(category=category,channel=field,cut=cut,fit_supported=bool(eligible),
                         identities=len(counts),positives=len(true),observed=true.hit.mean(),lower_used=.75*lower))
    return specs,rows


def bound(pairs,specs):
    total = 0.
    details = []
    for name,g in pairs.groupby('category'):
        field,cut,rate = specs[name]
        hits = int(g[field].ge(cut).sum())
        n = len(g)
        estimate = min(n,(hits+max(2,np.sqrt(n)))/rate) if rate else n
        total += estimate
        details.append(dict(category=name,pairs=n,hits=hits,rate=rate,estimate=estimate))
    return total,details


def model_outputs():
    ids,matrices = mixed.prepare()
    archive,raw,_ = prior.load()
    assert archive.index.equals(ids)
    factors,routes = profiles()
    base = {name:parents(name) for name in routes}
    output,settings = {},{}
    trace = []
    for fold,(folder,split,threshold) in factors.items():
        with np.load(folder/'adapted.npz') as data:
            pos = pd.Index(data['ids']).get_indexer(ids)
            assert pos.min()>=0
            x = data[fold][pos]
        matrices['adapted'] = x@x.T
        _,xf,fit = features(split['fit'],ids,matrices,raw)
        _,xc,cal = features(split['cal'],ids,matrices,raw)
        assert fit.labelled.all() and cal.labelled.all()
        model = make_pipeline(StandardScaler(),LogisticRegression(C=.3,max_iter=500)).fit(xf,fit.same)
        fit['score'] = model.predict_proba(xf)[:,1]
        cal['score'] = model.predict_proba(xc)[:,1]
        settings[fold],stats = detectors(fit,cal)
        trace.extend(dict(fold=fold,**item) for item in stats)
        for scenario,used in routes.items():
            if fold not in used:
                continue
            index = base[scenario].index
            known = META.identity.loc[index].dropna()
            assert set(known).isdisjoint(META.identity.loc[split['fit'].union(split['cal'])])
            ix,xt,evidence = features(index,ids,matrices,raw)
            evidence['score'] = model.predict_proba(xt)[:,1]
            tree = linkage(1-evidence.score.to_numpy(),method='average')
            labels = fcluster(tree,1-threshold,criterion='distance')
            a,b = np.triu_indices(len(ix),1)
            evidence['keep'] = labels[a]==labels[b]
            output[fold,scenario] = evidence
    return base,routes,output,settings,trace


def analyse(name,ids,scenario,folds,tables,specs):
    scores = []
    details = []
    for fold in folds:
        p = tables[fold,scenario]
        p = p[p.a.isin(ids)&p.b.isin(ids)]
        u,rows = bound(p,specs[fold])
        scores.append((p,u))
        details.extend(dict(scenario=scenario,group=name,fold=fold,**r) for r in rows)
    first = scores[0][0]
    assert len(first)==len(ids)*(len(ids)-1)//2
    keep = first.matches.ge(24).to_numpy(copy=True)
    for p,_ in scores:
        assert p[['a','b']].equals(first[['a','b']])
        keep |= p.keep.to_numpy()
    a,b = ids.get_indexer(first.a),ids.get_indexer(first.b)
    graph = np.eye(len(ids),dtype=bool)
    graph[a[keep],b[keep]] = True
    n,part = connected_components(graph,directed=False)
    removed = part[a]!=part[b]
    possible = max(s for _,s in scores)
    pass_cut = removed.any() and possible<=.25*removed.sum()
    known = first.labelled.to_numpy()
    truth = first.same.to_numpy()
    record = dict(scenario=scenario,group=name,photos=len(ids),pairs=len(first),subgroups=n,
                  largest=int(np.bincount(part).max()),removed=int(removed.sum()),upper_estimate=possible,
                  accepted=bool(pass_cut),known_images=int(META.identity.loc[ids].notna().sum()),
                  known_pairs=int(known.sum()),known_same=int(truth.sum()),
                  known_removed=int((known&removed).sum()),correct_removed=int((known&removed&~truth).sum()))
    result = pd.Series([f'{name}_149_{label}' for label in part],index=ids)
    return record,details,result


def main():
    base,routes,tables,specs,detector_log = model_outputs()
    pd.DataFrame(detector_log).to_csv(DEST/'detectors.csv',index=False)
    records,details,pure,edits = [],[],[],[]
    for name,parent in base.items():
        result = pd.DataFrame(dict(before=parent,protected=parent,proposed=parent))
        for group,ids in parent.groupby(parent).groups.items():
            if len(ids)<12 or not META.orientation.loc[ids].eq('top').all():
                continue
            record,log,labels = analyse(group,ids,name,routes[name],tables,specs)
            records.append(record)
            details.extend(log)
            known = ids[META.identity.loc[ids].notna()]
            a,b = np.triu_indices(len(known),1)
            y = META.identity.loc[known].to_numpy()
            pred = labels.loc[known].to_numpy()
            edits.append(pd.DataFrame(dict(panel=name,a=np.minimum(known[a],known[b]),b=np.maximum(known[a],known[b]),
                                           removed=pred[a]!=pred[b],same=y[a]==y[b])))
            result.loc[ids,'proposed'] = labels
            if record['accepted']:
                result.loc[ids,'protected'] = labels
        result.to_csv(DEST/f'{name}_groups.csv')
        if name in ('new0','new1','holdout'):
            known = META.loc[parent.index]
            dorsal = known[known.orientation.eq('top')]
            for identity,ids in dorsal.groupby('identity').groups.items():
                if len(ids)<3:
                    continue
                record,_,_ = analyse(identity,ids,name,routes[name],tables,specs)
                pure.append(dict(identity=identity,**record))
    pd.concat(edits,ignore_index=True).to_csv(DEST/'labelled_pairs.csv.gz',index=False)
    pd.DataFrame(pure).to_csv(DEST/'pure_controls.csv',index=False)
    pd.DataFrame(records).to_csv(DEST/'groups.csv',index=False)
    pd.DataFrame(details).to_csv(DEST/'strata.csv',index=False)
    print(pd.DataFrame(records).drop(columns=['group']).to_string(index=False),flush=True)


if __name__=='__main__':
    main()
