"""Fit same-day pairing rules on disjoint salamander identities and dates."""
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score, average_precision_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiments.capture_scene import DEST, SCENE
from experiments.graphs import OUT, ROOT
from experiments.local_reference import load
from experiments.pattern_clusters import audit
from experiments.shared_reference import union_once


def features(rows,matrices):
    p = pd.read_csv(DEST/'scene_pairs.csv')
    i,j = rows.index.get_indexer(p.a),rows.index.get_indexer(p.b)
    assert min(i.min(),j.min())>=0
    labels = rows.identity.to_numpy()
    p['match'] = np.where(p.split.eq('train'),labels[i]==labels[j],np.nan)
    view = rows.orientation.fillna('').to_numpy()
    p['same_view'] = view[i]==view[j]
    p['top_pair'] = (view[i]=='top') & (view[j]=='top')
    for k,matrix in zip(('miew','lora','log_spots','spot_fraction'),matrices,strict=True):
        p[k] = matrix[i,j]
    # Separate broad colour agreement from an actual well-supported alignment.
    p['registered'] = (p.inliers>=np.log1p(5)-1.e-6)&(p.coverage>.05)
    p['supported_correlation'] = p.registered*p.correlation
    return p


def calibrate(v):
    s = v.sort_values('score',ascending=False)
    good = s.match.cumsum()
    ok = (good/np.arange(1,len(s)+1)>=.95)&(good>=6)&~s.score.duplicated(keep='last')
    return float(s.score[ok].min()) if ok.any() else 1.01


def fit(fit,cal,columns):
    model = make_pipeline(StandardScaler(),LogisticRegression(C=.3,max_iter=500))
    model.fit(fit[columns],fit.match.astype(int))
    val = cal.assign(score=model.predict_proba(cal[columns])[:,1])
    return model,{bool(view):calibrate(g) for view,g in val.groupby('same_view')}


def subset(p,ids):
    return p[p.a.isin(ids)&p.b.isin(ids)].copy()


def decide(base,edges,only_single):
    ix = base.index
    score = np.zeros((len(ix),len(ix)),dtype='f')
    e = edges[edges.accept].copy()
    if only_single:
        single = base.index[~base.duplicated(keep=False)]
        e = e[e.a.isin(single)&e.b.isin(single)]
    if not e.empty:
        i,j = ix.get_indexer(e.a),ix.get_indexer(e.b)
        assert min(i.min(),j.min())>=0
        # A nonzero value marks an edge above its view-specific threshold.
        score[i,j] = score[j,i] = .5+.5*e.score
    return union_once(base,score,.5)


def evaluate(name,part,base,edges,truth):
    out = []
    for mode in ('groups','singletons'):
        pred = decide(base,edges,mode=='singletons')
        stat = audit(base.to_numpy(),pred,truth)
        if truth is not None:
            stat['delta'] = stat['ari']-adjusted_rand_score(truth,base)
            for scope,g in [('day',edges),('cross',edges[~edges.same_view])]:
                stat[scope+'_ap'] = average_precision_score(g.match,g.score) if g.match.sum()>0 else np.nan
                stat[scope+'_true_accept'] = int(g.loc[g.accept,'match'].sum())
                stat[scope+'_false_accept'] = int((1-g.loc[g.accept,'match']).sum())
        out.append(dict(model=name,part=part,mode=mode,**stat))
        pd.DataFrame({'before':base,'after':pred}).to_csv(DEST/f'{part}_{name}_{mode}.csv',index_label='image_id')
    return out


def main():
    rows,_,matrices = load()
    pairs = features(rows,matrices)
    parts = {k:pd.Index(g.image_id) for k,g in pd.read_csv(ROOT/'experiments/salamander_unordered/split.csv').groupby('role')}
    earlier = OUT/'65_local_reference'
    bases = {k:pd.read_csv(earlier/f'{k}_spots_all.csv',dtype={'base':str}).set_index('image_id').base
             for k in ('common','extra','test')}
    animals = ['miew','lora','log_spots','spot_fraction','same_view','top_pair']
    scenery = [*SCENE,'supported_correlation','registered']
    cols = {'scene':scenery+['same_view','top_pair'],'animal':animals,'combined':animals+scenery}
    fit_edges,cal_edges = [subset(pairs,parts[k]) for k in ('fit','cal')]
    day_map = {}
    # Assign all observed dates independently of their identities or pair results.
    dated = rows.dropna(subset=['date'])
    splitter = GroupKFold(n_splits=3,shuffle=True,random_state=69)
    for number,(_,valid) in enumerate(splitter.split(dated,groups=dated.date)):
        day_map.update({day:number for day in dated.iloc[valid].date})
    for p in (fit_edges,cal_edges,pairs):
        p['fold'] = p.day.map(day_map).astype(int)
    reports, configs = [],[]
    for model,columns in cols.items():
        for protocol in ('blocked','all_days'):
            name = model+'_'+protocol
            predictions = {part:[] for part in bases}
            for fold in (range(3) if protocol=='blocked' else [-1]):
                t = fit_edges[fit_edges.fold!=fold]
                c = cal_edges[cal_edges.fold!=fold]
                estimator,cuts = fit(t,c,columns)
                configs.append(dict(model=name,fold=fold,fit=len(t),cal=len(c),cut_same=cuts[True],cut_cross=cuts[False]))
                for part,base in bases.items():
                    e = subset(pairs,base.index)
                    if protocol=='blocked':
                        e=e[e.fold==fold].copy()
                        assert set(e.day).isdisjoint(t.day) and set(e.day).isdisjoint(c.day)
                    if e.empty:
                        continue
                    e['score'] = estimator.predict_proba(e[columns])[:,1]
                    e['accept'] = e.score.ge(e.same_view.map(cuts))
                    predictions[part].append(e)
            for part,base in bases.items():
                e = pd.concat(predictions[part],ignore_index=True)
                assert len(e)==len(subset(pairs,base.index)) and not e.duplicated(['a','b']).any()
                y = None if part=='test' else rows.loc[base.index].identity.to_numpy()
                reports.extend(evaluate(name,part,base,e,y))
                e[['a','b','day','same_view','score','accept','match']].to_csv(DEST/f'{part}_{name}_pairs.csv',index=False)
    result = pd.DataFrame(reports)
    result.to_csv(DEST/'evaluation.csv',index=False)
    pd.DataFrame(configs).to_csv(DEST/'calibration.csv',index=False)
    decisions = []
    for mode,measures in result.query("model=='combined_blocked'").groupby('mode'):
        common,extra,test = [measures[measures.part.eq(k)].iloc[0] for k in ('common','extra','test')]
        direct = result.query("model=='animal_blocked' and part=='common' and mode==@mode").iloc[0]
        precision = common.correct_added/max(1,common.added)
        ok = common.delta>.002 and extra.delta>0 and common.ari>direct.ari and precision>=.80 and common.beneficiaries>=2 and test.added>0
        decisions.append(dict(mode=mode,common_delta=common.delta,extra_delta=extra.delta,
                              edit_precision=precision,test_added=int(test.added),eligible=bool(ok)))
    (DEST/'decisions.json').write_text(json.dumps(decisions,indent=2)+'\n')
    print(result.query("mode=='groups' and model.str.endswith('blocked')",engine='python').to_string(index=False),flush=True)


if __name__ == '__main__':
    main()
