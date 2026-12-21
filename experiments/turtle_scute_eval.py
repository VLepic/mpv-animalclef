"""Calibrate head-pattern evidence on natural groups and evaluate whole merges."""
from collections import Counter
import hashlib
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score, average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from experiments.competition_graph import export
from experiments.graphs import OUT
from experiments.pattern_clusters import audit
from experiments.turtle_scute_data import DEST, sources
from experiments.turtle_scute_pairs import EVIDENCE

METHODS = {'body':['miew','lora'],'body_on_scutes':['miew','lora'],'regions_only':EVIDENCE,
           'scutes':['miew','lora',*EVIDENCE]}
BIG = ['2019_20','2021_22','sparse','bouts','full']


def truth(meta,pairs):
    return meta.identity.loc[pairs.a].to_numpy()==meta.identity.loc[pairs.b].to_numpy()


def disjoint_score(block,need_two):
    if not need_two:
        return block.score.max()
    left,right = Counter(),Counter()
    for i,r in enumerate(block.sort_values('score',ascending=False).itertuples()):
        if i>left[r.left]+right[r.right]:
            return r.score
        left[r.left] += 1
        right[r.right] += 1
    return None


def options(frame,base,meta):
    p = frame.copy()
    one,two = [base.loc[p[col]].to_numpy(dtype=str) for col in ('a','b')]
    flip = one>two
    p['one'],p['two'] = np.where(flip,two,one),np.where(flip,one,two)
    p['left'],p['right'] = np.where(flip,p.b,p.a),np.where(flip,p.a,p.b)
    sizes = base.value_counts()
    p = p[p.one.ne(p.two) & (p.one.map(sizes)*p.two.map(sizes)).le(24)]
    members = base.groupby(base).groups
    rows = []
    for (a,b),block in p.groupby(['one','two']):
        xs,ys = members[a],members[b]
        score = disjoint_score(block,min(len(xs),len(ys))>=2)
        if score is None:
            continue
        good,names = None,()
        if meta is not None:
            y1,y2 = meta.identity.loc[xs].to_numpy(),meta.identity.loc[ys].to_numpy()
            hit = y1[:,None]==y2
            good,names = int(hit.sum()),tuple(sorted(set(y1[hit.any(axis=1)])))
        rows.append(dict(one=a,two=b,score=score,left_size=len(xs),right_size=len(ys),size=len(xs)*len(ys),
                         direct=len(block),correct=good,animals=names))
    result = pd.DataFrame(rows,columns=['one','two','score','left_size','right_size','size','direct','correct','animals'])
    if result.empty:
        return result
    names = result[['one','two','score']]
    bids = pd.concat([names,names.rename(columns={'one':'two','two':'one'})],ignore_index=True)
    high = bids[bids.score.eq(bids.groupby('one').score.transform('max'))]
    top = high[~high.one.duplicated(keep=False)].set_index('one').two
    return result[result.one.map(top).eq(result.two)&result.two.map(top).eq(result.one)]


def cutoff(table):
    good = total = 0
    identities = set()
    best = None
    ranked = table.sort_values('score',ascending=False)
    for value,group in ranked.groupby('score',sort=False):
        good += group.correct.sum()
        total += group['size'].sum()
        for names in group.animals:
            identities.update(names)
        if good>=.95*total and len(identities)>=3:
            proposal = int(good),float(good/total),float(value)
            if best is None or proposal>best:
                best = proposal
    return None if best is None else best[-1]


def run(meta,panels,models,frames,destination,eligible,columns,primary,filename):
    scores,quality,possibilities,changes,cutoffs = [],[],[],[],{}
    # Calibrate once and retain the exact group compositions at each comparison.
    for role in ['cal',*[k for k in panels if k not in ('cal','fit')]]:
        base = panels[role]
        frame = frames[role]
        result = pd.DataFrame({'before':base})
        t = None if role=='test' else meta.identity.loc[base.index]
        for method,model in models.items():
            usable = eligible(frame,method)
            d = frame.loc[usable].copy()
            d['score'] = model.predict_proba(d[columns[method]])[:,1] if len(d) else []
            if role!='test':
                correct = truth(meta,d)
                quality.append(dict(role=role,method=method,shortlist=len(frame),eligible=len(d),
                                    positive=int(correct.sum()),ap=average_precision_score(correct,d.score) if correct.any() else None))
            choices = options(d,base,None if t is None else meta)
            if role=='cal':
                cutoffs[method] = cutoff(choices)
            cut = cutoffs[method]
            use = choices[choices.score.ge(cut)] if cut is not None else choices.iloc[:0]
            possibilities.append(choices.assign(role=role,method=method,accepted=choices.index.isin(use.index)))
            groups = base.groupby(base).groups
            pred = base.copy()
            for r in use.itertuples():
                pred.loc[groups[r.two]] = r.one
                changes.extend(dict(role=role,method=method,one=r.one,two=r.two,a=min(a,b),b=max(a,b),
                                    different_date=meta.date.at[a]!=meta.date.at[b],
                                    correct=None if t is None else t.at[a]==t.at[b])
                               for a in groups[r.one] for b in groups[r.two])
            result[method] = pred
            stats = audit(base.to_numpy(),pred.to_numpy(),None if t is None else t.to_numpy())
            assert stats['removed']==0 and stats['added']==use['size'].sum()
            if t is not None:
                stats['base_ari'] = adjusted_rand_score(t,base)
                stats['delta'] = stats['ari']-stats['base_ari']
                assert stats['correct_added']==use.correct.sum()
            scores.append(dict(role=role,method=method,candidates=len(choices),moves=len(use),**stats))
        result.to_csv(destination/f'{role}_predictions.csv')
    stats = pd.DataFrame(scores)
    decisions = pd.concat(possibilities,ignore_index=True)
    edges = pd.DataFrame(changes,columns=['role','method','one','two','a','b','different_date','correct'])
    stats.to_csv(destination/'evaluation.csv',index=False)
    decisions.to_csv(destination/'proposals.csv.gz',index=False)
    edges.to_csv(destination/'added_pairs.csv',index=False)
    pd.DataFrame(quality).to_csv(destination/'pair_quality.csv',index=False)
    (destination/'thresholds.json').write_text(json.dumps(cutoffs,indent=2)+'\n')
    local = stats[stats.method.eq(primary)&~stats.role.isin(['cal','test'])].set_index('role')
    held = edges[~edges.role.isin(['test','cal']) & edges.correct.eq(True)]
    def keyset(v):
        return set(v[['a','b']].itertuples(index=False,name=None))
    proper = held[held.method.eq(primary)]
    additional = keyset(proper)-keyset(held[held.method.eq('body')])
    selected = decisions[decisions.method.eq(primary)&decisions.accepted]
    known = selected[~selected.role.isin(['test','cal']) & selected.correct.eq(selected['size'])]
    test = selected[selected.role.eq('test')]
    different = keyset(edges[edges.role.eq('test')&edges.method.eq(primary)])-keyset(edges[edges.role.eq('test')&edges.method.eq('body')])
    animals = meta.identity.loc[proper.a].nunique()
    approved = (len(test)>0 and len(known)>0 and local.loc[BIG,'delta'].gt(0).sum()>=2
                and local.loc[['2021_22','sparse','bouts','full'],'delta'].max()>0 and local.delta.min()>=0
                and (local.correct_added>=.90*local.added).all() and animals>=3 and test['size'].max()<=known['size'].max())
    if approved:
        src = OUT/'75_turtle_unseen_seasons/zelvy_slouceni_podle_vzhledu_a_data.csv'
        assert hashlib.sha256(src.read_bytes()).hexdigest()=='4109255e8698488e728896a8c8b505450560a53254cd91a6f624ad22fa173737'
        pred = pd.read_csv(destination/'test_predictions.csv').set_index('image_id')
        assert pd.read_csv(src).set_index('image_id').loc[pred.index,'cluster'].equals(pred.before)
        export(src,{'SeaTurtleID2022':pred[primary]},destination,filename=filename)
    (destination/'decision.json').write_text(json.dumps(dict(exported=bool(approved),test_moves=len(test),additional_test=len(different),
            additional_correct=len(additional),individuals=int(animals)),indent=2)+'\n')


def main():
    meta,panels = sources()
    cal = pd.read_csv(DEST/'calibration_parent/groups.csv',dtype={'independent':str}).set_index('image_id').independent
    assert cal.index.equals(panels['cal'].index)
    panels['cal'] = cal
    frames = {role:pd.read_csv(DEST/f'{role}_pairs.csv.gz') for role in panels}
    fit = frames['fit']
    def eligible(frame,method):
        return frame.extra_regions.ge(2) if method!='body' else pd.Series(True,index=frame.index)
    models = {}
    for name,cols in METHODS.items():
        rows = fit[eligible(fit,name)]
        models[name] = make_pipeline(StandardScaler(),LogisticRegression(C=.3,max_iter=500)).fit(rows[cols],truth(meta,rows))
    run(meta,panels,models,frames,DEST,eligible,METHODS,'scutes','zelvy_slouceni_podle_oblicejovych_stitku.csv')


if __name__=='__main__':
    with threadpool_limits(limits=2,user_api='blas'):
        main()
