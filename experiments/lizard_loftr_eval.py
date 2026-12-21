"""Calibrate mutually supported, complete-link merges on held-out lizard recaptures."""
import json
from itertools import combinations_with_replacement

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score, average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiments.conditional_submission import verified
from experiments.lizard_belly_eval import archive_partition
from experiments.lizard_loftr import (DEST, FEATURES, GEOMETRY, NEW, OUT, ROLES, matrix,
                                     parent, population, read_pairs)

METHODS = ('sparse','dense','combined')


def load(role):
    return pd.read_csv(DEST/f'{role}_scores.csv.gz',dtype={'a':str,'b':str})


def classifier():
    return make_pipeline(StandardScaler(), LogisticRegression(C=.3,max_iter=500))


def held_training_logits(frame):
    # Keep both animals in a scored pair out of the first-stage model's training set.
    table = read_pairs(GEOMETRY/'fit_pairs.csv.gz').dropna(subset=['separate']).reset_index(drop=True)
    identities = population('fit').identity
    names = np.random.default_rng(188).permutation(sorted(identities.unique()))
    fold = identities.map(dict(zip(names, np.arange(len(names))%4)))
    left,right = [fold.loc[table[c]].to_numpy() for c in ('a','b')]
    truth = identities.loc[table.a].to_numpy() == identities.loc[table.b].to_numpy()
    features = matrix(table,False)
    logits = np.full(len(table), np.nan)
    for a,b in combinations_with_replacement(range(4),2):
        test = (np.minimum(left,right)==a) & (np.maximum(left,right)==b)
        if not test.any():
            continue
        train = ~np.isin(left,(a,b)) & ~np.isin(right,(a,b))
        model = classifier().fit(features[train],truth[train])
        logits[test] = model.decision_function(features[test])
    assert np.isfinite(logits).all()
    lookup = pd.Series(logits,index=pd.MultiIndex.from_frame(table[['a','b']]))
    subset = frame.loc[frame.sparse_known,['a','b']]
    found = lookup.reindex(pd.MultiIndex.from_frame(subset))
    # The archived sparse table follows panel order, which can differ from string sorting.
    reverse = pd.MultiIndex.from_arrays([subset.b,subset.a])
    values = np.where(found.notna(),found.to_numpy(),lookup.reindex(reverse).to_numpy())
    assert np.isfinite(values).all()
    frame.loc[frame.sparse_known,'sparse'] = values


def features(frame,method):
    dense = frame[list(FEATURES)].to_numpy().copy()
    dense[:,[0,1,3]] = np.log1p(dense[:,[0,1,3]])
    if method=='dense':
        return dense
    return np.column_stack((dense,frame.sparse_known,frame['sparse']))


def train_models():
    fit = load('fit')
    held_training_logits(fit)
    y = population('fit').identity
    target = y.loc[fit.a].to_numpy() == y.loc[fit.b].to_numpy()
    return {method:classifier().fit(features(fit,method),target) for method in ('dense','combined')}


def proposals(frame,base,score):
    g,h = base.loc[frame.a].to_numpy(),base.loc[frame.b].to_numpy()
    take = g!=h
    temp = pd.DataFrame({'left':np.where(g<h,g,h)[take], 'right':np.where(g<h,h,g)[take],
                         'score':score[take]})
    summary = temp.groupby(['left','right']).score.agg(['min','size']).reset_index()
    sizes = base.value_counts()
    possible = sizes.loc[summary.left].to_numpy()*sizes.loc[summary.right].to_numpy()
    summary = summary[summary['size'].eq(possible)].copy()
    considered = pd.concat([summary.rename(columns={'left':'group'}),
                             summary.rename(columns={'right':'group'})],ignore_index=True)
    best = considered.groupby('group')['min'].max()
    top = considered[np.isclose(considered['min'],best.loc[considered.group],rtol=0,atol=1e-10)]
    unique = top.groupby('group').size().eq(1)
    mutual = (unique.loc[summary.left].to_numpy() & unique.loc[summary.right].to_numpy()
              & np.isclose(summary['min'],best.loc[summary.left],rtol=0,atol=1e-10)
              & np.isclose(summary['min'],best.loc[summary.right],rtol=0,atol=1e-10))
    return summary.loc[mutual].sort_values('min',ascending=False).reset_index(drop=True)


def changed(proposals,base,truth=None):
    records=[]
    for row in proposals.itertuples(index=False,name=None):
        left,right,value,n=row
        for a in base.index[base==left]:
            for b in base.index[base==right]:
                record=dict(a=a,b=b,score=value)
                if truth is not None:
                    same = truth[a]==truth[b]
                    record.update(correct=bool(same),animal=truth[a] if same else '')
                records.append(record)
    return pd.DataFrame(records,columns=['a','b','score','correct','animal'])


def select(edits):
    decisions=[]
    for cut in np.sort(edits.score.unique())[::-1]:
        chosen = edits[edits.score >= cut]
        correct = chosen.loc[chosen.correct.eq(True)]
        decisions.append(dict(cut=cut,changes=len(chosen),correct=len(correct),animals=correct.animal.nunique()))
    valid=[r for r in decisions if r['correct']>=.95*r['changes'] and r['animals']>=3]
    chosen=max(valid,key=lambda r:(r['changes'],r['cut'])) if valid else None
    return (chosen['cut'] if chosen else None), decisions


def merged(base, options):
    assignment=dict(zip(options.right,options.left))
    return base.map(lambda v:assignment.get(v,v))


def main():
    models=train_models()
    fit,cal=(set(population(r).identity) for r in ('fit','cal'))
    assert not fit & cal
    winner, file = verified(OUT/'107_salamander_density_repeats/odevzdani')
    assert winner['ref']==59720272
    current=pd.read_csv(file,dtype=str).set_index('image_id').cluster
    rules,grid,metrics,links,coverage=[],[],[],[],[]
    selected={}
    for role in ROLES[1:]:
        frame=load(role)
        photos=population(role)
        base=parent(role).before.loc[photos.index]
        truth=None if role=='test' else photos.identity
        if role=='test':
            eq = current.loc[base.index].to_numpy()
            np.testing.assert_array_equal(eq[:,None]==eq,base.to_numpy()[:,None]==base.to_numpy())
        else:
            if role!='cal':
                assert set(truth).isdisjoint(fit|cal)
            target=truth.loc[frame.a].to_numpy()==truth.loc[frame.b].to_numpy()
            numer=truth.value_counts().to_numpy()
            possible=int(np.sum(numer*(numer-1)//2))
            for kind,subset in [('dense',frame.from_dense),('sparse',frame.from_sparse),('all',np.ones(len(frame),bool))]:
                coverage.append(dict(role=role,method=kind,pairs=int(np.sum(subset)),
                                     positive=int(target[subset].sum()),possible=possible))
        pred=base.to_frame('hsu')
        for name in METHODS:
            score=frame['sparse'].to_numpy() if name=='sparse' else models[name].decision_function(features(frame,name))
            opts=proposals(frame,base,score)
            if role=='cal':
                selected[name],decisions=select(changed(opts,base,truth))
                grid.extend(dict(method=name,**r) for r in decisions)
                rules.append(dict(method=name,cut=selected[name]))
            cut=selected[name]
            take=opts.iloc[:0] if cut is None else opts[opts['min']>=cut]
            labels=merged(base,take)
            pred[name]=labels
            edits=changed(take,base,truth)
            links.extend(dict(role=role,method=name,**row) for row in edits.to_dict('records'))
            row=dict(role=role,method=name,pairs=len(edits),merges=len(take),new_groups=labels.nunique())
            if truth is not None:
                row.update(ari=adjusted_rand_score(truth,labels),baseline=adjusted_rand_score(truth,base),
                           correct=int(edits.correct.sum()),animals=edits.loc[edits.correct.eq(True),'animal'].nunique(),
                           candidate_ap=average_precision_score(target,score))
                row['delta']=row['ari']-row['baseline']
            metrics.append(row)
        pred.to_csv(DEST/f'{role}_predictions.csv')
        if role=='test':
            archive_partition(base.index,base.to_numpy(),pred.combined).to_csv(DEST/'history.csv',index=False)
            diagnostic=frame[frame.previous_proposal].copy()
            diagnostic['combined_logit']=models['combined'].decision_function(features(diagnostic,'combined'))
            diagnostic['dense_logit']=models['dense'].decision_function(features(diagnostic,'dense'))
            diagnostic.to_csv(DEST/'previous_proposals.csv',index=False)
    for name,records in [('rules',rules),('calibration',grid),('evaluation',metrics),('changes',links),('coverage',coverage)]:
        pd.DataFrame(records).to_csv(DEST/f'{name}.csv',index=False)
    test=pd.read_csv(DEST/'history.csv')
    evals=pd.DataFrame(metrics)
    held=['holdout',*NEW,'natural176']
    main=evals[evals.method.eq('combined')].set_index('role')
    sparse=evals[evals.method.eq('sparse')].set_index('role')
    novel=(test.different_from_candidate>0).all() and len(test)>0
    robust=main.loc[held,'delta'].ge(0).all() and main.loc[held,'delta'].gt(0).sum()>=2
    increment=(main.loc[held,'delta']-sparse.loc[held,'delta']).mean()>0
    passed=bool(novel and robust and increment and main.at['test','pairs']>0)
    (DEST/'decision.json').write_text(json.dumps({'qualified':passed,'novel_in_verified_local_history':bool(novel),
                                                 'robust':bool(robust),'increment_above_sparse':bool(increment)},
                                                indent=2)+'\n')
    print(evals[['role','method','pairs','correct','delta']].to_string(index=False),flush=True)


if __name__=='__main__':
    main()
