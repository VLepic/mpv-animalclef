"""Evaluate the frozen patch experiment on complete groups and isolated pairs."""
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiments import lizard_registered_hardnet as hard
from experiments import lizard_registered_texture as rank
from experiments.lizard_alignment_eval import variants
from experiments.lizard_belly_eval import archive_partition, options
from experiments.lizard_dense_belly import OUT, sources
from experiments.lizard_recapture_evaluate import leave_one_out, measure
from experiments.turtle_scute_eval import cutoff

HELD = ('holdout', *rank.NEW)
METHODS = ('geometry', 'rank_texture', 'hardnet')


def labels(role):
    if role in rank.NEW:
        photos = pd.read_csv(rank.FRESH/'photos.csv',dtype={'image_id':str}).set_index('image_id')
        base = pd.read_csv(rank.FRESH/f'{role}_predictions.csv',dtype={'image_id':str}).set_index('image_id').before
        return photos.loc[base.index].assign(hsu=base)
    return sources(role)


def features(frame):
    cols = next(c for m,c,_ in variants(frame) if m=='combined')
    geometry = np.log1p(frame[cols].to_numpy())
    texture = frame[rank.FIELDS].to_numpy().copy()
    texture[:,:2] = np.log1p(texture[:,:2])
    learned = frame[hard.FIELDS].to_numpy().copy()
    learned[:,0] = np.log1p(learned[:,0])
    return {'geometry':geometry, 'rank_texture':np.column_stack([geometry,texture]),
            'hardnet':np.column_stack([geometry,learned])}


def evaluate():
    models, thresholds = {}, {}
    quality, ranks, links, selections = [], [], [], []
    seen = set()
    for role in ('fit','cal',*HELD,'test'):
        rows = labels(role)
        truth = None if role=='test' else rows.identity
        if truth is not None:
            assert seen.isdisjoint(truth)
            seen.update(truth)
        ids = rows.index
        a,b = np.triu_indices(len(ids),1)
        lookup = pd.MultiIndex.from_arrays([ids[a],ids[b]], names=['a','b'])
        frame = pd.read_csv(hard.DEST/f'{role}_pairs.csv.gz',dtype={'a':str,'b':str})
        d = frame[frame.usable_patches & frame.usable_texture].reset_index(drop=True)
        pos = lookup.get_indexer(pd.MultiIndex.from_frame(d[['a','b']]))
        assert (pos>=0).all() and len(set(pos))==len(pos)
        if truth is not None:
            same = truth.to_numpy()[a]==truth.to_numpy()[b]
        if role!='fit':
            base = rows.hsu
            pred = base.to_frame('before')
        for method,x in features(d).items():
            if role=='fit':
                models[method]=make_pipeline(StandardScaler(),LogisticRegression(C=.3,max_iter=500)).fit(x,same[pos])
            scores = models[method].predict_proba(x)[:,1]
            obs=dict(role=role,method=method,photos=len(ids),patch_measurable=int(frame.usable_patches.sum()),evaluated=len(pos))
            if truth is not None:
                full=np.full(len(a),-1.)
                full[pos]=scores
                obs.update(true_measurable=int(same[pos].sum()),ap=average_precision_score(same,full))
            ranks.append(obs)
            if role=='fit':
                continue
            opts=options(d[['a','b']].assign(score=scores),base,truth)
            if role=='cal':
                thresholds[method]=cutoff(opts)
            chosen=opts[opts.score.ge(thresholds[method])] if thresholds[method] is not None else opts.iloc[:0]
            selections.append(opts.assign(role=role,method=method,selected=opts.index.isin(chosen.index)))
            fresh=base.replace(dict(zip(chosen.two,chosen.one,strict=True)))
            pred[method]=fresh
            assert fresh.nunique()==base.nunique()-len(chosen)
            known=None if truth is None else truth.to_numpy()
            values=measure(base.to_numpy(),fresh.to_numpy(),np.column_stack([a,b]),known)
            if known is not None:
                values.update(leave_one_out(base.to_numpy(),fresh.to_numpy(),known))
            quality.append(dict(role=role,method=method,moves=len(chosen),**values))
            for k in np.flatnonzero((fresh.to_numpy()[a]==fresh.to_numpy()[b]) & (base.to_numpy()[a]!=base.to_numpy()[b])):
                links.append(dict(role=role,method=method,a=ids[a[k]],b=ids[b[k]],
                                  correct=None if known is None else bool(same[k]),
                                  identity=known[a[k]] if known is not None and same[k] else None))
        if role!='fit':
            pred.to_csv(hard.DEST/f'{role}_predictions.csv')
        if role=='test':
            original=pd.read_csv(OUT/'63_salamander_pattern/autonomous.csv',dtype=str).set_index('image_id').cluster.loc[ids]
            assert np.array_equal(base.to_numpy()[a]==base.to_numpy()[b], original.to_numpy()[a]==original.to_numpy()[b])
            hist=archive_partition(ids,base.to_numpy(),pred.hardnet)
            hist.to_csv(hard.DEST/'history.csv',index=False)
    stats=pd.DataFrame(quality)
    edges=pd.DataFrame(links,columns=['role','method','a','b','correct','identity'])
    edges.to_csv(hard.DEST/'added_pairs.csv',index=False)
    stats.to_csv(hard.DEST/'evaluation.csv',index=False)
    pd.DataFrame(ranks).to_csv(hard.DEST/'ranking.csv',index=False)
    pd.concat(selections).to_csv(hard.DEST/'proposals.csv.gz',index=False)
    (hard.DEST/'rules.json').write_text(json.dumps(thresholds,indent=2)+'\n')
    contrasts=[]
    for role in ('cal',*HELD,'test'):
        az=edges[edges.role.eq(role)]
        primary=az[az.method.eq('hardnet')].set_index(['a','b'])
        for control in ('geometry','rank_texture'):
            other=az[az.method.eq(control)].set_index(['a','b'])
            plus=primary.loc[primary.index.difference(other.index)]
            loss=other.loc[other.index.difference(primary.index)]
            r=dict(role=role,control=control,new_pairs=len(plus),lost_pairs=len(loss))
            if role!='test':
                r.update(new_correct=int(plus.correct.sum()),lost_correct=int(loss.correct.sum()))
            contrasts.append(r)
    comparison=pd.DataFrame(contrasts)
    comparison.to_csv(hard.DEST/'ablation.csv',index=False)
    main=stats[(stats.method=='hardnet')&stats.role.isin(HELD)]
    known=edges[(edges.method=='hardnet')&edges.role.isin(HELD)]
    vs=comparison[comparison.control.eq('geometry')].set_index('role')
    ok=bool(main.delta.gt(0).all() and len(known) and known.correct.mean()>=.95 and known.identity.nunique()>=3
            and vs.loc[list(HELD),'new_correct'].sum()>0 and vs.loc['test','new_pairs']>0)
    (hard.DEST/'decision.json').write_text(json.dumps(dict(requires_independent_followup=ok,
            held_correct=int(known.correct.sum()),held_pairs=len(known),held_animals=known.identity.nunique(),
            added_contest_beyond_geometry=int(vs.loc['test','new_pairs'])),indent=2)+'\n')
    print(stats[['role','method','added','good','delta']].to_string(index=False),flush=True)


if __name__ == '__main__':
    evaluate()
