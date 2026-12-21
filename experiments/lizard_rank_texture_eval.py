"""Evaluate registered rank texture on original and fresh lizard recaptures."""
import argparse
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiments.competition_graph import export
from experiments.lizard_alignment_eval import variants
from experiments.lizard_belly_eval import archive_partition,options
from experiments.lizard_dense_belly import ROLES,OUT,sources
from experiments.lizard_new_recaptures import DEST as FRESH,NEW
from experiments.lizard_recapture_evaluate import measure,leave_one_out
from experiments.lizard_registered_texture import DEST,FIELDS
from experiments.turtle_scute_eval import cutoff


def compare(development):
    models,rules = {},{}
    quality,ranks,changes,merges = [],[],[],[]
    seen = set()
    for role in ROLES if development else (*ROLES,*NEW):
        if role in NEW:
            photos = pd.read_csv(FRESH/'photos.csv').set_index('image_id')
            rows = photos[photos.role.eq(role)].join(pd.read_csv(FRESH/f'{role}_predictions.csv').set_index('image_id').before.rename('hsu'))
        else:
            rows = sources(role)
        true = None if role=='test' else rows.identity
        if true is not None:
            assert seen.isdisjoint(true)
            seen.update(true)
        ids = rows.index
        i,j = np.triu_indices(len(ids),1)
        ix = np.column_stack([i,j])
        lookup = pd.MultiIndex.from_arrays([ids[i],ids[j]],names=['a','b'])
        d = pd.read_csv(DEST/f'{role}_pairs.csv.gz',dtype={'a':str,'b':str})
        cols = next(c for m,c,_ in variants(d) if m=='combined')
        d = d[d.usable_texture].reset_index(drop=True)
        pos = lookup.get_indexer(pd.MultiIndex.from_frame(d[['a','b']]))
        assert (pos>=0).all() and len(np.unique(pos))==len(pos)
        if true is not None:
            same = true.to_numpy()[i]==true.to_numpy()[j]
        vectors = np.log1p(d[cols].to_numpy())
        texture = d[FIELDS].to_numpy().copy()
        texture[:,:2] = np.log1p(texture[:,:2])
        result = pd.DataFrame(index=ids)
        if role!='fit':
            base = rows.hsu
            assert base.notna().all()
            result['before'] = base
        for method,x in [('control',vectors),('rank_texture',np.column_stack([vectors,texture]))]:
            if role=='fit':
                models[method] = make_pipeline(StandardScaler(),LogisticRegression(C=.3,max_iter=500)).fit(x,same[pos])
            scores = models[method].predict_proba(x)[:,1]
            if true is not None:
                full = np.full(len(ix),-1.)
                full[pos] = scores
                ranks.append(dict(role=role,method=method,eligible=len(pos),positive_eligible=int(same[pos].sum()),
                                  positives=int(same.sum()),ap=average_precision_score(same,full)))
            if role=='fit':
                continue
            opts = options(d[['a','b']].assign(score=scores),base,true)
            if role=='cal':
                rules[method] = cutoff(opts)
            chosen = opts[opts.score.ge(rules[method])] if rules[method] is not None else opts.iloc[:0]
            merges.append(opts.assign(role=role,method=method,accepted=opts.index.isin(chosen.index)))
            pred = base.copy()
            for group in chosen.itertuples():
                pred.loc[base.eq(group.two)] = group.one
            result[method] = pred
            stat = measure(base.to_numpy(),pred.to_numpy(),ix,None if true is None else true.to_numpy())
            assert not stat['removed'] and stat['added']==chosen['size'].sum()
            if true is not None:
                stat.update(leave_one_out(base.to_numpy(),pred.to_numpy(),true.to_numpy()))
            quality.append(dict(role=role,method=method,moves=len(chosen),**stat))
            both = pred.to_numpy()[i]==pred.to_numpy()[j]
            add = both&(base.to_numpy()[i]!=base.to_numpy()[j])
            for k in np.flatnonzero(add):
                changes.append(dict(role=role,method=method,a=ids[i[k]],b=ids[j[k]],correct=None if true is None else bool(same[k]),
                                    animal=None if true is None else true.iloc[i[k]]))
        if role!='fit':
            result.to_csv(DEST/f'{role}_predictions.csv')
        if role=='test':
            contest = result
    quality = pd.DataFrame(quality)
    quality.to_csv(DEST/'evaluation.csv',index=False)
    pd.DataFrame(ranks).to_csv(DEST/'ranking.csv',index=False)
    edges = pd.DataFrame(changes,columns=['role','method','a','b','correct','animal'])
    edges.to_csv(DEST/'added_pairs.csv',index=False)
    all_merges = pd.concat(merges,ignore_index=True)
    all_merges.to_csv(DEST/'proposals.csv.gz',index=False)
    (DEST/'rules.json').write_text(json.dumps(rules,indent=2)+'\n')
    if development:
        return
    q = quality[quality.method.eq('rank_texture')].set_index('role')
    def edge_set(frame,method):
        return set(frame.loc[frame.method.eq(method),['a','b']].itertuples(index=False,name=None))
    held = edges[edges.role.isin(['holdout',*NEW])&edges.correct.eq(True)]
    extra = edge_set(held,'rank_texture')-edge_set(held,'control')
    trial = edges[edges.role.eq('test')]
    changed = edge_set(trial,'rank_texture')-edge_set(trial,'control')
    fresh = edges[edges.role.isin(NEW)&edges.correct.eq(True)&edges.method.eq('rank_texture')]
    chosen = all_merges[all_merges.accepted&all_merges.method.eq('rank_texture')]
    verified = chosen[chosen.role.isin(NEW)&chosen['size'].eq(chosen.correct)]
    test = chosen[chosen.role.eq('test')]
    limit = int(verified['size'].max()) if len(verified) else 0
    size = int(test['size'].max()) if len(test) else 0
    old = q.loc[['cal','holdout']]
    new = q.loc[list(NEW)]
    history = archive_partition(contest.index,contest.before.to_numpy(),contest.rank_texture)
    history.to_csv(DEST/'history.csv',index=False)
    ok = (len(extra)>0 and len(changed)>0 and (old.good>=.95*old.added).all() and old.helped.min()>=3 and
          new.delta.min()>0 and new.good.sum()>=.95*new.added.sum() and fresh.animal.nunique()>=3 and 0<size<=limit and
          len(history)>0 and history.different_from_candidate.min()>0)
    if ok:
        parent = OUT/'63_salamander_pattern/autonomous.csv'
        labels = pd.read_csv(parent,dtype=str).set_index('image_id').loc[contest.index,'cluster']
        assert np.array_equal(contest.before.to_numpy()[:,None]==contest.before.to_numpy(),labels.to_numpy()[:,None]==labels.to_numpy())
        pred = contest.rank_texture.map(labels.groupby(contest.before).first())
        pred.index = pred.index.astype(int)
        export(parent,{'TexasHornedLizards':pred},DEST,filename='jesteri_slouceni_podle_zarovnane_textury_bricha.csv')
    (DEST/'decision.json').write_text(json.dumps(dict(exported=bool(ok),test_moves=len(test),largest_test=size,largest_fresh_verified=limit,
        additional_correct=len(extra),additional_test=len(changed)),indent=2)+'\n')


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--development',action='store_true')
    compare(parser.parse_args().development)
