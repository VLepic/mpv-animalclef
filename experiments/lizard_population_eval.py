"""Calibrate population-normalised lizard matches against true recaptures."""
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiments.competition_graph import export
from experiments.lizard_belly_eval import archive_partition,options
from experiments.lizard_dense_belly import OUT,ROLES,sources
from experiments.lizard_population_geometry import GEOM,VOTES
from experiments.lizard_population_spots import DEST
from experiments.lizard_recapture_evaluate import measure,leave_one_out
from experiments.turtle_scute_eval import cutoff


def score_panels(destination,variants,earlier,primary,filename,*,require_extra=False):
    models,thresholds = {},{}
    ranking,evaluation,proposals,changes = [],[],[],[]
    previous_ids = set()
    for role in ROLES:
        rows = sources(role)
        true = None if role=='test' else rows.identity
        if true is not None:
            assert previous_ids.isdisjoint(true)
            previous_ids.update(true)
        d = pd.read_csv(destination/f'{role}_pairs.csv.gz',dtype={'a':str,'b':str})
        i,j = np.triu_indices(len(rows),1)
        ix = np.column_stack([i,j])
        pairs = pd.MultiIndex.from_arrays([rows.index[i],rows.index[j]],names=['a','b'])
        measured = d.set_index(['a','b'])
        assert measured.index.is_unique and measured.index.isin(pairs).all()
        d = measured.reindex(pairs).reset_index()
        same = None if true is None else true.to_numpy()[i]==true.to_numpy()[j]
        if role!='fit':
            base = rows.hsu
            output = pd.DataFrame({'before':base})
            prior = {}
            for name,(path,col) in earlier.items():
                prior[name] = pd.read_csv(path/f'{role}_predictions.csv',dtype={'image_id':str}).set_index('image_id').loc[rows.index,col].to_numpy()
        if same is not None and not d.total_weight.isna().any():
            for name,q in [('raw_votes',d.total_weight),('aligned_weight',d.inlier_weight)]:
                ranking.append(dict(role=role,method=name,eligible=int(q.gt(0).sum()),same_eligible=int((same&q.gt(0)).sum()),
                                    pairs=len(d),same=int(same.sum()),ap=average_precision_score(same,q)))
        pair_scores = d[['a','b']].copy()
        for method,columns,use in variants(d):
            feat = np.log1p(d.loc[use,columns])
            if role=='fit':
                models[method] = make_pipeline(StandardScaler(),LogisticRegression(C=.3,max_iter=500)).fit(feat,same[use])
            preds = np.full(len(d),-1.)
            preds[use] = models[method].predict_proba(feat)[:,1]
            pair_scores[method] = preds
            if same is not None:
                ranking.append(dict(role=role,method=method,eligible=int(use.sum()),same_eligible=int(same[use].sum()),
                                    pairs=len(d),same=int(same.sum()),ap=average_precision_score(same,preds)))
            if role=='fit':
                continue
            opts = options(d.loc[use,['a','b']].assign(score=preds[use]),base,true)
            if role=='cal':
                thresholds[method] = cutoff(opts)
            chosen = opts[opts.score.ge(thresholds[method])] if thresholds[method] is not None else opts.iloc[:0]
            proposals.append(opts.assign(role=role,method=method,accepted=opts.index.isin(chosen.index)))
            pred = base.copy()
            for group in chosen.itertuples():
                pred.loc[base.eq(group.two)] = group.one
            result = measure(base.to_numpy(),pred.to_numpy(),ix,None if true is None else true.to_numpy())
            assert result['removed']==0 and result['added']==chosen['size'].sum()
            if true is not None:
                result.update(leave_one_out(base.to_numpy(),pred.to_numpy(),true.to_numpy()))
            evaluation.append(dict(role=role,method=method,candidates=len(opts),moves=len(chosen),**result))
            added = (pred.to_numpy()[i]==pred.to_numpy()[j])&(base.to_numpy()[i]!=base.to_numpy()[j])
            for k in np.flatnonzero(added):
                changes.append(dict(role=role,method=method,a=rows.index[i[k]],b=rows.index[j[k]],
                                    correct=None if true is None else bool(same[k]),
                                    **{key:bool(v[i[k]]==v[j[k]]) for key,v in prior.items()}))
            output[method] = pred
        pair_scores.loc[pair_scores[primary].ge(0)].to_csv(destination/f'{role}_primary_scores.csv.gz',index=False)
        if role!='fit':
            output.to_csv(destination/f'{role}_predictions.csv')
    pd.DataFrame(ranking).to_csv(destination/'ranking.csv',index=False)
    results = pd.DataFrame(evaluation)
    results.to_csv(destination/'evaluation.csv',index=False)
    all_proposals = pd.concat(proposals,ignore_index=True)
    all_proposals.to_csv(destination/'proposals.csv.gz',index=False)
    edges = pd.DataFrame(changes,columns=['role','method','a','b','correct',*earlier])
    edges.to_csv(destination/'added_pairs.csv',index=False)
    (destination/'rules.json').write_text(json.dumps(thresholds,indent=2)+'\n')
    history = archive_partition(rows.index,base.to_numpy(),output[primary])
    history.to_csv(destination/'history.csv',index=False)
    accepted = all_proposals[all_proposals.method.eq(primary)&all_proposals.accepted]
    test = accepted[accepted.role.eq('test')]
    verified = accepted[accepted.role.eq('holdout')&accepted.correct.eq(accepted['size'])]
    held = results[results.method.eq(primary)&results.role.eq('holdout')].iloc[0]
    new92 = int((edges.method.eq(primary)&edges.role.eq('test')&edges.rare92.eq(False)).sum())
    largest = int(verified['size'].max()) if len(verified) else 0
    size = int(test['size'].max()) if len(test) else 0
    novel = int((edges.method.eq(primary)&edges.role.eq('holdout')&edges.correct.eq(True)&edges.rare92.eq(False)).sum())
    ok = ((not require_extra or novel>0) and new92>0 and held.helped>=3 and held.good>=.95*held.added and held.min_delta>0
          and 0<size<=largest and len(history)>0 and history.different_from_candidate.min()>0)
    if ok:
        parent = OUT/'63_salamander_pattern/autonomous.csv'
        original = pd.read_csv(parent,dtype=str).set_index('image_id').loc[rows.index,'cluster']
        assert np.array_equal(base.to_numpy()[:,None]==base.to_numpy(),original.to_numpy()[:,None]==original.to_numpy())
        pred = output[primary].map(original.groupby(base).first())
        pred.index = pred.index.astype(int)
        export(parent,{'TexasHornedLizards':pred},destination,filename=filename)
    (destination/'decision.json').write_text(json.dumps(dict(exported=bool(ok),test_moves=len(test),new_test_pairs_over_92=new92,
              largest_test=size,largest_verified=largest,held_correct_over_92=novel),indent=2)+'\n')


def compare():
    earlier = {'dense126':(OUT/'126_lizard_dense_belly','belly'),'rare92':(OUT/'92_lizard_texture','rare_points')}
    def variants(d):
        return [('votes',VOTES,d.separate.ge(4)),('geometry',VOTES+GEOM,d.inliers.ge(4))]
    score_panels(DEST,variants,earlier,'geometry','jesteri_vzacne_brisni_skvrny_s_geometrii.csv')


if __name__=='__main__':
    compare()
