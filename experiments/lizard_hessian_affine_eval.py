"""Measure Hessian-Affine proposals and independent confirmation of two archived lizard rules."""
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score, average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiments.graphs import OUT, ROOT
from experiments.lizard_belly_eval import archive_partition, options
from experiments.lizard_hessian_affine import DEST, FRESH, NEW, ROLES, geometry, rows
from experiments.lizard_longitudinal_registration import TEXTURE, proposals, verified
from experiments.lizard_recapture_evaluate import measure, leave_one_out
from experiments.turtle_scute_eval import cutoff

PRIOR = OUT/'127_lizard_population_spots'
FIELDS = geometry.VOTES+geometry.GEOM


def score_info(role, meta, original, new):
    truth = None if role=='test' else meta.identity.to_numpy()
    idx = np.column_stack(np.triu_indices(len(meta),1))
    row = measure(original.to_numpy(),new.to_numpy(),idx,truth)
    if truth is not None:
        row.update(leave_one_out(original.to_numpy(),new.to_numpy(),truth))
    return row


def main():
    models,cuts={},{}
    stats,ranking,traces,accepted,checked,replay,histories=[],[],[],[],[],[],[]
    seen=set()
    for role in ROLES:
        meta=rows(role)
        known=role!='test'
        true=meta.identity if known else None
        if known:
            assert not seen.intersection(true)
            seen.update(true)
        i,j=np.triu_indices(len(meta),1)
        same=true.to_numpy()[i]==true.to_numpy()[j] if known else None
        prior_folder=FRESH/'population' if role in NEW else PRIOR
        one=pd.read_csv(prior_folder/f'{role}_pairs.csv.gz',dtype={'a':str,'b':str})
        two=pd.read_csv(DEST/f'{role}_pairs.csv.gz',dtype={'a':str,'b':str})
        assert one[['a','b']].equals(two[['a','b']]) and np.array_equal(two.a,meta.index[i]) and np.array_equal(two.b,meta.index[j])
        features=pd.concat([one[FIELDS].add_prefix('sift_'),two[FIELDS].add_prefix('hessian_')],axis=1)
        all_features=features.columns.to_list()
        existing=one.inliers.ge(4)
        new=two.inliers.ge(4)
        specs=[('sift127',[f'sift_{f}' for f in FIELDS],existing),
               ('hessian',[f'hessian_{f}' for f in FIELDS],new),('both',all_features,existing|new)]
        if role!='fit':
            base=meta.hsu.astype(int)
            pred=pd.DataFrame({'before':base})
            prior_pred=pd.read_csv(FRESH/f'{role}_predictions.csv',dtype=str).set_index('image_id').loc[meta.index]
            assert adjusted_rand_score(base,prior_pred.before)==1
            rare=prior_pred.rare92
            keys=pd.MultiIndex.from_frame(two[['a','b']])
            ext={k:pd.read_csv(folder/f'{role}_predictions.csv',dtype=str).set_index('image_id').loc[meta.index,col]
                 for k,folder,col in [('129',FRESH,'combined'),('132',TEXTURE,'rank_texture')]}
        for name,fields,eligible in specs:
            X=np.log1p(features.loc[eligible,fields])
            if role=='fit':
                models[name]=make_pipeline(StandardScaler(),LogisticRegression(C=.3,max_iter=500)).fit(X,same[eligible])
            score=np.full(len(one),-1.)
            score[eligible]=models[name].predict_proba(X)[:,1]
            if known:
                ranking.append(dict(role=role,method=name,pairs=len(score),positives=int(same.sum()),eligible=int(eligible.sum()),
                                    same_eligible=int((eligible&same).sum()),ap=average_precision_score(same,score)))
            if role=='fit':
                continue
            table=options(two.loc[eligible,['a','b']].assign(score=score[eligible]),base,true)
            if role=='cal':
                cuts[name]=cutoff(table)
            chosen=table[table.score.ge(cuts[name])] if cuts[name] is not None else table.iloc[:0]
            traces.append(table.assign(role=role,method=name,accepted=table.index.isin(chosen.index)))
            prediction=base.replace(dict(zip(chosen.two,chosen.one)))
            pred[name]=prediction
            if name=='sift127' and role not in NEW:
                reference=pd.read_csv(PRIOR/f'{role}_predictions.csv',dtype={'image_id':str}).set_index('image_id').loc[meta.index,'geometry']
                agree=adjusted_rand_score(reference,prediction)
                assert agree==1
                replay.append(dict(role=role,compared='127',partition_ari=agree))
            if name=='hessian':
                for source,initial in ext.items():
                    applied=base.copy()
                    physical=base.copy()
                    for orig,edges in proposals(base,initial):
                        # Archive keys follow the fixed image order. Query that order for every newly linked pair.
                        ordered=[(a,b) if meta.index.get_loc(a)<meta.index.get_loc(b) else (b,a) for a,b in edges]
                        positions=keys.get_indexer(ordered)
                        assert min(positions)>=0
                        passed=bool(cuts[name] is not None and np.all(score[positions]>=cuts[name]))
                        if passed:
                            applied.loc[base.isin(orig)]=orig[0]
                        geometry_passed=bool(np.all(new.iloc[positions]))
                        if geometry_passed:
                            physical.loc[base.isin(orig)]=orig[0]
                        for (a,b),pos in zip(ordered,positions,strict=True):
                            checked.append(dict(role=role,source=source,a=a,b=b,source_groups='/'.join(map(str,orig)),
                                               population_votes=two.separate.iloc[pos],geometric_inliers=two.inliers.iloc[pos],
                                               bidirectional_inliers=two.two_sided_inliers.iloc[pos],hessian_score=score[pos],
                                               calibrated_pair=bool(cuts[name] is not None and score[pos]>=cuts[name]),
                                               group_passed=passed,group_has_four_inliers=geometry_passed,correct=None if not known else true.at[a]==true.at[b],
                                               rare92=rare.at[a]==rare.at[b]))
                    pred['confirms'+source]=applied
                    pred['geometry_confirms'+source]=physical
        if role=='fit':
            continue
        if not known:
            actual_base=verified(OUT/'63_salamander_pattern').loc[meta.index]
            actual_rare=verified(ROOT/'experiments/lizard_gps').loc[meta.index]
            assert adjusted_rand_score(base,actual_base)==1 and adjusted_rand_score(rare,actual_rare)==1
        for name in pred.drop(columns='before'):
            labels=pred[name]
            info=score_info(role,meta,base,labels)
            stats.append(dict(role=role,method=name,**info))
            left,right=meta.index[i],meta.index[j]
            added=(labels.to_numpy()[i]==labels.to_numpy()[j]) & (base.to_numpy()[i]!=base.to_numpy()[j])
            for a,b in zip(left[added],right[added],strict=True):
                accepted.append(dict(role=role,method=name,a=a,b=b,correct=None if not known else true.at[a]==true.at[b],
                                     identity=true.at[a] if known and true.at[a]==true.at[b] else None,
                                     rare92=rare.at[a]==rare.at[b]))
            if not known:
                history=archive_partition(meta.index,base.to_numpy(),labels)
                histories.append(history.assign(method=name))
        pred.to_csv(DEST/f'{role}_predictions.csv')
    assert abs(cuts['sift127']-json.loads((PRIOR/'rules.json').read_text())['geometry'])<1e-8
    for name,value in [('evaluation',stats),('ranking',ranking),('changed_pairs',accepted),('confirmation',checked),('reproduction',replay)]:
        pd.DataFrame(value).to_csv(DEST/f'{name}.csv',index=False)
    pd.concat(traces).to_csv(DEST/'proposals.csv.gz',index=False)
    pd.concat(histories).to_csv(DEST/'history.csv',index=False)
    (DEST/'cuts.json').write_text(json.dumps(cuts,indent=2)+'\n')
    results=pd.DataFrame(stats)
    edges=pd.DataFrame(accepted)
    decisions={}
    for name in ('hessian','both','confirms129','confirms132','geometry_confirms129','geometry_confirms132'):
        measured=results[(results.method==name)&results.role.isin(['holdout',*NEW])]
        test=results[(results.method==name)&(results.role=='test')].iloc[0]
        added=edges[edges.method==name]
        fresh=added[added.role.isin(NEW)&added.correct.eq(True)]
        novel=added[(added.role=='test')&~added.rare92]
        n=int(measured.added.sum())
        good=int(measured.good.sum())
        animals=int(added[added.role.isin(['holdout',*NEW])&added.correct.eq(True)].identity.nunique())
        decisions[name]=dict(held_pairs=n,correct=good,animals=animals,other_panel_correct=len(fresh),
                             test_changes=int(test.added),novel_test=len(novel),
                             supported=bool(len(novel) and n and good/n>=.95 and animals>=3 and len(fresh)))
    (DEST/'decision.json').write_text(json.dumps(decisions,indent=2)+'\n')
    print(pd.DataFrame(stats).query("method!='sift127'")[['role','method','added','good','delta']].to_string(index=False),flush=True)


if __name__=='__main__':
    main()
