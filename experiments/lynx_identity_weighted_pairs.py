"""Balance individuals within positive and negative image pairs of the lynx verifier."""
import argparse
import json

import joblib
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, fcluster
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score, average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiments import lynx_markov_flow as flow
from experiments import lynx_masked_partition as masked
from experiments.graphs import META, OUT
from experiments.pattern_clusters import audit
from experiments.salamander_full_parent import disagreements

DEST = OUT/'166_lynx_identity_weighted_pairs'
VARIANTS = {'original':(None,False), 'cap20':(20,True), 'cap60':(60,True), 'raw20':(20,False)}
MIX = OUT/'164_lynx_mixed_neighbours'


def weights(y, a, b, good, cap, restore):
    a,b = a[good],b[good]
    n = pd.Series(y).map(pd.Series(y).value_counts()).to_numpy()
    m = np.minimum(n,cap) if cap else n.copy()
    same = y[a]==y[b]
    rate = m / n
    w = rate[a]*rate[b]
    na,ma = n[a[same]],m[a[same]]
    w[same] = (ma*(ma-1))/(na*(na-1))
    if restore:
        for keep in (same,~same):
            w[keep] *= keep.sum()/w[keep].sum()
    else:
        w *= len(w)/w.sum()
    mass=pd.Series(w[same]).groupby(y[a[same]]).sum()
    info=dict(usable=len(w),positive=int(same.sum()),positive_mass=float(w[same].sum()/w.sum()),
              largest_positive_share=float(mass.max()/mass.sum()),effective_pairs=float(w.sum()**2/np.dot(w,w)))
    return w,info


def fit(train, ids, vectors):
    prior=joblib.load(masked.DEST/'pair_models.joblib')
    frame,valid=masked.make_pairs(train,ids,vectors)
    a,b=np.triu_indices(len(train),1)
    y=META.identity.loc[train.index].to_numpy()
    target=y[a]==y[b]
    models,records = {},[]
    for name,(cap,restore) in VARIANTS.items():
        for branch in ('adapted','whole'):
            good=valid if branch=='adapted' else np.ones(len(frame),bool)
            w,stat=weights(y,a,b,good,cap,restore)
            records.append(dict(method=name,branch=branch,**stat))
            cols=masked.columns(branch)
            if name=='original':
                model=prior[branch]
                fresh=make_pipeline(StandardScaler(), LogisticRegression(C=.3,max_iter=400)).fit(frame.loc[good,cols],target[good])
                assert np.max(np.abs(fresh.predict_proba(frame.loc[good,cols])-model.predict_proba(frame.loc[good,cols])))<1e-6
            else:
                model=make_pipeline(StandardScaler(), LogisticRegression(C=.3,max_iter=400)).fit(frame.loc[good,cols],target[good],
                        standardscaler__sample_weight=w,logisticregression__sample_weight=w)
            models[name,branch]=model
    pd.DataFrame(records).to_csv(DEST/'training_weights.csv',index=False)
    joblib.dump(models,DEST/'pair_models.joblib')
    return models


def scores(base, ids, vectors, models):
    frame,valid=masked.make_pairs(base,ids,vectors)
    result={}
    for name in VARIANTS:
        p=models[name,'whole'].predict_proba(frame[masked.columns('whole')])[:,1]
        p[valid]=models[name,'adapted'].predict_proba(frame.loc[valid,masked.columns('adapted')])[:,1]
        result[name]=p
    return result


def calibrate(frames,ids,vectors,models):
    grid=[]
    for panel,(base,prior) in frames.items():
        if not panel.startswith('cal'):
            continue
        print('calibrate',panel,flush=True)
        old=prior.to_numpy()
        y=META.identity.loc[base.index].to_numpy()
        raw=adjusted_rand_score(y,old)
        limited=flow.capped_samples(y)
        baseline=np.mean([adjusted_rand_score(y[ix],old[ix]) for ix in limited])
        for method,p in scores(base,ids,vectors,models).items():
            tree=linkage(1-p,method='average')
            for cut in masked.CUTS:
                pred=fcluster(tree,1-cut,criterion='distance')
                all_gain=adjusted_rand_score(y,pred)-raw
                balance=np.mean([adjusted_rand_score(y[ix],pred[ix]) for ix in limited])-baseline
                grid.append(dict(panel=panel,method=method,cut=cut,full=all_gain,capped=balance))
    grid=pd.DataFrame(grid)
    grid.to_csv(DEST/'calibration.csv',index=False)
    rankings=grid.groupby(['method','cut'],as_index=False)[['full','capped']].mean()
    rankings['criterion']=rankings[['full','capped']].min(axis=1)
    rankings['distance']=abs(rankings.cut-.30)
    ranked=rankings.sort_values(['criterion','distance','cut'],ascending=[False,True,True])
    ranked.to_csv(DEST/'settings.csv',index=False)
    rules=ranked.drop_duplicates('method').set_index('method').cut.to_dict()
    (DEST/'rules.json').write_text(json.dumps(rules,indent=2)+'\n')
    return rules


def evaluate(frames,ids,vectors,models,rules,prefix):
    evaluation,ranking,reproduction,sensitivity=[],[],[],[]
    for panel,(base,prior) in frames.items():
        if panel.startswith('cal'):
            continue
        print('measure',panel,flush=True)
        old=prior.to_numpy()
        truth=META.identity.loc[base.index]
        known=truth.notna().to_numpy()
        y=truth.to_numpy()
        ix=known.nonzero()[0]
        a,b=np.triu_indices(len(base),1)
        keep=known[a]&known[b]
        target=y[a[keep]]==y[b[keep]]
        out=base.to_frame('parent84')
        out['parent135']=old
        for method,p in scores(base,ids,vectors,models).items():
            tree=linkage(1-p,method='average')
            if method=='original':
                n=disagreements(fcluster(tree,.7,criterion='distance'),old)
                assert n==0,(panel,n)
                reproduction.append(dict(panel=panel,differences=n))
            if len(ix):
                ranking.append(dict(panel=panel,method=method,known_pairs=len(target),true_pairs=int(target.sum()),
                                    ap=average_precision_score(target,p[keep])))
            for rule,cut in [('calibrated',rules[method]),('fixed',.30)]:
                pred=fcluster(tree,1-cut,criterion='distance')
                out[method+'_'+rule]=pred
                all_rows=audit(old,pred,None)
                info=dict(panel=panel,method=method,rule=rule,cut=cut,known=len(ix),
                          full_added=all_rows['added'],full_removed=all_rows['removed'])
                if len(ix):
                    row=audit(old[ix],pred[ix],y[ix])
                    delta=row['ari']-adjusted_rand_score(y[ix],old[ix])
                    info.update(**row,delta=delta,macro_delta=delta/4,delta_to84=row['ari']-adjusted_rand_score(y[ix],base.iloc[ix]))
                    if method=='cap20' and rule=='calibrated':
                        for animal in np.unique(y[ix]):
                            take=ix[y[ix]!=animal]
                            gain=adjusted_rand_score(y[take],pred[take])-adjusted_rand_score(y[take],old[take])
                            sensitivity.append(dict(panel=panel,omitted=animal,delta=gain))
                evaluation.append(info)
        out.to_csv(DEST/f'{panel}_predictions.csv')
    result=pd.DataFrame(evaluation)
    result.to_csv(DEST/f'{prefix}evaluation.csv',index=False)
    pd.DataFrame(ranking).to_csv(DEST/f'{prefix}ranking.csv',index=False)
    pd.DataFrame(reproduction).to_csv(DEST/f'{prefix}reproduction.csv',index=False)
    pd.DataFrame(sensitivity).to_csv(DEST/f'{prefix}leave_one_out.csv',index=False)
    focus=result[(result.method=='cap20')&(result.rule=='calibrated')].set_index('panel')
    if not prefix:
        qualifies=focus.loc[['mixed','full_capped','unseen'],'delta'].gt(0).all() and focus.loc[['panel_a','panel_b'],'delta'].mean()>0
        (DEST/'decision.json').write_text(json.dumps({'qualified_on_labelled_panels':bool(qualifies)},indent=2)+'\n')
    print(focus[['delta','delta_to84','full_added','full_removed']].to_string(),flush=True)


def main(mixed):
    with np.load(masked.DEST/'vectors.npz') as data:
        vectors=dict(data)
    ids=pd.Index(vectors.pop('ids'))
    if mixed:
        frames={}
        for g in ('a','b'):
            for i in range(2):
                k=f'panel_{g}_mix{i}'
                d=pd.read_csv(MIX/f'{k}_predictions.csv').set_index('image_id')
                frames[k]=(d.parent84,d.parent135)
        evaluate(frames,ids,vectors,joblib.load(DEST/'pair_models.joblib'),json.loads((DEST/'rules.json').read_text()),'mixed_')
    else:
        frames=flow.panels()
        models=fit(masked.parents()['train'],ids,vectors)
        rules=calibrate(frames,ids,vectors,models)
        evaluate(frames,ids,vectors,models,rules,'')


if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('--mixed',action='store_true')
    main(args.parse_args().mixed)
