"""Measure opposite-side retrieval and cluster changes on identity-disjoint lynx."""
import json
from itertools import combinations

import joblib
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score, average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiments import lynx_markov_flow as flow
from experiments.graphs import META
from experiments.lynx_opposite_flanks import DEST
from experiments.lynx_masked_partition import DEST as PRIOR
from experiments.lynx_registered_fur import parents
from experiments.pattern_clusters import audit
from experiments.salamander_full_parent import disagreements

VARIANTS = ('frozen_native', 'frozen_aligned', 'lora_native', 'lora_aligned')
WEIGHTS = (0., .25, .50, .75, 1.)


def pairs(base, p, ids, vectors):
    pos = ids.get_indexer(base.index)
    orientation = META.orientation.loc[base.index].to_numpy()
    a, b = np.triu_indices(len(base), 1)
    left = np.flatnonzero((pos >= 0) & (orientation == 'left'))
    right = np.flatnonzero((pos >= 0) & (orientation == 'right'))
    available = (pos[a] >= 0) & (pos[b] >= 0) & (orientation[a] != orientation[b])
    assert available.sum() == len(left)*len(right)
    cols = {}
    for method, matrix in vectors.items():
        local = matrix[pos[left]] @ matrix[pos[right]].T
        fifth_left = np.partition(local, -5, axis=1)[:, -5]
        fifth_right = np.partition(local, -5, axis=0)[-5, :]
        margin = local - np.maximum(fifth_left[:,None], fifth_right)
        out = []
        for mat in (local, margin):
            full = np.zeros((len(base),len(base)),dtype=np.float32)
            full[np.ix_(left,right)], full[np.ix_(right,left)] = mat, mat.T
            out.append(full[a[available],b[available]])
        cols[method] = np.column_stack((logit(np.clip(p[available], 1e-8, 1-1e-8)), *out))
    return available, cols


def retrieval(panel, method, ids, eligible, values):
    a,b = np.triu_indices(len(ids), 1)
    a,b = a[eligible],b[eligible]
    y = META.identity.loc[ids].to_numpy()
    ok = y[a] == y[b]
    if not ok.any():
        return {}
    queries = np.unique(np.r_[a[ok],b[ok]])
    matrix = np.full((len(ids),len(ids)), -np.inf)
    matrix[a,b] = matrix[b,a] = values
    picks = matrix[queries].argmax(axis=1)
    hits = y[queries] == y[picks]
    animals = pd.DataFrame({'y':y[queries],'hit':hits}).groupby('y').hit.mean()
    return dict(panel=panel, method=method, pairs=len(a), positives=int(ok.sum()), ap=average_precision_score(ok,values),
                queries=len(queries), hits=int(hits.sum()), animals=len(animals), animal_average=float(animals.mean()))


def partition(original, new, eligible, weight):
    p = original.copy()
    p[eligible] = (1-weight)*p[eligible] + weight*new
    return fcluster(linkage(1-p, method='average'), .7, criterion='distance')


def main():
    with np.load(PRIOR/'vectors.npz') as data:
        prior_vectors = dict(data)
    prior_ids = pd.Index(prior_vectors.pop('ids'))
    prior_models = joblib.load(PRIOR/'pair_models.joblib')
    with np.load(DEST/'vectors.npz') as data:
        vectors = {k:data[k] for k in VARIANTS}
        ids = pd.Index(data['ids'])
    frames = {'train': (parents()['train'], None), **flow.panels()}
    settings, rankings, models, cache, checks = [], [], {}, {}, []
    for panel, (base, old) in frames.items():
        print('scores', panel, flush=True)
        p = flow.probability(base, prior_ids, prior_vectors, prior_models)
        eligible, features = pairs(base, p, ids, vectors)
        a,b = np.triu_indices(len(base), 1)
        if panel == 'train':
            y = META.identity.loc[base.index].to_numpy()
            target = (y[a] == y[b])[eligible]
            for method in VARIANTS:
                models[method] = make_pipeline(StandardScaler(), LogisticRegression(C=.3, max_iter=400)).fit(features[method],target)
            continue
        error = disagreements(fcluster(linkage(1-p, method='average'), .7, criterion='distance'), old.to_numpy())
        assert error == 0
        checks.append(dict(panel=panel, differences=error))
        new = {m:models[m].predict_proba(features[m])[:,1] for m in VARIANTS}
        y = META.identity.loc[base.index].to_numpy() if panel != 'test' else None
        if y is not None:
            rankings.append(retrieval(panel,'parent_probability',base.index,eligible,p[eligible]))
            pos = prior_ids.get_indexer(base.index)
            native = prior_vectors['adapted'][pos] @ prior_vectors['adapted'][pos].T
            rankings.append(retrieval(panel,'parent_embedding',base.index,eligible,native[a[eligible],b[eligible]]))
            for method in VARIANTS:
                rankings.append(retrieval(panel,method,base.index,eligible,features[method][:,1]))
                rankings.append(retrieval(panel,method+'_verified',base.index,eligible,new[method]))
        if panel.startswith('cal'):
            samples = flow.capped_samples(y)
            old = old.to_numpy()
            base_full = adjusted_rand_score(y,old)
            base_cap = np.mean([adjusted_rand_score(y[s],old[s]) for s in samples])
            for method in VARIANTS:
                for weight in WEIGHTS:
                    pred = partition(p,new[method],eligible,weight)
                    cap = np.mean([adjusted_rand_score(y[s],pred[s]) for s in samples])
                    settings.append(dict(panel=panel,method=method,weight=weight,
                                         full=adjusted_rand_score(y,pred)-base_full,capped=cap-base_cap))
        else:
            cache[panel] = (p,eligible,new)
    pd.DataFrame(checks).to_csv(DEST/'parent_checks.csv',index=False)
    grid = pd.DataFrame(settings)
    grid.to_csv(DEST/'calibration.csv',index=False)
    grouped = grid.groupby(['method','weight'],as_index=False)[['full','capped']].mean()
    grouped['criterion'] = grouped[['full','capped']].min(axis=1)
    grouped = grouped.sort_values(['criterion','weight'],ascending=[False,True])
    grouped.to_csv(DEST/'settings.csv',index=False)
    choices = grouped.drop_duplicates('method').set_index('method')
    ranking = pd.DataFrame(rankings)
    ranking.to_csv(DEST/'retrieval.csv',index=False)
    evaluations, sensitivity = [], []
    for panel,(p,eligible,new) in cache.items():
        print('evaluate',panel,flush=True)
        base, prior = frames[panel]
        old = prior.to_numpy()
        y = META.identity.loc[base.index].to_numpy() if panel!='test' else None
        output = base.to_frame('parent84')
        output['parent135'] = old
        for method in VARIANTS:
            for rule,weight in [('calibrated', choices.at[method,'weight']), ('fixed_half',.5)]:
                pred = partition(p,new[method],eligible,weight)
                result = audit(old,pred,y)
                if y is not None:
                    result['delta'] = result['ari']-adjusted_rand_score(y,old)
                    result['macro_delta'] = result['delta']/4
                    if method == 'lora_aligned' and rule == 'calibrated':
                        for animal in np.unique(y):
                            take = y != animal
                            change = adjusted_rand_score(y[take],pred[take])-adjusted_rand_score(y[take],old[take])
                            sensitivity.append(dict(panel=panel,omitted=animal,delta=change))
                evaluations.append(dict(panel=panel,method=method,rule=rule,weight=weight,**result))
                output[method+'_'+rule] = pred
        output.to_csv(DEST/f'{panel}_predictions.csv')
    evaluation = pd.DataFrame(evaluations)
    evaluation.to_csv(DEST/'evaluation.csv',index=False)
    pd.DataFrame(sensitivity).to_csv(DEST/'leave_one_out.csv',index=False)
    overlap = []
    for a,b in combinations(cache,2):
        x,y = frames[a][0].index,frames[b][0].index
        overlap.append(dict(first=a,second=b,shared_photos=len(x.intersection(y)),
                            shared_known_identities=len(set(META.identity.loc[x].dropna()) & set(META.identity.loc[y].dropna()))))
    pd.DataFrame(overlap).to_csv(DEST/'overlap.csv',index=False)
    d = evaluation[(evaluation.method=='lora_aligned')&(evaluation.rule=='calibrated')].set_index('panel')
    top = ranking.pivot(index='panel',columns='method',values='hits').loc[['mixed','full_capped']]
    qualifies = (d.loc[['mixed','full_capped','unseen'],'delta'].gt(0).all() and d.loc[['panel_a','panel_b'],'delta'].mean()>0
                 and (top.lora_aligned > top.frozen_aligned).all() and d.at['test','added'] + d.at['test','removed'] > 0)
    (DEST/'decision.json').write_text(json.dumps({'qualified_for_transfer_check':bool(qualifies)},indent=2)+'\n')
    print(choices.to_string(),top[VARIANTS[-1]].to_string(),d[['delta','added','removed']].to_string(),sep='\n')


if __name__ == '__main__':
    main()
