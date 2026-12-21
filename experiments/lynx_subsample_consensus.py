"""Estimate whole-panel lynx partitions from repeated subsamples of masked-body scores."""
import argparse
import json

import joblib
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import cut_tree, fcluster, linkage
from scipy.special import expit
from scipy.spatial.distance import squareform
from sklearn.metrics import adjusted_rand_score

from experiments import lynx_markov_flow as flow
from experiments import lynx_masked_partition as masked
from experiments.graphs import META, OUT
from experiments.pattern_clusters import audit
from experiments.salamander_full_parent import disagreements

DEST = OUT/'165_lynx_subsample_consensus'
MIX = OUT/'164_lynx_mixed_neighbours'
METHODS = ('majority80','majority60','fixed_affinity','same_number')


def fixed_terms(model, fields):
    scaler,reg = model.steps[0][1], model.steps[1][1]
    weights = reg.coef_[0]/scaler.scale_
    constant = float(reg.intercept_[0] - np.dot(scaler.mean_,weights))
    assert np.array_equal(scaler.feature_names_in_,fields)
    return dict(zip(fields,weights,strict=True)),constant


class PairScores:
    def __init__(self, base, ids, vectors, models):
        pos = ids.get_indexer(base.index)
        assert pos.min() >= 0
        self.valid = vectors['valid'][pos].astype(bool)
        self.sim = {}
        views = META.orientation.loc[base.index].fillna('').to_numpy()
        flank = np.isin(views,['left','right'])
        both = flank[:,None]&flank
        group = base.to_numpy()
        self.fixed, self.margin = {}, {}
        for m in ('whole','adapted'):
            w, constant = fixed_terms(models[m], masked.columns(m))
            static = (constant + w['same_group']*(group[:,None]==group)
                      + w['same_flank']*(both & (views[:,None]==views)) + w['opposite']*(both & (views[:,None]!=views)))
            for key in masked.INPUTS[m]:
                if key not in self.sim:
                    v = vectors[key][pos]
                    self.sim[key] = (v @ v.T).clip(-1,1)
                static += (w[key]+w[key+'_margin'])*self.sim[key].astype(np.float64)
            self.fixed[m] = static
            self.margin[m] = {key:w[key+'_margin'] for key in masked.INPUTS[m]}

    def probabilities(self, positions):
        a,b = np.triu_indices(len(positions),1)
        a,b = positions[a],positions[b]
        eligible = self.valid[a]&self.valid[b]
        valid = self.valid[positions]
        limits = {}
        for key,mat in self.sim.items():
            local = mat[np.ix_(positions,positions)]
            np.fill_diagonal(local,-np.inf)
            if key!='whole':
                local[:,~valid] = -np.inf
            kth = np.full(len(mat),np.nan)
            kth[positions] = np.partition(local,-5,axis=1)[:,-5]
            limits[key] = np.maximum(kth[a],kth[b])
        values = self.fixed['whole'][a,b]-self.margin['whole']['whole']*limits['whole']
        special = self.fixed['adapted'][a[eligible],b[eligible]]
        for key,coef in self.margin['adapted'].items():
            special -= coef*limits[key][eligible]
        values[eligible] = special
        return expit(values)


def draws(base):
    rng = np.random.default_rng(165)
    orientation = META.orientation.loc[base.index].fillna('unknown').to_numpy()
    for repeat in range(8):
        folds = np.empty(len(base),dtype=int)
        for side in sorted(set(orientation)):
            seq = rng.permutation(np.flatnonzero(orientation==side))
            folds[seq] = (np.arange(len(seq))+rng.integers(5)) % 5
        for leave in range(5):
            keep = folds!=leave
            yield repeat, np.flatnonzero(keep),np.flatnonzero(keep & (folds!=(leave+1)%5))


def coassign(probability):
    return fcluster(linkage(1-probability,method='average'),.7,criterion='distance')


def add_votes(counter, exposure, ix, labels):
    index = np.ix_(ix,ix)
    exposure[index] += 1
    counter[index] += labels[:,None]==labels


def consensus(count,total,n_groups=None):
    assert total.min()>0 and np.array_equal(count,count.T) and np.array_equal(count.diagonal(),total.diagonal())
    tree = linkage(squareform(1-count.astype(float)/total,checks=False),method='average')
    if n_groups is not None:
        return cut_tree(tree,n_clusters=n_groups).ravel()
    return fcluster(tree,.5,criterion='distance')


def run_panel(panel, base, old, ids, vectors, models):
    get = PairScores(base,ids,vectors,models)
    n = len(base)
    whole = np.arange(n)
    p = flow.probability(base,ids,vectors,models)
    known = coassign(p)
    check = dict(panel=panel,original_difference=disagreements(known,old),
                 full_max_error=float(np.max(np.abs(p-get.probabilities(whole)))),
                 full_pair_diff=disagreements(coassign(get.probabilities(whole)),known))
    assert check['original_difference']==0
    full = squareform(p)
    kinds=('majority80','majority60','fixed_affinity')
    counts = {k:np.zeros((2,n,n),np.uint8) for k in kinds}
    exposure = {k:np.zeros((2,n,n),np.uint8) for k in kinds}
    for draw,(rep,large,small) in enumerate(draws(base)):
        for mode,ix in [('majority80',large),('majority60',small),('fixed_affinity',large)]:
            if mode=='fixed_affinity':
                values = squareform(full[np.ix_(ix,ix)],checks=False)
            else:
                values = get.probabilities(ix)
                if draw==0 and mode=='majority80':
                    direct=flow.probability(base.iloc[ix],ids,vectors,models)
                    check['sample_max_error']=float(np.max(np.abs(values-direct)))
                    check['sample_pair_diff']=disagreements(coassign(values),coassign(direct))
            labels=coassign(values)
            add_votes(counts[mode][rep//4],exposure[mode][rep//4],ix,labels)
    assert max(check['full_max_error'],check['sample_max_error'])<.00003
    assert check['full_pair_diff']==check['sample_pair_diff']==0,check
    preds,stability={},[]
    old_groups=len(np.unique(old))
    for method in METHODS:
        key='majority80' if method=='same_number' else method
        count,total=counts[key],exposure[key]
        n_groups=old_groups if method=='same_number' else None
        pred=consensus(count.sum(axis=0),total.sum(axis=0),n_groups)
        half=[consensus(c,t,n_groups) for c,t in zip(count,total,strict=True)]
        a,b=np.triu_indices(n,1)
        first,second,all_groups=[(x[a]==x[b]) ^ (old[a]==old[b]) for x in [*half,pred]]
        union=(first|second).sum()
        stability.append(dict(panel=panel,method=method,half1=first.sum(),half2=second.sum(),full=all_groups.sum(),
                              half_edit_jaccard=float((first&second).sum()/union) if union else 1.,
                              min_votes=int(total[:,a,b].sum(axis=0).min()),max_votes=int(total[:,a,b].sum(axis=0).max())))
        preds[method]=pred
    if panel=='test':
        np.savez_compressed(DEST/'competition_votes.npz',ids=base.index.to_numpy(),
                            **{key:counts[key] for key in kinds},**{key+'_included':exposure[key] for key in kinds})
    return preds,stability,check


def main(mixed):
    with np.load(masked.DEST/'vectors.npz') as data:
        vectors=dict(data)
    ids=pd.Index(vectors.pop('ids'))
    models=joblib.load(masked.DEST/'pair_models.joblib')
    if mixed:
        frames={}
        for g in ('a','b'):
            for i in range(2):
                k=f'panel_{g}_mix{i}'
                d=pd.read_csv(MIX/f'{k}_predictions.csv').set_index('image_id')
                frames[k]=(d.parent84,d.parent135)
        prefix='mixed_'
    else:
        frames={k:v for k,v in flow.panels().items() if k=='cal' or not k.startswith('cal')}
        prefix=''
    stats,checks,stability,omit=[],[],[],[]
    for name,(base,prior) in frames.items():
        print(name,flush=True)
        old=prior.to_numpy()
        predictions,trace,check=run_panel(name,base,old,ids,vectors,models)
        checks.append(check)
        stability.extend(trace)
        out=base.to_frame('parent84')
        out['parent135']=old
        truth=META.identity.loc[base.index].dropna()
        take=base.index.isin(truth.index)
        for method,pred in predictions.items():
            out[method]=pred
            total=audit(old,pred,None)
            info=dict(full_added=total['added'],full_removed=total['removed'])
            if len(truth):
                y=truth.to_numpy()
                row=audit(old[take],pred[take],y)
                delta=row['ari']-adjusted_rand_score(y,old[take])
                info.update(**row,delta=delta,macro_delta=delta/4,delta_to84=row['ari']-adjusted_rand_score(y,base[take]))
                if method=='majority80':
                    for animal in np.unique(y):
                        mask=y!=animal
                        if mask.any():
                            change=adjusted_rand_score(y[mask],pred[take][mask])-adjusted_rand_score(y[mask],old[take][mask])
                            omit.append(dict(panel=name,omitted=animal,delta=change))
            stats.append(dict(panel=name,method=method,known=len(truth),**info))
        out.to_csv(DEST/f'{name}_predictions.csv')
        pd.DataFrame(stats).to_csv(DEST/f'{prefix}evaluation.csv',index=False)
        pd.DataFrame(checks).to_csv(DEST/f'{prefix}reproduction.csv',index=False)
        pd.DataFrame(stability).to_csv(DEST/f'{prefix}stability.csv',index=False)
        pd.DataFrame(omit).to_csv(DEST/f'{prefix}leave_one_out.csv',index=False)
    result=pd.DataFrame(stats)
    primary=result[result.method=='majority80'].set_index('panel')
    if not mixed:
        qualifies=primary.loc[['mixed','full_capped','unseen'],'delta'].gt(0).all() and primary.loc[['panel_a','panel_b'],'delta'].mean()>0
        (DEST/'decision.json').write_text(json.dumps({'qualified_on_labelled_panels':bool(qualifies)},indent=2)+'\n')
    print(primary[['known','delta','delta_to84','full_added','full_removed']].to_string(),flush=True)


if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('--mixed',action='store_true')
    main(args.parse_args().mixed)
