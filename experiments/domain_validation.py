"""Audit past model choices against an image-only estimate of domain shift."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiments.graphs import META, OUT, ROOT

DEST = OUT/'66_domain_validation'


def weights(kind):
    with np.load(OUT/'60_species_lora'/kind/'vectors.npz') as data:
        rows = META.loc[data['image_id']]
        vectors = data['frozen']
    test = rows.split.eq('test').to_numpy()
    parent = pd.read_csv(OUT/'63_salamander_pattern/autonomous.csv').set_index('image_id').cluster
    groups = rows.identity.astype(object).copy()
    groups.loc[test] = parent.loc[rows.index[test]].to_numpy()
    pred = np.zeros(len(rows))
    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=66)
    for fit,valid in folds.split(vectors,test,groups):
        assert not set(groups.iloc[fit]).intersection(groups.iloc[valid])
        model = make_pipeline(StandardScaler(),LogisticRegression(C=.01,max_iter=400,class_weight='balanced'))
        model.fit(vectors[fit],test[fit])
        pred[valid] = model.predict_proba(vectors[valid])[:,1]
    ratio = pred/np.maximum(1.e-9,1-pred)
    w = np.clip(ratio,.1,10)
    report = pd.DataFrame({'is_test':test,'probability':pred,'weight':w},index=rows.index)
    report.to_csv(DEST/f'{kind}_weights.csv')
    return report.weight,dict(kind=kind,auc=roc_auc_score(test,pred),train=int((~test).sum()),test=int(test.sum()),
                              effective_train=w[~test].sum()**2/(w[~test]**2).sum())


def weighted_ari(y, pred, w):
    # Sum of w_i*w_j in each cell, omitting the self-pairs exactly.
    def pairs(groups):
        total = np.bincount(groups,weights=w)
        return (total@total-w@w)/2
    y = pd.factorize(y)[0]
    p = pd.factorize(pred)[0]
    total = (w.sum()**2-w@w)/2
    left,right = pairs(y),pairs(p)
    both = pairs(y*(p.max()+1)+p)
    expected = left*right/total
    denominator = (left+right)/2-expected
    return (both-expected)/denominator if denominator>1.e-12 else 1.


def histories():
    def read(rel,col):
        return pd.read_csv(ROOT/rel).set_index('image_id')[col].astype(str)
    turtle = 'experiments/60_species_lora/turtle/common_clusters.csv'
    base = read(turtle,'frozen_base')
    yield 'turtle','59_graf',base,read('experiments/turtle_image/holdout.csv','cluster'),-.04773
    yield 'turtle','60_LoRA',base,read(turtle,'adapted_corrected'),.00031
    yield 'turtle','61_shoda',base,read('experiments/61_lora_consensus/turtle/common_adapted.csv','cluster'),0.
    lynx = 'experiments/lynx_pair_verifier/predictions.csv'
    yield 'lynx','43_Miew',read(lynx,'base'),read(lynx,'cosine'),-.01215
    sal = 'experiments/salamander_unordered/holdout.csv'
    yield 'salamander','49_skvrny',read(sal,'baseline'),read(sal,'split_veto'),0.
    shape = 'experiments/63_salamander_pattern/eval_selected.csv'
    yield 'salamander','63_narovnani',read(shape,'before'),read(shape,'after'),.00055


def main():
    banks,domains = {},[]
    for kind in ('lynx','salamander','turtle'):
        banks[kind],report = weights(kind)
        domains.append(report)
    results = []
    for kind,experiment,base,after,public in histories():
        ids = base.index
        assert ids.is_unique and set(ids)==set(after.index)
        y = META.loc[ids].identity.to_numpy()
        w = banks[kind].loc[ids].to_numpy()
        before,after = base.to_numpy(),after.loc[ids].to_numpy()
        for mode,weight in [('unweighted',np.ones(len(y))),('weighted',w)]:
            change = weighted_ari(y,after,weight)-weighted_ari(y,before,weight)
            if mode=='unweighted':
                assert np.isclose(change,adjusted_rand_score(y,after)-adjusted_rand_score(y,before),atol=1.e-10)
            jackknife = []
            for identity in np.unique(y):
                keep = y!=identity
                jackknife.append(weighted_ari(y[keep],after[keep],weight[keep])-weighted_ari(y[keep],before[keep],weight[keep]))
            results.append(dict(kind=kind,experiment=experiment,mode=mode,local_delta=change,public_delta=public,
                                effective=weight.sum()**2/(weight@weight), min_leave_one=min(jackknife),max_leave_one=max(jackknife)))
    pd.DataFrame(domains).to_csv(DEST/'domains.csv',index=False)
    pd.DataFrame(results).to_csv(DEST/'retrospective.csv',index=False)
    print(pd.DataFrame(domains).to_string(index=False),pd.DataFrame(results).to_string(index=False),sep='\n',flush=True)


if __name__ == '__main__':
    main()
