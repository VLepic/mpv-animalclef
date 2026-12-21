"""Transfer labelled pair frequencies into the actual composition of lynx partitions."""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from experiments import lynx_markov_flow as flow
from experiments import lynx_masked_partition as masked
from experiments.conditional_submission import verified
from experiments.graphs import META, OUT

DEST = OUT/'190_lynx_projected_ari'
PARENT = OUT/'185_lynx_verified_small_merges'
LABELS = ['original','parent84','parent135','main']
CAL = [f'cal_{i}' for i in range(4)]
PANELS = ['mixed','full_capped','unseen','panel_a','panel_b',
          'panel_a_mix0','panel_a_mix1','panel_b_mix0','panel_b_mix1','test']
PROB = [.01,.05,.15,.30,.50,.75,.90]
SIZES = [2,8,32,128]


def ari(total, same_truth, same_prediction, correct_matches):
    expected = same_truth*same_prediction/total
    scale = (same_truth+same_prediction)/2 - expected
    return (correct_matches-expected)/scale if scale else 1.


def counts(values, codes, size):
    return np.bincount(codes, weights=values, minlength=size)


def catalogue(panel, images, vectors, models):
    frame=pd.read_csv(PARENT/f'{panel}_predictions.csv').set_index('image_id')
    p=flow.probability(frame.parent84,images,vectors,models)
    a,b=np.triu_indices(len(frame),1)
    labels=frame[LABELS].to_numpy()
    same=labels[a]==labels[b]
    identity=META.identity.loc[frame.index].to_numpy()
    keep=np.ones(len(a),bool) if panel=='test' else pd.notna(identity[a])&pd.notna(identity[b])
    a,b,p,same=a[keep],b[keep],p[keep],same[keep]
    animals=identity[a]==identity[b] if panel!='test' else None
    bins=np.searchsorted(PROB,p,side='right')
    decision=bins*16+same.astype(int)@np.array([8,4,2,1])
    key=decision
    for column in ('original','parent135'):
        sizes=frame[column].map(frame[column].value_counts()).to_numpy()
        cat=np.searchsorted(SIZES,np.maximum(sizes[a],sizes[b]))
        key=key*5+cat
    if panel=='test':
        sources = ['107_salamander_density_repeats/odevzdani','84_lynx_full_panel/odevzdani','135_lynx_masked_miew/odevzdani']
        for i, folder in enumerate(sources):
            receipt,csv=verified(OUT/folder)
            saved=pd.read_csv(csv).set_index('image_id').cluster.loc[frame.index].to_numpy()
            np.testing.assert_array_equal(saved[a]==saved[b],same[:,i])
    elif panel.startswith('cal'):
        keys=frame.index.to_numpy()
        ia,ib=keys[a],keys[b]
        assert keys.max()<10000
        return dict(pair=np.minimum(ia,ib)*10000+np.maximum(ia,ib),left=identity[a],right=identity[b],
                    bin=bins,decision=decision,stratum=key,truth=animals)
    else:
        known=pd.notna(identity)
        for i in range(len(LABELS)):
            exact=ari(len(a),animals.sum(),same[:,i].sum(),np.dot(animals.astype(float),same[:,i]))
            assert abs(exact-adjusted_rand_score(identity[known],labels[known,i])) < 1e-10
    return dict(bin=bins, decision=decision, stratum=key, prob=p, same=same,truth=animals)


def rates(cal, weights):
    y = cal.truth.to_numpy()*weights
    n_bins,n_decision,n_stratum=8,128,3200
    denominator=counts(weights,cal.bin,n_bins)
    rate=(counts(y,cal.bin,n_bins)+.5)/(denominator+1)
    mass=counts(weights,cal.decision,n_decision)
    middle=(counts(y,cal.decision,n_decision)+12*rate[np.arange(n_decision)//16])/(mass+12)
    mass=counts(weights,cal.stratum,n_stratum)
    full=(counts(y,cal.stratum,n_stratum)+20*middle[np.arange(n_stratum)//25])/(mass+20)
    return rate,full,mass


def gains(same, posterior):
    # posterior is the expected probability of each pair representing one animal.
    p=same.sum(axis=0).astype(float)
    total_correct=same.T @ posterior.astype(float)
    return np.array([ari(len(posterior),posterior.sum(),n,t) for n,t in zip(p,total_correct,strict=True)])


def main():
    with np.load(masked.DEST/'vectors.npz') as data:
        vectors=dict(data)
    ids=pd.Index(vectors.pop('ids'))
    models=joblib.load(masked.DEST/'pair_models.joblib')
    cal=pd.concat([pd.DataFrame(catalogue(panel,ids,vectors,models)) for panel in CAL],ignore_index=True)
    weights=1/cal.pair.map(cal.pair.value_counts()).to_numpy()
    assert np.isclose(weights.sum(),cal.pair.nunique())
    basic,full,mass=rates(cal,weights)
    cal_ids=set(cal.left)|set(cal.right)
    stats,sensitivity,support=[],[],[]
    for panel in PANELS:
        data=catalogue(panel,ids,vectors,models)
        same=data['same']
        truth=data['truth']
        if truth is not None:
            keys=pd.read_csv(PARENT/f'{panel}_predictions.csv').image_id
            assert set(META.identity.loc[keys].dropna()).isdisjoint(cal_ids)
        methods={'raw':data['prob'],'score_bin':basic[data['bin']],'composition':full[data['stratum']]}
        if truth is not None:
            methods['measured']=truth.astype(float)
        for method,prob in methods.items():
            score=gains(same,prob)
            for i,name in enumerate(LABELS):
                stats.append(dict(panel=panel, method=method, model=name, pairs=len(prob), ari=score[i],
                                  delta=score[i]-score[0], predicted_same=prob.mean()))
        for i in (1,2,3):
            changed=same[:,0]!=same[:,i]
            where=mass[data['stratum'][changed]]
            support.append(dict(panel=panel,model=LABELS[i],changes=int(changed.sum()),
                                unseen=int(np.sum(where==0)),below20=int(np.sum(where<20)),
                                median_cal_pairs=float(np.median(where)) if len(where) else None))
        if panel=='test':
            for name in sorted(cal_ids):
                take=weights*((cal.left!=name)&(cal.right!=name)).to_numpy()
                _,posterior,_=rates(cal,take)
                score=gains(same,posterior[data['stratum']])
                for i,branch in enumerate(LABELS[1:],1):
                    sensitivity.append(dict(omitted=name, model=branch, delta=score[i]-score[0]))
    result=pd.DataFrame(stats)
    result.to_csv(DEST/'projection.csv',index=False)
    pd.DataFrame(support).to_csv(DEST/'calibration_support.csv',index=False)
    pd.DataFrame(sensitivity).to_csv(DEST/'sensitivity.csv',index=False)
    (DEST/'source.json').write_text(json.dumps({'unique_calibration_pairs':cal.pair.nunique(),
        'calibration_rows':len(cal),'calibration_animals':len(cal_ids),'labelled_panels_verified':9,
        'submitted_lynx_partitions_verified':3},indent=2)+'\n')
    print(result.query("method in ['composition','measured'] and model in ['parent135','main']")
          .pivot(index='panel',columns=['model','method'],values='delta').to_string(),flush=True)


if __name__=='__main__':
    main()
