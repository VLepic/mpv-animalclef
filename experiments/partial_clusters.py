"""Repartition the members of two candidate groups with calibrated pair odds."""
import json

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score
from sklearn.model_selection import GroupKFold

from experiments.graphs import OUT, ROOT
from experiments.local_reference import load, episode, spot_baseline
from experiments.pattern_clusters import audit
from experiments.shared_reference import direct_features, fit_parts, probabilities, union_once

DEST = OUT/'68_partial_clusters'
PENALTIES = (0., .5, 1., 2., 4.)


def episode_base(rows,raw,ids,decoys,seed):
    q,known = episode(ids,rows,seed)
    return spot_baseline(rows,raw,q,known.union(decoys))


def proposals(model,rows,matrices,base,cut):
    x = direct_features(rows,matrices,base.index)[0]
    sim = probabilities(model,x,len(base))
    combined = union_once(base,sim,cut)
    old = base.to_numpy()
    touched = []
    for members in pd.Series(combined).groupby(combined,sort=False).indices.values():
        if len(set(old[members]))==2 and len(members)<=12:
            touched.append(members)
    return sim,combined,touched


def pair_inputs(sim,old):
    i,j = np.triu_indices(len(old),1)
    score = np.clip(sim[i,j],1.e-6,1-1.e-6)
    same = old[i]==old[j]
    return np.column_stack((logit(score),same)),i,j


def calibrate_odds(episodes):
    xs,ys = [],[]
    for base,truth,sim,_,_ in episodes:
        old = base.to_numpy()
        x,i,j = pair_inputs(sim,old)
        neighbors = sim.copy()
        np.fill_diagonal(neighbors,-1.)
        near = np.partition(neighbors,-5,axis=1)[:,-5]
        keep = (old[i]==old[j]) | (sim[i,j]>=np.minimum(near[i],near[j]))
        xs.append(x[keep])
        ys.append(truth[i[keep]]==truth[j[keep]])
    return LogisticRegression(C=.5,max_iter=500).fit(np.concatenate(xs),np.concatenate(ys))


def partial(base,sim,touched,odds,penalty):
    parent = base.to_numpy()
    out = parent.astype(object).copy()
    pieces = 0
    for members in touched:
        old = parent[members]
        sub = sim[np.ix_(members,members)]
        x,i,j = pair_inputs(sub,old)
        linked = old[i]==old[j]
        prior = odds.decision_function(x)
        cross = np.flatnonzero(~linked)
        anchor = cross[np.argmax(sub[i[cross],j[cross]])]
        # Bit zero is fixed to eliminate duplicate partitions with swapped labels.
        n = len(members)
        bits = np.arange(2**(n-1),dtype=np.int32)[:,None] >> np.arange(n-1) & 1
        parts = np.column_stack((np.zeros(len(bits),np.int8),bits))
        together = parts[:,i]==parts[:,j]
        updated = together.astype(float)-linked
        gain = updated@prior-penalty*(updated!=0).sum(axis=1)
        gain[~together[:,anchor]] = -np.inf
        best = gain.argmax()
        if gain[best]<=1.e-7:
            continue
        labels = list(dict.fromkeys(old))
        out[members] = np.asarray(labels)[parts[best]]
        pieces += int(parts[best].any())
    return out,pieces


def evaluate(base,truth,sim,whole,touched,odds,penalty):
    pred,count = partial(base,sim,touched,odds,penalty)
    results = []
    for stage,p in [('whole',whole),('partial',pred)]:
        row = audit(base.to_numpy(),p,truth)
        if truth is not None:
            row['delta'] = row['ari']-adjusted_rand_score(truth,base)
            row['good_edits'] = row['correct_added']+row['wrong_removed']
        row.update(stage=stage,partial_moves=(count if stage=='partial' else 0))
        results.append(row)
    return results,pred


def train(rows,raw,matrices,fit,cal):
    model,cuts,_ = fit_parts(rows,raw,matrices,{'fit':fit,'cal':cal},True)
    # Separate identities used to estimate odds from those used to set the change penalty.
    classes = np.random.default_rng(68).permutation(np.unique(rows.loc[cal].identity))
    odds_ids = cal[rows.loc[cal].identity.isin(classes[::2])]
    tune_ids = cal.difference(odds_ids)
    def batches(ids):
        batches = []
        for seed in range(691,695):
            base = episode_base(rows,raw,ids,fit,seed)
            sim,whole,groups = proposals(model,rows,matrices,base,cuts['merge'])
            batches.append((base,rows.loc[base.index].identity.to_numpy(),sim,whole,groups))
        return batches
    odds_samples = batches(odds_ids)
    tuning = batches(tune_ids)
    odds = calibrate_odds(odds_samples)
    trials = []
    for penalty in PENALTIES:
        scores = []
        for base,y,sim,_,touched in tuning:
            pred,_ = partial(base,sim,touched,odds,penalty)
            scores.append(adjusted_rand_score(y,pred))
        trials.append(np.mean(scores))
    penalty = max(p for p,val in zip(PENALTIES,trials,strict=True) if val>=max(trials)-.001)
    return model,cuts['merge'],calibrate_odds(odds_samples+tuning),penalty,trials


def main():
    rows,raw,matrices = load()
    groups = {k:pd.Index(g.image_id) for k,g in pd.read_csv(ROOT/'experiments/salamander_unordered/split.csv').groupby('role')}
    original = OUT/'65_local_reference'
    bases = {k:pd.read_csv(original/f'{k}_spots_all.csv',dtype={'base':str}).set_index('image_id').base
             for k in ('common','extra','test')}
    labelled = rows.index[rows.split.eq('train')]
    folds = GroupKFold(n_splits=3,shuffle=True,random_state=68)
    thirds = [labelled[j] for _,j in folds.split(labelled,groups=rows.loc[labelled].identity)]
    configs = {'archive':(groups['fit'],groups['cal'],bases)}
    for fold in range(3):
        held,fit,cal = thirds[fold],thirds[(fold+1)%3],thirds[(fold+2)%3]
        assert not set(rows.loc[held].identity) & set(rows.loc[fit.union(cal)].identity)
        samples = {f'seed_{seed}':episode_base(rows,raw,held,fit.union(cal),seed) for seed in (701,702,703)}
        configs[f'fold{fold}'] = (fit,cal,samples)
    metrics,settings = [],{}
    for name,(fit,cal,samples) in configs.items():
        model,cut,odds,penalty,trials = train(rows,raw,matrices,fit,cal)
        settings[name] = dict(cut=cut,penalty=penalty,tuning_aris=trials,coefficients=odds.coef_.tolist(),
                              intercept=odds.intercept_.tolist())
        for part,base in samples.items():
            sim,whole,touched = proposals(model,rows,matrices,base,cut)
            truth = None if part=='test' else rows.loc[base.index].identity.to_numpy()
            results,pred = evaluate(base,truth,sim,whole,touched,odds,penalty)
            for record in results:
                metrics.append(dict(run=name,part=part,images=len(base),**record))
            pd.DataFrame({'base':base,'whole':whole,'partial':pred}).to_csv(DEST/f'{name}_{part}.csv',index_label='image_id')
        print(name,cut,penalty,flush=True)
    table = pd.DataFrame(metrics)
    table.to_csv(DEST/'evaluation.csv',index=False)
    (DEST/'settings.json').write_text(json.dumps(settings,indent=2)+'\n')
    print(table.query("run=='archive'").to_string(index=False),flush=True)


if __name__ == '__main__':
    main()
