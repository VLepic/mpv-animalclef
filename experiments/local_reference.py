"""Use local spot matches to identify gallery animals, with open-set controls."""
import json
from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, normalize

from experiments.graphs import META, OUT, ROOT
from experiments.local_reference_cache import DEST, SOURCE
from experiments.lora_evaluate import cluster
from experiments.pattern_clusters import audit
from experiments.reference_gallery import candidates, best, hidden_labels


def load():
    with np.load(DEST/'scores.npz') as data:
        rows = META.loc[data['image_id']]
        raw = data['spots']
    sim = []
    for path,col in [(OUT/'62_reference_gallery/salamander/miew.npz','vectors'),
                     (OUT/'60_species_lora/salamander/vectors.npz','adapted')]:
        with np.load(path) as src:
            pos = pd.Index(src['image_id']).get_indexer(rows.index)
            assert (pos>=0).all()
            vec = normalize(src[col][pos])
            sim.append(vec@vec.T)
    counts = np.load(next((SOURCE/'local_features').glob('D_spots*/counts.npy')))
    denom = np.sqrt(np.maximum(1, counts[:,None].astype('f')*counts[None,:]))
    sim.extend((np.log1p(raw.astype('f')),raw/denom))
    return rows,raw,sim


def pool(rows, matrices, query, refs):
    q,r = rows.index.get_indexer(query),rows.index.get_indexer(refs)
    assert min(q.min(),r.min())>=0 and not len(np.intersect1d(q,r))
    truth = rows.identity.iloc[r].to_numpy()
    names, counts = np.unique(truth,return_counts=True)
    r = r[np.argsort(truth,kind='stable')]
    start = np.r_[0,np.cumsum(counts[:-1])]
    return names,[np.maximum.reduceat(m[np.ix_(q,r)],start,axis=1) for m in matrices]


def episode(pool_ids, rows, seed):
    rng = np.random.default_rng(seed)
    subset = rows.loc[pool_ids]
    query, refs = [],[]
    for _,g in subset.groupby('identity'):
        photos = rng.permutation(g.index)
        if len(photos)>=2 and rng.random()<.55:
            n = max(1,len(photos)//2)
            refs.extend(photos[:n])
            query.extend(photos[n:])
        else:
            query.extend(photos)
    return pd.Index(query),pd.Index(refs)


def learn(rows, matrices, fit, cal):
    def samples(ids, negatives, seeds):
        batches, values = [],[]
        for seed in seeds:
            q,known = episode(ids,rows,seed)
            names,scores = pool(rows,matrices,q,known.union(negatives))
            frame,x,_ = candidates((names,scores),[])
            source = frame['query'].to_numpy()
            frame['image_id'] = q[source]
            frame['truth'] = rows.loc[q[source]].identity.to_numpy()
            frame['present'] = frame.truth.isin(names)
            frame['query'] = source + seed*len(rows)
            batches.append(frame)
            values.append(x)
        return pd.concat(batches,ignore_index=True),np.concatenate(values)
    train,x = samples(fit,cal,range(40,46))
    model = make_pipeline(StandardScaler(),LogisticRegression(C=.25,max_iter=500))
    model.fit(x,train.candidate.eq(train.truth))
    calibration,x = samples(cal,fit,range(80,86))
    votes = best(calibration,model.predict_proba(x)[:,1]).sort_values('prob',ascending=False)
    precision = votes.candidate.eq(votes.truth).cumsum()/np.arange(1,len(votes)+1)
    false_ok = (~votes.present).cumsum() <= .02*(~votes.present).sum()
    enough = (~votes.image_id.duplicated()).cumsum().ge(10)&(~votes.candidate.duplicated()).cumsum().ge(3)
    ok = precision.ge(.98)&false_ok&enough&~votes.prob.duplicated(keep='last')
    threshold = float(votes.prob[ok].min()) if ok.any() else 1.01
    return model,threshold,votes


def correct(base, votes, threshold):
    parent = base.astype(str).to_numpy()
    split = parent.copy().astype(object)
    good = votes.prob.to_numpy()>=threshold
    assigned = votes.candidate.to_numpy()
    for name,members in base.groupby(base,sort=False).indices.items():
        if 2<=len(members)<=12 and good[members].all():
            groups, inverse = np.unique(assigned[members],return_inverse=True)
            if len(groups)>1:
                split[members] = [f'{name}_ref{i}' for i in inverse]
    anchors = {}
    for name,members in pd.Series(split).groupby(split,sort=False).indices.items():
        supporting = members[good[members]]
        if not len(supporting) or 2*len(supporting)<len(members):
            continue
        identities = np.unique(assigned[supporting])
        if len(identities)==1:
            strength = float(votes.prob.iloc[supporting].mean())
            anchors.setdefault(identities[0],[]).append((name,members,strength))
    result = split.copy()
    for groups in anchors.values():
        choices = sorted(combinations(groups,2),key=lambda p:-min(p[0][2],p[1][2]))
        used = set()
        for (one,left,_),(two,right,_) in choices:
            if one in used or two in used or len(left)*len(right)>36:
                continue
            result[right] = one
            used.update((one,two))
    return split,result


def spot_baseline(rows, raw, ids, refs):
    q,r = rows.index.get_indexer(ids),rows.index.get_indexer(refs)
    s = raw[np.ix_(q,r)]
    best = s.argmax(axis=1)
    known = s.max(axis=1)>=48
    groups = np.empty(len(q),dtype=object)
    groups[known] = ['ref_'+label for label in rows.identity.iloc[r[best[known]]]]
    rejected = q[~known]
    if len(rejected):
        new = cluster(raw[np.ix_(rejected,rejected)].astype(float)/256,24/256)
        groups[~known] = [f'new_{k}' for k in new]
    return pd.Series(groups,index=ids)


def run():
    rows,raw,matrices = load()
    split = pd.read_csv(ROOT/'experiments/salamander_unordered/split.csv')
    ids = {k:pd.Index(g.image_id) for k,g in split.groupby('role')}
    seed = np.random.default_rng(65)
    train = rows.index[rows.split.eq('train')]
    spare = train.difference(ids['fit'].union(ids['cal']).union(ids['eval']))
    extra = pd.Index(seed.choice(spare,len(spare)//2,replace=False))
    # Keep both evaluated photo cohorts disjoint from the reference photos.
    permitted = train.difference(ids['eval'].union(extra))
    common = pd.read_csv(OUT/'63_salamander_pattern/eval_selected.csv',dtype={'after':str}).set_index('image_id').after
    assert set(common.index)==set(ids['eval']) and not len(extra.intersection(common.index))
    parent = pd.read_csv(OUT/'63_salamander_pattern/autonomous.csv').set_index('image_id').cluster
    bases = dict(common=common,extra=spot_baseline(rows,raw,extra,permitted),test=parent.loc[ids['test']])
    results,config = [],{}
    for method,src in [('embeddings',matrices[:2]),('spots',matrices)]:
        model,cut,votes = learn(rows,src,ids['fit'],ids['cal'])
        votes.to_csv(DEST/f'calibration_{method}.csv',index=False)
        config[method] = cut
        for part,base in bases.items():
            truth = None if part=='test' else rows.loc[base.index].identity.to_numpy()
            names,scores = pool(rows,src,base.index,train if part=='test' else permitted)
            scenarios = {'all':[]}
            if truth is not None:
                scenarios.update({'unknown':np.unique(truth)})
                scenarios.update({f'mixed{i}':hidden_labels(truth,905+i) for i in range(4)})
            for case,hidden in scenarios.items():
                frame,x,valid = candidates((names,scores),hidden)
                votes = best(frame,model.predict_proba(x)[:,1])
                parts, result = correct(base,votes,cut)
                assignments = pd.DataFrame({'base':base.to_numpy(),'split':parts,'repaired':result,
                                            'proposed_identity':votes.candidate,'probability':votes.prob})
                assignments.index = base.index
                assignments.to_csv(DEST/f'{part}_{method}_{case}.csv',index_label='image_id')
                accepted = votes.prob.ge(cut).to_numpy()
                for stage in ('base','split','repaired'):
                    measures = audit(base.to_numpy(),assignments[stage].to_numpy(),truth)
                    if truth is not None:
                        measures.update(unknown_accepted=int((~np.isin(truth,valid)&accepted).sum()),
                                        wrong_votes=int((votes.candidate.to_numpy()[accepted]!=truth[accepted]).sum()))
                    results.append(dict(method=method,part=part,case=case,stage=stage,
                                        accepted=int(accepted.sum()),**measures))
        print(method,cut,flush=True)
    table = pd.DataFrame(results)
    table.to_csv(DEST/'evaluation.csv',index=False)
    (DEST/'thresholds.json').write_text(json.dumps(config,indent=2)+'\n')
    candidates_for_next_day = []
    for stage in ('split','repaired'):
        selected = table.query("method=='spots' and stage==@stage").copy()
        baseline = table.query("method=='spots' and stage=='base'").set_index(['part','case']).ari
        selected['delta'] = [r.ari-baseline.loc[(r.part,r.case)] for r in selected.itertuples()]
        common_mix = selected[selected.part.eq('common') & selected.case.str.startswith('mixed')]
        extra_mix = selected[selected.part.eq('extra') & selected.case.str.startswith('mixed')]
        missing = selected.query("part=='common' and case=='unknown'").iloc[0]
        tested = selected.query("part=='test'").iloc[0]
        changed = (common_mix.added+common_mix.removed).sum()
        accuracy = float((common_mix.correct_added+common_mix.wrong_removed).sum()/max(1,changed))
        record = dict(stage=stage,mean_delta=float(common_mix.delta.mean()),
                      positive_masks=int((common_mix.delta>0).sum()),extra_delta=float(extra_mix.delta.mean()),
                      accuracy_of_edits=accuracy,all_unknown_delta=float(missing.delta),
                      test_edits=int(tested.added+tested.removed))
        record['passes'] = bool(record['mean_delta']>=.002 and record['positive_masks']>=3
                                and record['extra_delta']>0 and accuracy>.8 and missing.delta>=-.002
                                and record['test_edits']>0)
        candidates_for_next_day.append(record)
    (DEST/'decisions.json').write_text(json.dumps(candidates_for_next_day,indent=2)+'\n')
    print(table.query("case=='all' and stage=='repaired'").to_string(index=False),flush=True)


if __name__ == '__main__':
    run()
