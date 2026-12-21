"""Measure cross-view retrieval and changes to natural salamander clusters."""
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score, average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiments.graphs import META
from experiments.pattern_clusters import audit
from experiments.salamander_gland_registration import DEST, GEOMETRY, splits


def reciprocal(frame):
    best = np.ones(len(frame),bool)
    for endpoint in ('top','right'):
        ranks = frame.groupby(endpoint).score.rank(method='max',ascending=False)
        best &= ranks.eq(1).to_numpy()
    return frame.loc[best].sort_values('score',ascending=False)


def threshold(frame):
    votes = reciprocal(frame)
    if votes.empty:
        return None
    correct = votes.same.to_numpy(dtype=bool)
    unique = META.loc[votes.top].identity.where(correct).drop_duplicates()
    counts = votes.top.map(dict.fromkeys(unique.index[unique.notna()],1)).fillna(0).cumsum()
    allowed = (np.cumsum(correct)>=.95*np.arange(1,len(votes)+1)) & counts.ge(3) & ~votes.score.duplicated(keep='last')
    return float(votes.loc[allowed,'score'].min()) if allowed.any() else None


def merge(base,votes,cut,mode):
    result = base.copy()
    if cut is None:
        return result
    groups = votes[votes.score.ge(cut)].copy()
    groups['a'] = groups.top.map(base)
    groups['b'] = groups.right.map(base)
    groups = groups[groups.a.ne(groups.b)]
    if mode=='singletons':
        sizes = base.value_counts()
        groups = groups[groups.a.map(sizes).eq(1)&groups.b.map(sizes).eq(1)]
    # Only join groups that select one another without an equal-strength competitor.
    edges = {}
    for pair in groups.itertuples():
        key = tuple(sorted((pair.a,pair.b)))
        edges[key] = max(edges.get(key,-np.inf),pair.score)
    candidates = {}
    for (a,b),score in edges.items():
        candidates.setdefault(a,[]).append((score,b))
        candidates.setdefault(b,[]).append((score,a))
    choices = {}
    for a,items in candidates.items():
        win = max(s for s,_ in items)
        best = [b for s,b in items if s==win]
        if len(best)==1:
            choices[a] = best[0]
    sizes = base.value_counts()
    for a,b in choices.items():
        if a<b and choices.get(b)==a:
            keep,drop = (a,b) if sizes[a]>=sizes[b] else (b,a)
            result.loc[base.eq(drop)] = keep
    return result


def total_pairs(ids,base):
    rows = META.loc[ids]
    a,b = [rows[rows.orientation.eq(view)].identity for view in ('top','right')]
    truth = a.to_numpy()[:,None]==b.to_numpy()
    if base is not None:
        truth &= base.loc[a.index].to_numpy()[:,None]!=base.loc[b.index].to_numpy()
    return int(truth.sum())


def inspect(role,ids,frame,base):
    limit = base is not None
    sub = frame[frame.top.map(base)!=frame.right.map(base)] if limit else frame
    total = None if role=='test' else total_pairs(ids,base)
    info = []
    for label,mask in [('dots',sub.retrieved_dots),('global',sub.retrieved_global),('union',sub.index.notna())]:
        block = sub[mask]
        info.append(dict(role=role,different_groups=limit,method=label,pairs=len(block),all_true=total,
                         hits=None if role=='test' else int(block.same.sum())))
    return info


def main():
    keys,bases = splits()
    frames = {role:pd.read_csv(DEST/f'{role}_pairs.csv.gz') for role in keys}
    retr = []
    for role,frame in frames.items():
        retr.extend(inspect(role,keys[role],frame,None))
        if role in bases:
            retr.extend(inspect(role,keys[role],frame,bases[role]))
    pd.DataFrame(retr).to_csv(DEST/'retrieval.csv',index=False)
    scores,changes,votes,configs = [],[],[],{}
    for name,cols in [('global',['global_score']),('dots',GEOMETRY),('combined',GEOMETRY+['global_score'])]:
        model = make_pipeline(StandardScaler(),LogisticRegression(C=.3,max_iter=500))
        inputs = {role:frame[frame.valid.eq(1)].copy() if name=='dots' else frame.copy() for role,frame in frames.items()}
        fit = inputs['fit']
        model.fit(fit[cols],fit.same)
        for frame in inputs.values():
            frame['score'] = model.predict_proba(frame[cols])[:,1]
        cut = threshold(inputs['cal'])
        configs[name] = cut
        for role,frame in inputs.items():
            direct = reciprocal(frame)
            accepted = direct.iloc[:0] if cut is None else direct[direct.score.ge(cut)]
            votes.append(direct.assign(role=role,method=name,accepted=direct.index.isin(accepted.index)))
            if role!='test':
                scores.append(dict(role=role,method=name,candidates=len(frame),positives=int(frame.same.sum()),
                                   candidate_ap=average_precision_score(frame.same,frame.score),
                                   reciprocal=len(direct),right=int(direct.same.sum()),accepted=len(accepted),
                                   accepted_right=int(accepted.same.sum()),top5_right=int(direct.same.head(5).sum())))
            if role not in bases:
                continue
            base = bases[role]
            truth = None if role=='test' else META.loc[base.index].identity.to_numpy()
            baseline = None if truth is None else adjusted_rand_score(truth,base)
            for mode in ('groups','singletons'):
                pred = merge(base,direct,cut,mode)
                metrics = audit(base.to_numpy(),pred.to_numpy(),truth)
                changes.append(dict(method=name,role=role,mode=mode,base_ari=baseline,
                                    delta=metrics['ari']-baseline if truth is not None else None,**metrics))
                pd.DataFrame({'before':base,'after':pred}).to_csv(DEST/f'{role}_{name}_{mode}.csv')
    (DEST/'rules.json').write_text(json.dumps(configs,indent=2)+'\n')
    pd.concat(votes,ignore_index=True).to_csv(DEST/'votes.csv.gz',index=False)
    pd.DataFrame(scores).to_csv(DEST/'scores.csv',index=False)
    pd.DataFrame(changes).to_csv(DEST/'evaluation.csv',index=False)
    print(configs,flush=True)


if __name__ == '__main__':
    main()
