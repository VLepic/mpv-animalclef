"""Corroborate cross-view gland matches with separate same-view named references."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiments import salamander_cross_view_groups as groups
from experiments import salamander_gland_texture as tex
from experiments import salamander_gland_texture_eval as texture_eval
from experiments import salamander_multiple_gland_views as multiple
from experiments import salamander_same_day_glands as calendar
from experiments import salamander_two_references as reference
from experiments.graphs import META, OUT
from experiments.local_reference import load
from experiments.salamander_gland_evaluate import reciprocal, merge
from experiments.turtle_parent import evaluate

DEST = OUT/'104_salamander_gland_gallery'


def episodes(ids):
    result = {}
    meta = META.loc[ids]
    for k in range(3):
        rng = np.random.default_rng(1040+k)
        chosen = []
        for _,frame in meta.groupby(['identity','orientation'],dropna=False):
            seq = rng.permutation(frame.index)
            n = int(rng.integers(2)) if len(seq)==1 else max(1,min(len(seq)-1,round(len(seq)/2)))
            chosen.extend(seq[:n])
        result[f'episode{k}'] = pd.Index(sorted(chosen),name='image_id')
    return result


def gallery(rows,raw,ids,refs,earlier):
    evidence = []
    for view in ('top','right'):
        query = ids[rows.loc[ids].orientation.eq(view)]
        candidates = refs[rows.loc[refs].orientation.eq(view)]
        for day,bydate in rows.loc[query].groupby('date',dropna=False):
            photos = bydate.index
            available = candidates
            if earlier:
                dates = rows.loc[candidates].date
                available = candidates[dates.notna()&dates.lt(day)] if pd.notna(day) else candidates[:0]
            if len(available):
                block = reference.votes(rows,raw,photos,available)
            else:
                block = pd.DataFrame({'anchor':None,'first':0,'second':0,'other':0,'truth':rows.loc[photos].identity},index=photos)
            block['view'] = view
            evidence.append(block)
    return pd.concat(evidence)


def names(base,ballots,rule):
    accepted = ballots[reference.accepted(ballots,rule)].copy()
    accepted['group'] = base.loc[accepted.index].to_numpy()
    by_group = accepted.groupby('group').anchor
    consistent = by_group.nunique().eq(1)
    return by_group.first()[consistent],accepted.groupby('group').size(),accepted


def main():
    keys,bases = calendar.panels()
    rows,raw,_ = load()
    train = rows.index[rows.split.eq('train')]
    mixed = episodes(keys['full'])
    for role,ids in mixed.items():
        bases[role] = {'within_view':multiple.within_view(ids,rows,raw)}
    pd.concat([pd.DataFrame({'role':r,'image_id':ids}) for r,ids in mixed.items()],ignore_index=True).to_csv(DEST/'episodes.csv',index=False)
    cols = texture_eval.SPECS['joint']
    fit = pd.read_csv(tex.DEST/'fit_pairs.csv.gz')
    model = make_pipeline(StandardScaler(),LogisticRegression(C=.3,max_iter=500)).fit(fit[cols],fit.same)
    summary,votes,decisions,checks,adds,links = [],[],[],[],[],[]
    target = pd.read_csv(OUT/'103_salamander_multiple_gland_views/selected_groups.csv')
    target = target[target.role.eq('test')][['left','right']].drop_duplicates()
    for role,parents in bases.items():
        ids = next(iter(parents.values())).index
        ref = train.difference(ids)
        assert not len(ids.intersection(ref))
        f = pd.read_csv(tex.DEST/(('full' if role in mixed else role)+'_pairs.csv.gz'))
        f = f[f.top.isin(ids)&f.right.isin(ids)].copy()
        f['score'] = model.predict_proba(f[cols])[:,1]
        firsts = reciprocal(f)
        for earlier in (False,True):
            all_votes = gallery(rows,raw,ids,ref,earlier)
            for requirement,rule in [('one',reference.SINGLE),('two',reference.FIXED)]:
                for parent,base in parents.items():
                    labels,num,v = names(base,all_votes,rule)
                    summary.append(dict(role=role,parent=parent,earlier=earlier,requirement=requirement,
                                        accepted=len(v),correct=None if role=='test' else int(v.anchor.eq(v.truth).sum()),
                                        labeled_groups=len(labels),named_animals=v.anchor.nunique()))
                    votes.append(v.assign(role=role,parent=parent,earlier=earlier,requirement=requirement))
                    covered = groups.coverage(base,rows,raw)[48]
                    eligible = firsts[firsts.top.map(base).isin(covered)&firsts.right.map(base).isin(covered)].copy()
                    left = eligible.top.map(base).map(labels)
                    right = eligible.right.map(base).map(labels)
                    valid = left.notna()&right.notna()&left.eq(right)
                    chosen = eligible[valid]
                    pred = merge(base,chosen,0.,'groups')
                    truth = None if role=='test' else rows.loc[base.index].identity
                    tag = dict(role=role,parent=parent,earlier=earlier,requirement=requirement)
                    stats = evaluate(role,0,base,pred,truth)
                    decisions.append(dict(both_known=int((left.notna()&right.notna()).sum()),agree=int(valid.sum()),
                                          **tag,**stats))
                    joined = chosen[chosen.top.map(base).ne(chosen.right.map(base)) & chosen.top.map(pred).eq(chosen.right.map(pred))]
                    links.append(joined[['top','right','score','same']].assign(**tag))
                    a,b = np.triu_indices(len(base),1)
                    mask = (base.values[a]!=base.values[b])&(pred.values[a]==pred.values[b])
                    pairs = pd.DataFrame({'a':base.index[a[mask]],'b':base.index[b[mask]]})
                    pairs['correct'] = np.nan if truth is None else pairs.a.map(truth).eq(pairs.b.map(truth))
                    adds.append(pairs.assign(**tag))
                    if role=='test':
                        for edge in target.itertuples():
                            l,r = labels.get(edge.left),labels.get(edge.right)
                            checks.append(dict(left=edge.left,right=edge.right,left_name=l,right_name=r,left_votes=num.get(edge.left,0),
                                               right_votes=num.get(edge.right,0),status='unknown' if l is None or r is None else 'agree' if l==r else 'conflict',**tag))
    pd.DataFrame(summary).to_csv(DEST/'gallery_metrics.csv',index=False)
    pd.DataFrame(decisions).to_csv(DEST/'evaluation.csv',index=False)
    pd.concat(votes).to_csv(DEST/'accepted_votes.csv.gz')
    pd.concat(links,ignore_index=True).to_csv(DEST/'direct_links.csv',index=False)
    pd.concat(adds,ignore_index=True).to_csv(DEST/'added_pairs.csv.gz',index=False)
    pd.DataFrame(checks).to_csv(DEST/'target_group_audit.csv',index=False)


if __name__ == '__main__':
    main()
