"""Audit the queued turtle season change across all nine non-overlapping panels."""
import hashlib
import json

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from experiments.turtle_same_day_body import panels,SEASON,NEW
from experiments.turtle_reciprocal_body import BIG,NEW as TWO,OUT,sources

DEST = OUT/'131_turtle_season_audit'


def score_delta(y,old,new,mask):
    return adjusted_rand_score(y[mask],new[mask])-adjusted_rand_score(y[mask],old[mask])


def main():
    meta,_ = sources()
    all_groups = panels()
    roles = [*BIG,*TWO,*NEW]
    used = pd.Index(np.concatenate([all_groups[role].index for role in roles]))
    assert len(used)==4335 and used.is_unique
    stats,merges,links,sensitivity = [],[],[],[]
    for role in [*roles,'test']:
        frame = all_groups[role]
        ids = frame.index
        m = meta.loc[ids]
        y = m.identity.to_numpy() if role!='test' else None
        dates = m.date.to_numpy()
        years = np.array([s[:4] for s in dates])
        old,new = frame.before_season.to_numpy(),frame.after_season.to_numpy()
        a,b = np.triu_indices(len(ids),1)
        assert not ((old[a]==old[b])&(new[a]!=new[b])).any()
        add = (old[a]!=old[b])&(new[a]==new[b])
        if role=='test':
            manifest = json.loads((SEASON/'manifest.json').read_text())
            src = SEASON/manifest['filename']
            assert hashlib.sha256(src.read_bytes()).hexdigest()==manifest['sha256']
            candidate = pd.read_csv(src).set_index('image_id').loc[ids,'cluster']
            origin = pd.read_csv(OUT/'63_salamander_pattern/autonomous.csv').set_index('image_id').loc[ids,'cluster']
            assert np.array_equal(candidate,new) and np.array_equal(origin,old)
        a,b = a[add],b[add]
        correct = y[a]==y[b] if y is not None else None
        if y is not None:
            base = adjusted_rand_score(y,old)
            after = adjusted_rand_score(y,new)
            for column,name in [(y,'animal'),(dates,'day')]:
                for group in np.unique(column):
                    keep = column!=group
                    sensitivity.append(dict(role=role,kind=name,omitted=group,remaining_delta=score_delta(y,old,new,keep)))
        for g in np.unique(new[a]):
            i = np.flatnonzero(new==g)
            labels,counts = np.unique(old[i],return_counts=True)
            take = new[a]==g
            assert len(counts)==2 and counts.prod()==take.sum()
            same = (dates[a[take]]==dates[b[take]])
            cross = (years[a[take]]!=years[b[take]])
            merges.append(dict(role=role,group=g,small=int(counts.min()),large=int(counts.max()),
                              added=int(take.sum()),correct=int(correct[take].sum()) if y is not None else None,
                              same_day=int(same.sum()),same_year_other_day=int((~(same|cross)).sum()),cross_year=int(cross.sum())))
            if y is not None:
                restored = new.copy()
                restored[i] = old[i]
                sensitivity.append(dict(role=role,kind='merge',omitted=g,remaining_delta=adjusted_rand_score(y,restored)-base))
        for t,(i,j) in enumerate(zip(a,b,strict=True)):
            links.append(dict(role=role,a=min(ids[i],ids[j]),b=max(ids[i],ids[j]),group=new[i],
                              when='same_day' if dates[i]==dates[j] else 'cross_year' if years[i]!=years[j] else 'same_year_other_day',
                              correct=None if y is None else bool(correct[t]),left_animal=None if y is None else y[i],
                              right_animal=None if y is None else y[j]))
        stats.append(dict(role=role,photos=len(ids),days=len(set(dates)),animals=None if y is None else len(set(y)),
                          moves=len(np.unique(new[a])),added=len(a),correct=None if y is None else int(correct.sum()),
                          affected_animals=None if y is None else len(set(y[a[correct]])),before=None if y is None else base,
                          after=None if y is None else after,delta=None if y is None else after-base))
    measurements = pd.DataFrame(stats)
    measures = pd.DataFrame(sensitivity)
    moves = pd.DataFrame(merges)
    changes = pd.DataFrame(links)
    assert not changes[changes.role.ne('test')].duplicated(['a','b']).any()
    assert measurements.iloc[:5].added.sum()==235 and measurements.iloc[:5].correct.sum()==226
    for kind in ('animal','day','merge'):
        worst = measures[measures.kind.eq(kind)].groupby('role').remaining_delta.min()
        measurements['min_without_'+kind] = measurements.role.map(worst)
    measurements.to_csv(DEST/'evaluation.csv',index=False)
    measures.to_csv(DEST/'sensitivity.csv',index=False)
    moves.to_csv(DEST/'merges.csv',index=False)
    changes.to_csv(DEST/'added_pairs.csv',index=False)
    fields = ['small','large','same_day','same_year_other_day','cross_year']
    records = []
    for _,row in moves[moves.role.eq('test')].iterrows():
        same_shape = moves[moves.role.ne('test')&moves[fields].eq(row[fields]).all(axis=1)]
        exact = same_shape[same_shape.correct.eq(same_shape.added)]
        records.append(dict(group=row['group'],**{f:row[f] for f in fields},examples=len(same_shape),correct_moves=len(exact),
                            correct_pairs=int(same_shape.correct.sum()),all_pairs=int(same_shape.added.sum()),panels=exact.role.nunique()))
    pd.DataFrame(records).to_csv(DEST/'test_analogues.csv',index=False)


if __name__=='__main__':
    main()
