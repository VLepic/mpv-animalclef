"""Check each of two supporting gallery photos against its own hardest impostor."""
from collections import defaultdict

import numpy as np
import pandas as pd

from experiments import graphs
from experiments.local_reference import load
from experiments.salamander_anchor_split import tests
from experiments.salamander_density_panels import DEST as DENSITY
from experiments.salamander_two_references import FIXED, accepted, episode, natural, partition

DEST = graphs.OUT / '81_salamander_reciprocal_gallery'


def verify(rows, raw, query, refs, *, hidden=False):
    q, r = rows.index.get_indexer(query), rows.index.get_indexer(refs)
    assert min(q.min(), r.min()) >= 0 and rows.loc[refs].identity.notna().all()
    names = rows.loc[refs].identity.to_numpy(dtype=str)
    dates = rows.loc[refs].date.fillna('').to_numpy(dtype=str)
    between = np.where(names[:, None] != names, raw[np.ix_(r, r)].astype(int), -1)
    hard_full = between.max(axis=1)
    evidence = []
    for pos, image in zip(q, query, strict=True):
        truth = rows.identity.iloc[pos]
        active = names != truth if hidden else r != pos
        # A query may start in the full gallery during leave-one-photo-out checks.
        # Remove it (or all its identity's photos) from both sides of the comparison.
        if active.all():
            hard = hard_full
        else:
            hard = between[:, active].max(axis=1)
        d = np.where(active, raw[pos, r].astype(int), -1)
        order = np.argsort(-d, kind='stable')
        winner = names[order[0]]
        eligible = order[(names[order] == winner) & active[order]]
        competitor = order[names[order] != winner][0]
        other = d[competitor]
        common = dict(image_id=image, truth=truth, anchor=winner, other=other,
                      competitor=names[competitor])
        for mode, ok in [('fixed',eligible), ('reciprocal',eligible[d[eligible] > hard[eligible]])]:
            distinct = ok[(dates[ok]!='') & (dates[ok]!=dates[ok[0]])] if len(ok) and dates[ok[0]] else []
            i = ok[0] if len(ok) else None
            j = ok[1] if len(ok)>1 else None
            evidence.append(dict(**common, mode=mode, first=d[i] if i is not None else -1,
                                 second=d[j] if j is not None else -1, dated=d[distinct[0]] if len(distinct) else -1,
                                 ref1=refs[i] if i is not None else -1, ref2=refs[j] if j is not None else -1,
                                 ref1_other=hard[i] if i is not None else -1, ref2_other=hard[j] if j is not None else -1))
    out = pd.DataFrame(evidence).set_index('image_id')
    out['pass'] = accepted(out, FIXED)
    out['pass_dated'] = accepted(out, (*FIXED[:3],True))
    return out


def evaluate_groups(rows, raw, votes, refs, candidates, role, scenario, seed, records, pairs):
    reference_counts = rows.loc[refs].identity.value_counts()
    for mode, frame in votes.groupby('mode'):
        selected = frame[['anchor']].where(frame['pass'],axis=0)
        selected['margin'] = frame.second-frame.other
        for kind, group, keys in candidates:
            known = role != 'test'
            truth = rows.loc[keys].identity
            left,right = np.triu_indices(len(keys),1)
            mismatch = truth.to_numpy(dtype=str)[left] != truth.to_numpy(dtype=str)[right] if known else None
            actual = truth.nunique() if known else None
            has_refs = int((reference_counts.reindex(truth.dropna().unique(),fill_value=0)>=2).sum()) if known else None
            details = dict(role=role, scenario=scenario, seed=seed, mode=mode, kind=kind, group=group,
                           images=len(keys), possible=len(left), distinct=actual, with_two_refs=has_refs,
                           wrong_original=int(mismatch.sum()) if known else None)
            outputs = partition(keys, selected, raw, rows)
            for variant, labels in zip(('all','minimum'),outputs,strict=True):
                edited = labels[left] != labels[right]
                wrong = int(mismatch[edited].sum()) if known else None
                records.append(dict(**details,variant=variant,removed=int(edited.sum()),wrong_removed=wrong))
                if edited.any() and known:
                    bucket = pairs[(role,scenario,mode,kind,variant)]
                    for a,b,good in zip(keys[left[edited]],keys[right[edited]],mismatch[edited],strict=True):
                        bucket[(min(a,b),max(a,b))] = bool(good)


def main():
    rows,raw,banks = load()
    dorsal = rows.orientation.eq('top')
    parents, panels = {}, {}
    for role in ('panel0','panel1','holdout','test'):
        groups = pd.read_csv(DENSITY/f'{role}_groups.csv',dtype={'base':str}).set_index('image_id')
        parents[role] = natural(groups.base,dorsal)
        panels[role] = groups.index[dorsal.loc[groups.index]]
    gallery = panels['panel0'].union(panels['panel1'])
    combined = (banks[0]+banks[1])/2
    records, profile, retrieval, test_drops = [], [], [], []
    pairs = defaultdict(dict)
    for role, population in panels.items():
        prior = parents[role]
        density = [('density',str(g),pd.Index(ids)) for g,ids in prior.loc[population].groupby(prior.loc[population]).groups.items()
                   if len(ids)>=5]
        if role.startswith('panel'):
            for hidden in (False,True):
                frame = verify(rows,raw,population,gallery,hidden=hidden)
                retrieval.append(frame.assign(role=role,hidden=hidden))
            for kind,group,keys in density:
                refs = gallery.difference(keys)
                frame = verify(rows,raw,keys,refs)
                evaluate_groups(rows,raw,frame,refs,[(kind,group,keys)],role,'whole_group',-1,records,pairs)
            batches = []
            for seed in range(12):
                query,own = episode(rows,population,80000+seed)
                other = panels['panel1' if role=='panel0' else 'panel0']
                batches.append((seed,query,own.union(other)))
        else:
            batches = [(-1,population,gallery.difference(prior.index))]
        for seed,query,refs in batches:
            assert query.intersection(refs).empty
            frame = verify(rows,raw,query,refs)
            profile.append(frame.assign(role=role,seed=seed))
            candidates = density if role=='test' else tests(rows,combined,query,prior,80100+seed)
            evaluate_groups(rows,raw,frame,refs,candidates,role,'batch',seed,records,pairs)
            if role=='test':
                giant = max(candidates,key=lambda v:len(v[2]))
                keys = giant[2]
                supported = frame.loc[keys].loc[lambda f:f['pass']]
                # Include every reference individually strong enough to act as a second
                # reference for any accepted anchor in the group, including third choices.
                affected = set()
                for image, row in supported.iterrows():
                    same = rows.loc[refs].identity.eq(row.anchor).to_numpy()
                    d = raw[rows.index.get_loc(image), rows.index.get_indexer(refs)]
                    affected.update(refs[same & (d>=max(48,row.other+16))])
                for ref in sorted(affected):
                    left = refs.drop(ref)
                    v = verify(rows,raw,keys,left)
                    evaluate_groups(rows,raw,v,left,[giant],role,'removed_reference',int(ref),test_drops,pairs)
    pd.concat(retrieval).to_csv(DEST/'retrieval.csv')
    pd.concat(profile).to_csv(DEST/'batch_votes.csv')
    pd.DataFrame(records).to_csv(DEST/'groups.csv',index=False)
    pd.DataFrame(test_drops).to_csv(DEST/'test_reference_sensitivity.csv',index=False)
    columns = ('role','scenario','mode','kind','variant')
    compact = [dict(zip(columns,key,strict=True),unique_removed=len(changes),
                    wrong_removed=sum(changes.values())) for key,changes in pairs.items()]
    pd.DataFrame(compact).to_csv(DEST/'unique_pairs.csv',index=False)
    details = [dict(zip(columns,key,strict=True),a=a,b=b,wrong_before=good)
               for key,changes in pairs.items() for (a,b),good in changes.items()]
    pd.DataFrame(details).to_csv(DEST/'removed_pairs.csv.gz',index=False)


if __name__ == '__main__':
    main()
