"""Measure density splits when the unlabeled reference photos can include query individuals."""
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits

from experiments.hsu_reproduction.data import SALAMANDER, atomic_npz, splits
from experiments.hsu_reproduction.local import LocalEvidence, calibration_rows
from experiments.hsu_reproduction.stage_a import fit_calibrations
from experiments import salamander_density_repeats as repeated
from experiments import salamander_density_transfer as transfer
from experiments import salamander_expanded_density as original
from experiments.graphs import META, OUT
from experiments.local_reference import load
from experiments.pattern_clusters import audit
from experiments.salamander_gallery_panels import density

DEST = OUT/'110_salamander_reference_overlap'
MODES = ('disjoint','matched','mixed')


def panels(train):
    original_split = pd.read_csv(OUT.parent/'experiments/salamander_unordered/split.csv')
    fit = original_split[original_split.role.eq('fit')].image_id
    cal = original_split[original_split.role.eq('cal')].image_id
    development = pd.Index(np.r_[fit,cal])
    held = train.index.difference(development)
    assert set(train.identity.loc[held]).isdisjoint(train.identity.loc[development])
    chosen = {}
    for i,bank in enumerate([held,development]):
        rng = np.random.default_rng(11001+i)
        dorsal = train.orientation.loc[bank].eq('top')
        ids = np.r_[rng.choice(bank[dorsal],284,replace=False),rng.choice(bank[~dorsal],216,replace=False)]
        chosen[f'panel{i}'] = pd.Index(np.sort(ids),name='image_id')
    hold = pd.read_csv(original.DEST/'holdout_expanded.csv').image_id
    chosen['holdout'] = pd.Index(hold,name='image_id').sort_values()
    rng = np.random.default_rng(11003)
    names = np.array_split(rng.permutation(np.asarray(train.identity.loc[held].unique(),dtype=str)),2)
    cross_fit,cross_cal = [held[train.identity.loc[held].isin(v)] for v in names]
    return chosen,{'panel0':(fit,cal),'panel1':(cross_fit,cross_cal)}


def references(train, query):
    available = train[~train.index.isin(query)]
    other = available[~available.identity.isin(train.identity.loc[query])]
    rng = np.random.default_rng(11004)
    parts = []
    for view,count in other.orientation.value_counts().sort_index().items():
        possible = available.index[available.orientation.eq(view)]
        parts.append(rng.choice(possible,count,replace=False))
    matched = available.loc[np.sort(np.concatenate(parts))]
    assert other.orientation.value_counts().sort_index().equals(matched.orientation.value_counts().sort_index())
    return dict(disjoint=other,matched=matched,mixed=available)


def compute(role,mode,query,before,bank,rows,models,matcher,cal,work):
    tag = f'{role}_{mode}'
    path = DEST/f'{tag}_densities.csv'
    inputs = []
    banks = {'all':bank.index}
    for seed in repeated.SEEDS:
        draws = original.distractors(bank,seed)
        for side in repeated.SIDES:
            banks[f'{seed}_{side}'] = draws[side]
    for name,ids in banks.items():
        assert not len(query.intersection(ids))
        inputs.append(pd.DataFrame(dict(panel=role,mode=mode,bank=name,image_id=ids)))
    if path.exists():
        frame = pd.read_csv(path,dtype=str).set_index('image_id')
        frame.index = frame.index.astype(int)
        assert frame.index.equals(query) and np.array_equal(repeated.together(frame.before),repeated.together(before))
        assert list(frame.columns)==['before',*banks]
    else:
        frame = pd.DataFrame({'before':before},index=query)
        for name,ids in banks.items():
            all_keys = query.union(ids).sort_values()
            assignment = density('overlap',all_keys,rows,models,matcher,cal,work)
            frame[name] = assignment.loc[query]
            if name=='all':
                assignment.rename('cluster').to_csv(DEST/f'{tag}_complete.csv')
        temp = path.with_suffix('.partial.csv')
        frame.to_csv(temp)
        temp.replace(path)
    return frame,inputs


def cut_metrics(panel,mode,method,parent,pred,bank,rows):
    coverage = rows.identity.loc[parent.index].isin(bank.identity)
    domains = {'all':parent.index,'present_in_bank':parent.index[coverage],
               'absent_from_bank':parent.index[~coverage],
               'unseen':parent.index[~rows.known_in_gallery.loc[parent.index]]}
    for domain,ids in domains.items():
        if len(ids)<2:
            continue
        old,new,y = parent.loc[ids],pred.loc[ids],rows.identity.loc[ids].to_numpy(dtype=str)
        stats = audit(old.to_numpy(),new.to_numpy(),y)
        assert stats['added']==0
        baseline = adjusted_rand_score(y,old)
        yield dict(panel=panel,mode=mode,method=method,domain=domain,images=len(ids),identities=len(set(y)),
                   base_ari=baseline,delta=stats['ari']-baseline,
                   changed_groups=int(new.groupby(old).nunique().gt(1).sum()),**stats)


def decision():
    earlier = pd.read_csv(repeated.DEST/'votes.csv')
    earlier = earlier[earlier.role.ne('test') & earlier.five]
    small = pd.read_csv(OUT/'108_salamander_small_density/pairs.csv')
    small = small[small.role.ne('test') & small.spots12]
    recent = pd.read_csv(transfer.DEST/'removed_pairs.csv')
    scores = pd.read_csv(DEST/'evaluation.csv')
    changes = pd.read_csv(DEST/'removed_pairs.csv')
    report = []
    for method,history,precision in [('medium',earlier,.9),('small',small,.95)]:
        old = set(zip(history.a,history.b))
        prev = recent[recent.parent.eq('pattern') & recent.method.eq(method)]
        old.update(zip(prev.image_a,prev.image_b))
        s = scores[scores['mode'].eq('mixed') & scores.method.eq(method)]
        full = s[s.domain.eq('all')].set_index('panel')
        new = full.drop(index='holdout')
        edits = changes[changes['mode'].eq('mixed') & changes.method.eq(method)].drop_duplicates(['image_a','image_b'])
        pairset = set(zip(edits.image_a,edits.image_b))
        opportunities = changes[changes['mode'].eq('mixed') & changes.method.eq(method) &
                                changes.role.ne('holdout') & changes.wrong_before]
        novel = set(zip(opportunities.image_a,opportunities.image_b))-old
        accepted = (new.changed_groups.sum()>=2 and len(novel)>0 and full.at['holdout','delta']>0 and
                    new.delta.max()>0 and new.delta.min()>=0 and s[s.domain.eq('unseen')].delta.ge(0).all() and
                    full.wrong_removed.ge(precision*full.removed).all() and edits.wrong_before.mean()>=.95)
        report.append(dict(method=method,distinct_cuts=len(edits),correct_cuts=int(edits.wrong_before.sum()),
                           novel_correct=len(novel),distinct_including_history=len(pairset|old),passes=accepted))
    pd.DataFrame(report).to_csv(DEST/'decision.csv',index=False)


def main():
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    rows,spots,_ = load()
    ordered = META[META.dataset.eq(SALAMANDER)].sort_index()
    train = ordered[ordered.split.eq('train')]
    cases,develop = panels(train)
    ids,features = transfer.dorsal_features()
    models,evidence = original.bank(ordered)
    _,_,views = splits()
    gallery = views[SALAMANDER]['gallery']
    hsu_cal = fit_calibrations(SALAMANDER,gallery,LocalEvidence(SALAMANDER,'gallery',calibration_rows(gallery),512))
    snapshots,inputs,measurements,edits,groups,training = [],[],[],[],[],[]
    with TemporaryDirectory() as work:
        for role,query in cases.items():
            matcher = original.AnchoredCounts(evidence,ordered,'holdout' if role=='holdout' else 'new')
            before = density('overlap',query,ordered,models,matcher,hsu_cal,Path(work))
            if role=='holdout':
                archive = pd.read_csv(original.DEST/'holdout_expanded.csv',dtype=str).set_index('image_id')
                archive.index = archive.index.astype(int)
                assert np.array_equal(repeated.together(before),repeated.together(archive.density.loc[query]))
                parent = archive.before.loc[query]
            else:
                fit,cal = develop[role]
                names = train.identity.loc[query]
                assert set(names).isdisjoint(set(train.identity.loc[fit])|set(train.identity.loc[cal]))
                model,floor = transfer.verifier(fit,cal,ids,features)
                parent = transfer.pattern_parent(before,ids,features,model,floor)
                for stage,k in [('fit',fit),('calibration',cal)]:
                    training.append(pd.DataFrame(dict(panel=role,stage=stage,image_id=k,floor=floor)))
            pd.DataFrame({'density':before,'before':parent}).to_csv(DEST/f'{role}_parents.csv')
            for mode,bank in references(train,query).items():
                assert bank.index.is_unique and not len(query.intersection(bank.index))
                frame,refs = compute(role,mode,query,before,bank,ordered,models,matcher,hsu_cal,Path(work))
                pred,details = transfer.repair(frame,parent,rows,spots)
                groups.extend(dict(panel=role,mode=mode,**g) for g in details)
                inputs.extend(refs)
                overlap = train.identity.loc[query].isin(bank.identity)
                snapshots.append(dict(panel=role,mode=mode,images=len(query),identities=train.identity.loc[query].nunique(),
                                      references=len(bank),covered_images=int(overlap.sum()),
                                      covered_identities=train.identity.loc[query[overlap]].nunique()))
                if mode=='disjoint':
                    assert not overlap.any()
                if role=='holdout' and mode=='disjoint':
                    for r,folder,variant in [('small',OUT/'108_salamander_small_density','spots12'),('medium',repeated.DEST,'five')]:
                        source = pd.read_csv(folder/'holdout_predictions.csv',dtype=str).set_index('image_id')
                        source.index = source.index.astype(int)
                        assert np.array_equal(repeated.together(pred[r]),repeated.together(source.loc[query,variant]))
                for method,group in pred.items():
                    measurements.extend(cut_metrics(role,mode,method,parent,group,bank,rows))
                    edits.append(original.removed_pairs(role,parent,group,rows).assign(mode=mode,method=method))
                pd.DataFrame({'before':parent,**pred}).to_csv(DEST/f'{role}_{mode}_predictions.csv')
                print(role,mode,'done',flush=True)
            atomic_npz(evidence.path,counts=evidence.cache)
    for name,values in [('evaluation',measurements),('groups',groups),('coverage',snapshots)]:
        pd.DataFrame(values).to_csv(DEST/f'{name}.csv',index=False)
    for name,values in [('references.csv.gz',inputs),('pattern_training.csv.gz',training),('removed_pairs.csv',edits)]:
        pd.concat(values,ignore_index=True).to_csv(DEST/name,index=False)
    decision()


if __name__=='__main__':
    with threadpool_limits(limits=4,user_api='blas'):
        main()
