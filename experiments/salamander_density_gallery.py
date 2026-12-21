"""Use independent gallery labels from the clusters surrounding individual query photos."""
from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib

import cv2
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits

from experiments.hsu_reproduction.data import SALAMANDER, atomic_npz, splits
from experiments.hsu_reproduction.local import LocalEvidence, calibration_rows
from experiments.hsu_reproduction.stage_a import fit_calibrations
from experiments import salamander_density_merges as merges
from experiments import salamander_density_repeats as repeated
from experiments import salamander_expanded_density as original
from experiments import salamander_reference_overlap as overlap
from experiments.competition_graph import export
from experiments.graphs import META, OUT
from experiments.local_reference import load
from experiments.pattern_clusters import audit
from experiments.salamander_gallery_panels import density

DEST = OUT/'112_salamander_density_gallery'
LIMITS = (48,24,0)
RULES = [(refs,seeds,limit) for refs in (2,1) for seeds in (4,2) for limit in LIMITS]


def cases(train):
    for role in ('panel0','panel1','holdout'):
        base = merges.read(overlap.DEST/f'{role}_parents.csv')
        banks = overlap.references(train,base.index)
        for mode in ('mixed','disjoint'):
            old = merges.read(overlap.DEST/f'{role}_{mode}_densities.csv')
            yield role,mode,base,old,banks[mode]
    source,runs = repeated.read_groups('test')
    old = pd.DataFrame({'before':source.density,'all':source['all']})
    for seed,subsets in runs.items():
        for side in repeated.SIDES:
            old[f'{seed}_{side}'] = subsets[side]
    yield 'test','mixed',source[['density','before']],old,train


def ballots(rows,spots,query,refs,assignment,seed,side):
    references = pd.DataFrame({'cluster':assignment.loc[refs], 'name':rows.identity.loc[refs]})
    assert references.name.notna().all()
    pure = references.groupby('cluster').name.nunique().eq(1)
    known = references[references.cluster.map(pure)]
    per_view = known.assign(view=rows.orientation.loc[known.index]).groupby(['cluster','view']).groups
    records = []
    for q in query:
        members = per_view.get((assignment.at[q],rows.orientation.at[q]))
        if members is None:
            continue
        i = rows.index.get_loc(q)
        idx = rows.index.get_indexer(members)
        assert idx.min()>=0 and q not in members
        for r,num in zip(members,spots[i,idx],strict=True):
            records.append(dict(image_id=q,reference=r,name=known.at[r,'name'],spots=int(num),seed=seed,side=side))
    return records


def collect():
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    rows,spots,_ = load()
    ordered = META[META.dataset.eq(SALAMANDER)].sort_index()
    train = ordered[ordered.split.eq('train')]
    models,evidence = original.bank(ordered)
    _,_,views = splits()
    gallery = views[SALAMANDER]['gallery']
    cal = fit_calibrations(SALAMANDER,gallery,LocalEvidence(SALAMANDER,'gallery',calibration_rows(gallery),512))
    checked = []
    with TemporaryDirectory() as work:
        for role,mode,base,archived,bank in cases(train):
            query = base.index
            anchor = original.AnchoredCounts(evidence,ordered,role if role in ('holdout','test') else 'new')
            all_banks = [(0,'all','all',bank.index)]
            for seed in repeated.SEEDS:
                draws = original.distractors(bank,seed)
                all_banks.extend((seed,side,f'{seed}_{side}',draws[side]) for side in repeated.SIDES)
            records = []
            for seed,side,col,ref in all_banks:
                keys = query.union(ref).sort_values()
                assert query.intersection(ref).empty
                if col=='all' and role!='test':
                    assignment = merges.read(overlap.DEST/f'{role}_{mode}_complete.csv').cluster.loc[keys]
                else:
                    assignment = density('gallery',keys,ordered,models,anchor,cal,Path(work))
                same = repeated.together(assignment.loc[query])
                errors = int(np.sum(same!=repeated.together(archived.loc[query,col]))//2)
                assert errors==0,(role,mode,col,errors)
                checked.append(dict(role=role,mode=mode,bank=col,different_pairs=errors,reference_photos=len(ref)))
                records.extend(ballots(rows,spots,query,ref,assignment,seed,side))
            pd.DataFrame(records,columns=['image_id','reference','name','spots','seed','side']).to_csv(
                DEST/f'{role}_{mode}_ballots.csv.gz',index=False)
            print(role,mode,'verified',len(all_banks),'banks',flush=True)
        atomic_npz(evidence.path,counts=evidence.cache)
    pd.DataFrame(checked).to_csv(DEST/'reproduction.csv',index=False)


def votes(ballot,limit):
    strong = ballot[ballot.spots.ge(limit)]
    all_votes = strong[strong.side.eq('all')].groupby('image_id').name.first()
    partials = strong[strong.side.ne('all')].groupby('image_id').seed.nunique()
    summary = strong.groupby('image_id').agg(names=('name','nunique'),refs=('reference','nunique'))
    summary['name'] = all_votes
    summary['seeds'] = partials
    return summary[summary.names.eq(1)&summary.name.notna()]


def correct(base,accepted,rows,spots):
    eligible = {}
    for group,keys in base.before.groupby(base.before).groups.items():
        if len(keys)>5:
            continue
        names = accepted.reindex(keys)
        if names.nunique()!=1:
            continue
        pos = rows.index.get_indexer(keys)
        components = repeated.components(spots[np.ix_(pos,pos)]>=24)
        if set(components)!=set(components[names.notna()]):
            continue
        label = names.dropna().iloc[0]
        eligible.setdefault(label,[]).append((group,keys))
    pred = base.before.copy()
    changes = []
    for name,groups in eligible.items():
        if len(groups)!=2:
            continue
        (left,a),(right,b) = groups
        if len(a)*len(b)>12 or set(base.density.loc[a])&set(base.density.loc[b]):
            continue
        pred.loc[b] = left
        for x in a:
            for y in b:
                changes.append(dict(name=name,left=left,right=right,a=min(x,y),b=max(x,y),
                                    cross_view=rows.orientation.at[x]!=rows.orientation.at[y]))
    return pred,changes


def evaluate():
    rows,spots,_ = load()
    train = rows[rows.split.eq('train')].sort_index()
    results, edits, recognition = [],[],[]
    for role,mode,base,_,bank in cases(train):
        data = pd.read_csv(DEST/f'{role}_{mode}_ballots.csv.gz')
        evidence = {limit:votes(data,limit) for limit in LIMITS}
        target = pd.DataFrame({'before':base.before})
        for refs,seeds,limit in RULES:
            tag = dict(role=role,mode=mode,refs=refs,seeds=seeds,limit=limit)
            obs = evidence[limit]
            names = obs[obs.seeds.ge(seeds)&obs.refs.ge(refs)].name
            correct_ids = int(names.eq(rows.identity.loc[names.index]).sum()) if role!='test' else None
            recognition.append(dict(**tag,accepted=len(names),correct=correct_ids,distinct_names=names.nunique()))
            pred,changed = correct(base,names,rows,spots)
            for pair in changed:
                a,b = pair['a'],pair['b']
                truth = None if role=='test' else rows.identity.at[a]==rows.identity.at[b]
                edits.append(dict(**tag,**pair,correct=truth))
            target[f'r{refs}_v{seeds}_s{limit}'] = pred
            for domain in ('all','unseen') if role!='test' else ('all',):
                ids = base.index if domain=='all' else base.index[~rows.known_in_gallery.loc[base.index]]
                old,new = base.before.loc[ids],pred.loc[ids]
                y = None if role=='test' else rows.identity.loc[ids].to_numpy(dtype=str)
                stats = audit(old.to_numpy(),new.to_numpy(),y)
                assert stats['removed']==0 and (domain!='all' or stats['added']==len(changed))
                if y is not None:
                    stats['base_ari'] = adjusted_rand_score(y,old)
                    stats['delta'] = stats['ari']-stats['base_ari']
                results.append(dict(**tag,domain=domain,images=len(ids),**stats))
        target.to_csv(DEST/f'{role}_{mode}_predictions.csv')
    stats = pd.DataFrame(results)
    edges = pd.DataFrame(edits,columns=['role','mode','refs','seeds','limit','name','left','right','a','b','cross_view','correct'])
    stats.to_csv(DEST/'evaluation.csv',index=False)
    edges.to_csv(DEST/'added_pairs.csv',index=False)
    pd.DataFrame(recognition).to_csv(DEST/'recognition.csv',index=False)
    for refs,seeds,limit in RULES:
        config = 'refs==@refs and seeds==@seeds and limit==@limit'
        s = stats.query(config)
        pos = s.query("mode=='mixed' and role!='test'")
        neg = s.query("mode=='disjoint' and domain=='all'")
        main = pos[pos.domain.eq('all')]
        if pos.delta.lt(0).any() or main.delta.gt(0).sum()<2 or (main.correct_added<.95*main.added).any():
            continue
        if (neg.correct_added!=neg.added).any() or pos[pos.domain.eq('unseen')].correct_added.sum()<1:
            continue
        new = edges.query(config).query("mode=='mixed' and role!='test' and correct==True")
        if rows.identity.loc[new.a].nunique()<3 or s.query("role=='test'").added.item()==0:
            continue
        source = OUT/'63_salamander_pattern/autonomous.csv'
        assert hashlib.sha256(source.read_bytes()).hexdigest()=='b7114c074e006dfb6d3bbf7f3817b5cf821fa78f7cd4953d5b48bbd6f4f8c78c'
        target = merges.read(DEST/'test_mixed_predictions.csv')
        assert merges.read(source).cluster.loc[target.index].equals(target.before)
        export(source,{SALAMANDER:target[f'r{refs}_v{seeds}_s{limit}']},DEST,
               filename='mloci_spojeni_podle_opakovanych_shod_s_galerii.csv')
        break


if __name__=='__main__':
    with threadpool_limits(limits=4,user_api='blas'):
        collect()
        evaluate()
