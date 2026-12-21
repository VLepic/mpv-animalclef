"""Rebuild visual density clusters on panels with known gallery coverage."""
from collections import defaultdict

import cv2
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits

from experiments.hsu_reproduction.data import OUTPUT, SALAMANDER, atomic_npz, splits
from experiments.hsu_reproduction.local import LocalEvidence, calibration_rows
from experiments.hsu_reproduction.stage_a import fit_calibrations, stage_a
from experiments import graphs
from experiments.local_reference import load
from experiments.pattern_clusters import audit
from experiments.salamander_density_panels import DEST as DENSITY
from experiments.salamander_reciprocal_gallery import verify
from experiments.salamander_two_references import partition

DEST = graphs.OUT / '82_salamander_gallery_panels'


def pooled(suffix, folder):
    source = [folder / SALAMANDER / f'panel{k}_{suffix}.npz' for k in (0,1)]
    with np.load(source[0]) as a, np.load(source[1]) as b:
        identifiers = np.concatenate([a['image_ids'],b['image_ids']])
        order = np.argsort(identifiers.astype(int))
        bank = {k:np.concatenate([a[k],b[k]])[order] for k in a.files}
    assert pd.Index(bank['image_ids']).is_unique
    return bank


def shared_evidence(rows):
    location = DEST/'sift'/SALAMANDER/'all_labeled_512.npz'
    if not location.exists():
        bank = pooled('512',DENSITY/'sift')
        assert bank['image_ids'].tolist()==rows.image_id.tolist()
        atomic_npz(location, **bank)
    evidence = LocalEvidence(SALAMANDER,'all_labeled',rows,512,destination=DEST)
    index = pd.Index(rows.image_id)
    for folder,role in [(DENSITY,'panel0'),(DENSITY,'panel1'),(OUTPUT,'gallery'),(OUTPUT,'holdout')]:
        with np.load(folder/'sift'/SALAMANDER/f'{role}_512.npz') as data:
            ids = index.get_indexer(data['image_ids'])
        assert min(ids)>=0
        path, = (folder/'counts'/SALAMANDER).glob(f'{role}_512_*.npz')
        with np.load(path) as data:
            a,b=np.where(data['counts']>=0)
            first,second=np.minimum(ids[a],ids[b]),np.maximum(ids[a],ids[b])
            # Keep the original in-panel counts for pairs shared by earlier archives.
            unknown=evidence.cache[first,second]<0
            evidence.cache[first[unknown],second[unknown]]=data['counts'][a[unknown],b[unknown]]
    return evidence


def draw(rows, seed, rich, fraction):
    rng = np.random.default_rng(seed)
    top = rows[rows.orientation.eq('top')]
    forced, held = [], []
    if rich:
        for _, group in top.groupby('identity'):
            if len(group)>=3:
                one,two,three = rng.choice(group.index,3,replace=False)
                forced.append(one)
                held.extend([two,three])
    n_top = round(fraction*462)
    extra = rng.choice(top.index.difference(forced+held),n_top-len(forced),replace=False)
    sides = rng.choice(rows.index.difference(top.index),462-n_top,replace=False)
    return pd.Index(np.sort(np.r_[forced,extra,sides].astype(int)),name='image_id')


def density(role, keys, rows, models, evidence, calibration, destination=DEST):
    pos = rows.index.get_indexer(keys)
    frame = rows.loc[keys].reset_index()
    frame.image_id = frame.image_id.astype(str)
    for name,model in models.items():
        assert model['image_ids'][pos].tolist()==frame.image_id.tolist()
        atomic_npz(destination/'embeddings'/SALAMANDER/f'{role}_{name}.npz',
                   image_ids=model['image_ids'][pos],vectors=model['vectors'][pos])
    class Subset:
        def counts(self, pairs):
            return evidence.counts(pos[pairs])
    base,_,_=stage_a(SALAMANDER,role,frame,Subset(),calibration,80,reciprocal_weight=.25,
                     skip_representatives=True,primary_root=destination,feature_root=destination)
    return pd.Series(base.astype(str),index=keys)


def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    all_rows,raw,_=load()
    rows=all_rows[all_rows.split.eq('train')].sort_index()
    top=rows.index[rows.orientation.eq('top')]
    fraction=all_rows[all_rows.split.eq('test')].orientation.eq('top').mean()
    miew_gallery=set(rows.loc[rows.role.eq('gallery'),'identity'])
    _,_,views=splits()
    gallery=views[SALAMANDER]['gallery']
    calibration=fit_calibrations(SALAMANDER,gallery,LocalEvidence(SALAMANDER,'gallery',calibration_rows(gallery),512))
    df=rows.reset_index()
    df.image_id=df.image_id.astype(str)
    evidence=shared_evidence(df)
    models={n:pooled(n,DENSITY/'embeddings') for n in ('miew_ft','dino')}
    checks=[]
    for k in range(2):
        role=f'panel{k}'
        with np.load(DENSITY/f'{role}_density.npz') as stored:
            pred=density(role,pd.Index(stored['image_id'],name='image_id'),rows,models,evidence,calibration).to_numpy()
            old=stored['base']
            different=int(np.count_nonzero((old[:,None]==old)^(pred[:,None]==pred))//2)
            checks.append(dict(panel=role,pairs=len(pred)*(len(pred)-1)//2,disagreements=different))
            assert different==0, (role,different)
    pd.DataFrame(checks).to_csv(DEST/'reproduction.csv',index=False)
    metrics=[]; inventory=[]; ballots=[]; edits=defaultdict(set)
    for seed,rich in enumerate((False,False,True,True)):
        role=f'{"rich" if rich else "random"}{seed%2}'
        keys=draw(rows,82000+seed,rich,fraction)
        path=DEST/f'{role}_groups.csv'
        base=density(role,keys,rows,models,evidence,calibration)
        gallery=top.difference(keys)
        query=keys.intersection(top)
        assert query.intersection(gallery).empty
        votes=verify(all_rows,raw,query,gallery)
        votes['role']=role
        ballots.append(votes)
        pure=rows.orientation.loc[keys].eq('top').groupby(base).all()
        predictions=pd.DataFrame({'base':base})
        refcount=rows.loc[gallery].identity.value_counts()
        for mode,frame in votes.groupby('mode'):
            support=frame[['anchor']].where(frame['pass'],axis=0)
            support['margin']=frame.second-frame.other
            for name in ('all','minimum'):
                predictions[mode+'_'+name]=base.copy()
            for group,ids in base.groupby(base).groups.items():
                if len(ids)<5 or not pure.loc[group]:
                    continue
                ids=pd.Index(ids)
                y=rows.loc[ids].identity
                available=int((refcount.reindex(y.unique(),fill_value=0)>=2).sum())
                parts=partition(ids,support,raw,all_rows)
                for name,labels in zip(('all','minimum'),parts,strict=True):
                    left,right=np.triu_indices(len(y),1)
                    drop=labels[left]!=labels[right]
                    truth=y.to_numpy()[left[drop]]!=y.to_numpy()[right[drop]]
                    for a,b,wrong in zip(ids[left[drop]],ids[right[drop]],truth,strict=True):
                        edits[(mode,name)].add((min(a,b),max(a,b),bool(wrong)))
                    inventory.append(dict(role=role,group=group,mode=mode,variant=name,images=len(ids),
                                          identities=y.nunique(),with_two_refs=available,
                                          accepted=support.loc[ids].anchor.nunique(),removed=int(drop.sum()),
                                          wrong_removed=int(truth.sum())))
                    if drop.any():
                        largest=np.bincount(labels).argmax()
                        predictions.loc[ids,mode+'_'+name]=[
                            group if c==largest else f'{group}_ref_{c}' for c in labels]
        predictions.to_csv(path)
        for selection,keep in [('all',keys),('outside_gallery',keys[~rows.loc[keys].identity.isin(miew_gallery)])]:
            y=rows.loc[keep].identity.to_numpy()
            prior=base.loc[keep].to_numpy()
            before=adjusted_rand_score(y,prior)
            for name,pred in predictions.drop(columns='base').items():
                report=audit(prior,pred.loc[keep].to_numpy(),y)
                metrics.append(dict(role=role,selection=selection,images=len(y),method=name,base_ari=before,
                                    delta=report['ari']-before,**report))
        print(role,'complete',flush=True)
    pd.DataFrame(inventory).to_csv(DEST/'group_inventory.csv',index=False)
    pd.DataFrame(metrics).to_csv(DEST/'evaluation.csv',index=False)
    pd.concat(ballots).to_csv(DEST/'gallery_votes.csv')
    columns=['mode','variant','a','b','wrong_before']
    pd.DataFrame([(*method,*pair) for method,pairs in edits.items() for pair in sorted(pairs)],
                 columns=columns).to_csv(DEST/'unique_pairs.csv',index=False)


if __name__ == '__main__':
    with threadpool_limits(limits=4,user_api='blas'):
        main()
