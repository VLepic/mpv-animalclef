"""Reproduce the original salamander density clusters and resample their neighbourhoods."""
import json

import cv2
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from experiments.decision_rules import reciprocal_overlap
from experiments.hsu_reproduction.data import OUTPUT, SALAMANDER, atomic_npz, splits
from experiments.hsu_reproduction.features import Miew, embed, load_global
from experiments.hsu_reproduction.local import LocalEvidence, calibration_rows
from experiments.hsu_reproduction.stage_a import density_clusters, fit_calibrations, stage_a
from experiments import graphs

DEST=graphs.OUT/'77_salamander_density'


def new_sets():
    rows=graphs.META[graphs.META.dataset.eq(SALAMANDER) & graphs.META.split.eq('train')]
    panels={}
    for k,(_,block) in enumerate(GroupKFold(n_splits=2).split(rows,groups=rows.identity)):
        panel=rows.iloc[block].sort_index().reset_index()
        panel.image_id=panel.image_id.astype(str)
        panels[f'panel{k}']=panel
    assert set(panels['panel0'].identity).isdisjoint(panels['panel1'].identity)
    return panels


def features(panels):
    for name in ('miew_ft','dino'):
        bank=graphs.archives(SALAMANDER,name)
        for role,rows in panels.items():
            path=DEST/'embeddings'/SALAMANDER/f'{role}_{name}.npz'
            missing=rows[~rows.image_id.astype(int).isin(bank)]
            if len(missing):
                net=Miew() if name=='miew_ft' else load_global('dino')
                if name=='miew_ft':
                    net.load_state_dict(torch.load(OUTPUT/'weights'/f'{SALAMANDER}.pt',weights_only=True),strict=False)
                embed(name,net.cuda().eval(),missing,SALAMANDER,role+'_missing',512 if name=='miew_ft' else 518,destination=DEST)
                del net
                with np.load(path.with_name(f'{role}_missing_{name}.npz')) as f:
                    bank.update(zip(f['image_ids'].astype(int),f['vectors'],strict=True))
            atomic_npz(path,image_ids=rows.image_id.to_numpy(dtype=str),vectors=np.stack([bank[int(i)] for i in rows.image_id]))


def coassignment(matrix):
    size=len(matrix)
    rng=np.random.default_rng(77)
    hits=np.zeros((2,2,size,size),np.uint8)
    seen=np.zeros((2,size,size),np.uint8)
    for run in range(32):
        chosen=np.sort(rng.choice(size,round(.75*size),replace=False))
        idx=np.ix_(chosen,chosen)
        block=matrix[idx]
        affin=.75*block+.25*reciprocal_overlap(block,20)
        seen[run%2][idx]+=1
        for k,method in enumerate(('eom','leaf')):
            label=density_clusters(affin,2,method)
            hits[run%2,k][idx]+=label[:,None]==label
    return hits,seen


def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    _,_,v=splits()
    panels=new_sets()
    features(panels)
    gallery=v[SALAMANDER]['gallery']
    cal=fit_calibrations(SALAMANDER,gallery,LocalEvidence(SALAMANDER,'gallery',calibration_rows(gallery),512))
    for role,rows in {**panels,'holdout':v[SALAMANDER]['holdout'],'test':v[SALAMANDER]['test']}.items():
        root=DEST if role in panels else OUTPUT
        path=DEST/f'{role}_density.npz'
        if path.exists():
            with np.load(path) as old:
                assert np.array_equal(old['image_id'],rows.image_id.astype(int))
                if 'blas_threads' in old and int(old['blas_threads'])==4:continue
        local=LocalEvidence(SALAMANDER,role,rows,512,destination=root)
        _,_,matrix=stage_a(SALAMANDER,role,rows,local,cal,80,skip_representatives=True,
                           primary_root=root,feature_root=root)
        final=.75*matrix+.25*reciprocal_overlap(matrix,20)
        label=density_clusters(final,2)
        if role not in panels:
            with np.load(OUTPUT/'combined_k80_p512/partitions'/f'{SALAMANDER}_{role}.npz') as old:
                before=old['A_HDBSCAN']
                assert old['image_ids'].tolist()==rows.image_id.tolist()
                assert np.array_equal(label[:,None]==label,before[:,None]==before)
        hits,seen=coassignment(matrix)
        atomic_npz(path,image_id=rows.image_id.to_numpy(dtype=int),base=label,affinity=final,hits=hits,seen=seen,blas_threads=4)
        counts=pd.Series(label).value_counts()
        print(role,len(rows),'groups',len(counts),'largest',counts.iloc[:4].to_list(),flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=4,user_api='blas'):
        main()
