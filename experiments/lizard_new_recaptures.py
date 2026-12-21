"""Build unseen-identity recapture panels to check the incremental 129 model."""
import hashlib
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pandas as pd
import torch

from experiments.hsu_lizard_matching import CONFIDENCE,COUNT_CONFIDENCE,score
from experiments.lizard_dense_belly import OUT,PANELS
from experiments.lizard_recapture_data import CACHE,catalog,crop,panel_rows
from experiments.lizard_recapture_matches import load_image

DEST = OUT/'130_lizard_new_recaptures'
NEW = ('fresh130a','fresh130b')


def plan():
    rows,members = catalog()
    used = pd.concat([pd.read_csv(PANELS/'photos.csv'),pd.read_csv(OUT/'91_lizard_supervised_lora/training_photos.csv')])
    rows = rows[~rows.identity.isin(used.identity)]
    available = rows.groupby('identity').date.nunique()
    rng = np.random.default_rng(130)
    choices = {k:[] for k in NEW}
    for size,count in ((4,5),(3,12),(2,30),(1,158)):
        identities = rng.choice(available.index[available.ge(size)],2*count,replace=False)
        available = available.drop(identities)
        for role,block in zip(NEW,np.split(identities,2),strict=True):
            for name in block:
                d = rows[rows.identity.eq(name)]
                for day in rng.choice(d.date.unique(),size,replace=False):
                    choices[role].append(rng.choice(d.index[d.date.eq(day)]))
    photos = pd.concat([panel_rows(k,rows.loc[rng.permutation(indices)],members) for k,indices in choices.items()],ignore_index=True)
    assert len(photos)==548 and photos.identity.nunique()==410 and len(set(photos.source))==548
    assert set(photos.identity).isdisjoint(used.identity) and set(photos.source).isdisjoint(used.source)
    assert not photos.duplicated(['identity','date']).any()
    photos.to_csv(DEST/'photos.csv',index=False)
    return photos


def prepare():
    photos = plan()
    for role,group in photos.groupby('role'):
        with ThreadPoolExecutor(max_workers=8) as pool:
            for n,_ in enumerate(pool.map(crop,group.itertuples(index=False)),1):
                if n%50==0:
                    print(role,'downloaded',n,flush=True)
        for key in group.image_id:
            assert cv2.imread(str(CACHE/(key+'.png')),cv2.IMREAD_UNCHANGED).shape==(512,512,4)
        print(role,'checked',len(group),flush=True)


def matching(role):
    frame = pd.read_csv(DEST/'photos.csv')
    ids = frame.loc[frame.role.eq(role),'image_id'].tolist()
    assert len(ids)==274
    pairs = np.column_stack(np.triu_indices(len(ids),1))
    signature = hashlib.sha256()
    for key in ids:
        signature.update((CACHE/(key+'.png')).read_bytes())
    folder = DEST/role
    folder.mkdir(exist_ok=True)
    for name in ('aliked','sift'):
        score(ids,pairs,signature.hexdigest(),name,destination=folder,image_loader=load_image,
              check_pairs=[(ids[a],ids[b]) for a,b in pairs[[0,len(pairs)//2,-1]]],
              decision_thresholds=((COUNT_CONFIDENCE,False),(CONFIDENCE,True)))
        torch.cuda.empty_cache()


if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('stage',choices=['prepare',*NEW])
    mode = parser.parse_args().stage
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    if mode=='prepare':
        prepare()
    else:
        matching(mode)
