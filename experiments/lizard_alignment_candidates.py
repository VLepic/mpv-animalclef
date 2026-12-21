"""Recompute both LightGlue matchers on the same training shortlist used at deployment."""
import hashlib
import cv2
import numpy as np
import pandas as pd
import torch

from experiments.hsu_lizard_matching import CONFIDENCE,COUNT_CONFIDENCE,score
from experiments.lizard_dense_belly import OUT,ROLES,sources
from experiments.lizard_population_spots import DEST as POP
from experiments.lizard_recapture_data import CACHE
from experiments.lizard_recapture_matches import load_image

DEST = OUT/'129_lizard_independent_alignment'


def shortlist(role,source=POP,ids=None):
    d = pd.read_csv(source/f'{role}_pairs.csv.gz',dtype={'a':str,'b':str})
    if ids is None:
        ids = sources(role).index
    a,b = np.triu_indices(len(ids),1)
    assert np.array_equal(ids[a],d.a) and np.array_equal(ids[b],d.b)
    mat = np.full((len(ids),len(ids)),-np.inf)
    mat[a,b] = mat[b,a] = d.total_weight
    near = np.argsort(-mat,kind='stable',axis=1)[:,:20]
    take = np.zeros_like(mat,dtype=bool)
    np.put_along_axis(take,near,True,axis=1)
    selected = d.inliers.ge(4).to_numpy() | take[a,b] | take[b,a]
    return d[selected].copy(),np.column_stack([a[selected],b[selected]])


def prepare():
    ids = sources('fit').index.tolist()
    frame,pairs = shortlist('fit')
    frame[['a','b']].to_csv(DEST/'fit/shortlist.csv',index=False)
    sig = hashlib.sha256()
    for key in ids:
        sig.update((CACHE/(key+'.png')).read_bytes())
    # Include the exact pair list because the matcher cache also supports subsets.
    sig.update(pairs.astype('<i8').tobytes())
    for name in ('aliked','sift'):
        score(ids,pairs,sig.hexdigest(),name,destination=DEST/'fit',image_loader=load_image,
              check_pairs=[(ids[a],ids[b]) for a,b in pairs[[0,len(pairs)//2,-1]]],
              decision_thresholds=((COUNT_CONFIDENCE,False),(CONFIDENCE,True)))
        torch.cuda.empty_cache()


if __name__=='__main__':
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    prepare()
