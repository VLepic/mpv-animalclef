"""One-to-one matching of ordered yellow pigment components in an intrinsic body frame."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import tempfile
import subprocess

import cv2
import numpy as np
import pandas as pd

from experiments import straighten_pattern as ribbons
from experiments.graphs import META, OUT

DEST=OUT/'187_salamander_ordered_spots'
HEIGHT,WIDTH=112,36
COLS=['long','lateral','pixels','height','width','fill']+[f'shape_{i}' for i in range(9)]
FIELDS=['alignment','normalized','hits','hit_fraction','axial_span','regions','distinct','mean_strength']


def components(image):
    binary=(image>=.50).astype(np.uint8)
    n,labels,stats,centers=cv2.connectedComponentsWithStats(binary)
    spots=[]
    for k in range(1,n):
        x,y,w,h,size=stats[k]
        if size<5 or h<2 or w<2:
            continue
        selected=(labels[y:y+h,x:x+w]==k).astype('float32')
        shape=cv2.resize(selected,(3,3),interpolation=cv2.INTER_AREA).ravel()
        cx,cy=centers[k]
        spots.append([cy/(HEIGHT-1),cx/(WIDTH-1),float(size),float(h),float(w),size/(h*w),*shape])
    return np.array(sorted(spots,key=lambda x:x[0]),dtype='float32').reshape(-1,len(COLS))


def one(key):
    cv2.setNumThreads(1)
    ribbons.LENGTH,ribbons.WIDTH=HEIGHT,WIDTH
    pattern,valid=ribbons.ribbon(int(key))
    return key,pattern,components(pattern) if valid else np.empty((0,len(COLS)),dtype='float32')


def extract():
    ids=META.index[META.dataset.eq('SalamanderID2025') & META.orientation.eq('top')]
    with ProcessPoolExecutor(4) as pool:
        result=list(pool.map(one,ids,chunksize=8))
    limits=[0]
    for _,_,spots in result:
        limits.append(limits[-1]+len(spots))
    images=np.stack([r[1] for r in result])
    np.savez_compressed(DEST/'ribbons.npz',ids=ids,images=images.astype('float16'))
    spots=np.concatenate([r[2] for r in result])
    np.savez(DEST/'islands.npz',ids=ids,offsets=np.array(limits,dtype='int32'),islands=spots)
    pd.DataFrame(dict(image_id=ids,islands=np.diff(limits),orientation='top')).to_csv(DEST/'coverage.csv',index=False)
    print(len(ids),len(spots),np.quantile(np.diff(limits),[0,.25,.5,.75,1]),flush=True)


def matrices():
    with np.load(DEST/'islands.npz') as d:
        ids,offsets,spots=d['ids'],d['offsets'],d['islands']
    with tempfile.TemporaryDirectory() as tmp:
        folder=Path(tmp)
        exe=folder/'align'
        source=DEST/'align.cpp'
        subprocess.run(['g++','-std=c++17','-O3','-fopenmp',str(source),'-o',str(exe)],check=True)
        offsets.tofile(folder/'offsets')
        spots.tofile(folder/'spots')
        subprocess.run([str(exe),str(len(ids)),str(folder)],check=True)
        x=np.fromfile(folder/'results',dtype='float32').reshape(len(ids)*(len(ids)-1)//2,len(FIELDS))
        np.savez_compressed(DEST/'alignments.npz',ids=ids,values=x)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['extract','matrices'])
    args=parser.parse_args()
    {'extract':extract,'matrices':matrices}[args.stage]()
