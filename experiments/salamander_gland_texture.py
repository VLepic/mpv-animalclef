"""Dense gland texture retrieval and spatially held-out alignment checks."""
import hashlib
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import pandas as pd
import torch

from experiments.salamander_gland import local as gland
from experiments import salamander_gland_registration as reg
from experiments.graphs import META, OUT

DEST = OUT/'102_salamander_gland_texture'
FEATURES = ['texture_peak','folds','minimum_fine','mean_fine','minimum_coarse','mean_coarse',
            'minimum_specificity','mean_specificity','common_fraction','minimum_spread']


def extract(task):
    key,view = task
    cv2.setNumThreads(1)
    result = gland.selected_gland(key,view)
    empty = np.zeros((112,112),np.uint8)
    if result is None:
        return key,empty,empty
    gray,_,_,best = result
    _,_,_,mat,sil,_ = best
    tile = cv2.warpAffine(gray,mat,(112,112))
    return key,tile,sil


def tiles():
    path = DEST/'tiles.npz'
    if not path.exists():
        rows = META[META.dataset.eq('SalamanderID2025') & META.orientation.isin(['top','right'])]
        with ProcessPoolExecutor(5) as pool:
            result = list(pool.map(extract,rows.orientation.items(),chunksize=4))
        ids,gray,mask = zip(*result,strict=True)
        tmp = path.with_suffix('.partial.npz')
        np.savez_compressed(tmp,image_id=ids,gray=np.stack(gray),mask=np.stack(mask))
        tmp.replace(path)
    with np.load(path) as data:
        return {key:(gray,mask) for key,gray,mask in zip(data['image_id'],data['gray'],data['mask'],strict=True)}


def signal(gray,sil):
    inside = (sil>0).astype('f')
    raw = gray.astype('f')
    def avg(field):
        return cv2.GaussianBlur(field,(0,0),4.0)
    w = np.maximum(avg(inside),1.e-4)
    mean = avg(raw*inside)/w
    deviation = np.sqrt(np.maximum(100.,avg(raw*raw*inside)/w-mean*mean))
    safe = cv2.erode(inside,np.ones((5,5),np.uint8))
    # Preserve the shape and contrast of each dark marking, including those
    # that the discrete pore detector joined or failed to segment.
    dark = np.clip((mean-raw)/deviation,0.,3.)*safe
    fine = cv2.GaussianBlur(dark,(0,0),.7)*safe
    coarse = (cv2.GaussianBlur(dark,(0,0),1.6)-cv2.GaussianBlur(dark,(0,0),4.5))*safe
    dy,dx = np.gradient(coarse)
    return np.dstack((coarse,dx,dy,fine,safe))


Y,X = np.meshgrid(np.arange(29,85,2),np.arange(9,105,2),indexing='ij')
GRID = np.column_stack((X.ravel(),Y.ravel())).astype('f')
CELL = ((GRID[:,0]//12+GRID[:,1]//12)%2).astype(int)
INTERIOR = np.minimum(GRID%12,12-GRID%12).min(axis=1)>=2
DESIGN = np.column_stack(((GRID[:,0]-56)/26,(GRID[:,1]-56)/16,np.ones(len(GRID),'f')))
OFFSETS = np.float32([[0,0],[3,0],[-3,0],[0,3],[0,-3]])


def confidence(one,two,initial):
    target = two[GRID[:,1].astype(int),GRID[:,0].astype(int)]
    start = GRID@initial[:,:2].T+initial[:,2]
    outputs = []
    for fold in (0,1):
        fit = (CELL==fold)&(target[:,4]>.99)&INTERIOR
        held = (CELL!=fold)&(target[:,4]>.99)&INTERIOR
        if min(fit.sum(),held.sum())<18:
            continue
        model = np.zeros((3,2),'f')
        design = DESIGN[fit]
        path = start[fit]
        want = target[fit,0]
        for _ in range(3):
            xy = path+design@model
            val = cv2.remap(one,xy[:,None,0],xy[:,None,1],cv2.INTER_LINEAR)[:,0]
            use = val[:,4]>.97
            if use.sum()<18 or np.std(want[use])<.025:
                break
            grad = val[use,1:3]
            h = (design[use,:,None]*grad[:,None,:]).reshape(-1,6)
            residual = want[use]-val[use,0]
            residual -= np.median(residual)
            normal = h.T@h+.045*np.eye(6,dtype='f')
            update = np.linalg.solve(normal,h.T@np.clip(residual,-.7,.7)).reshape(3,2)
            model = np.clip(model+np.clip(update,-2.,2.),-4.5,4.5)
            if np.max(abs(update))<.06:
                break
        xy = (start[held]+DESIGN[held]@model)[:,None,:]+OFFSETS[None,:,:]
        val = cv2.remap(one,xy[:,:,0],xy[:,:,1],cv2.INTER_LINEAR)
        keep = (val[:,:,4]>.97).all(axis=1)
        if keep.sum()<18:
            continue
        photo = target[held][keep]
        mapped = val[keep]
        def correlation(channel):
            a = photo[:,channel]-photo[:,channel].mean()
            b = mapped[:,:,channel]-mapped[:,:,channel].mean(0)
            return (a@b)/np.maximum(1.e-5,np.linalg.norm(a)*np.linalg.norm(b,axis=0))
        fine,coarse = correlation(3),correlation(0)
        if min(np.std(photo[:,3]),np.std(mapped[:,0,3]))<.025:
            continue
        coverage = keep.sum()/held.sum()
        spread = np.ptp(GRID[held][keep],axis=0)
        outputs.append((fine[0],coarse[0],fine[0]-max(fine[1:]),coverage,np.prod(spread)/3000))
    result = dict.fromkeys(FEATURES[1:],0.)
    if outputs:
        f,c,s,coverage,spread = np.array(outputs).T
        result.update(folds=len(f),minimum_fine=min(f),mean_fine=np.mean(f),minimum_coarse=min(c),mean_coarse=np.mean(c),
                      minimum_specificity=min(s),mean_specificity=np.mean(s),common_fraction=min(coverage),
                      minimum_spread=min(spread))
    return result


def refine_pair(row):
    i,j,dot_pose,texture_pose = row
    values = reg.verify(SPARSE[i],SPARSE[j],POSES[dot_pose])
    values.update(confidence(DENSE[i],DENSE[j],cv2.invertAffineTransform(POSES[texture_pose])))
    return values


def roles():
    from experiments.salamander_same_day_glands import panels
    keys,_ = panels()
    splits = pd.read_csv(OUT/'101_salamander_gland_crossfit/splits.csv')
    for k in range(2):
        role = f'panel{k}'
        with np.load(OUT/'77_salamander_density'/f'{role}_density.npz') as data:
            keys[role] = pd.Index(data['image_id'],name='image_id')
        block = splits[splits.pool.eq(role)&splits['repeat'].eq(0)]
        for side in range(2):
            keys[f'{role}_s{side}'] = pd.Index(block[block.side.eq(side)].image_id)
    return keys


def retrieve(name,ids):
    meta = META.loc[ids]
    left = ids[meta.orientation.eq('top')]
    right = ids[meta.orientation.eq('right')]
    order = left.append(right)
    n = len(left)
    miew = reg.arrays(order,OUT/'62_reference_gallery/salamander/miew.npz','vectors')
    mega = reg.arrays(order,OUT/'60_species_lora/salamander/vectors.npz','frozen')
    global_score = .3*np.clip((mega[:n]@mega[n:].T-.57)*12,-4,5)+np.clip((miew[:n]@miew[n:].T-.48)*19,-5,10)
    maps = np.stack([reg.dot_map(SPARSE[i]) for i in order])
    dots,at = reg.search(maps[:n],maps[n:],POSES)
    valid = maps.max(axis=(1,2))>0
    dot_ok = valid[:n,None]&valid[None,n:]
    dots[~dot_ok] = -1
    maps = np.stack([DENSE[i][:,:,0] for i in order])
    texture,best = reg.search(maps[:n],maps[n:],POSES)
    valid = maps.max(axis=(1,2))>.015
    tex_ok = valid[:n,None]&valid[None,n:]
    texture[~tex_ok] = -1
    t = reg.shortlist(texture)&tex_ok
    d = reg.shortlist(dots)&dot_ok
    g = reg.shortlist(global_score)
    a,b = np.where(t|d|g)
    frame = pd.DataFrame({'top':left[a],'right':right[b],'dot_pose':at[a,b],'texture_pose':best[a,b],
                          'peak':dots[a,b],'texture_peak':texture[a,b],'global_score':global_score[a,b],
                          'by_dots':d[a,b],'by_global':g[a,b],'by_texture':t[a,b]})
    frame['same'] = np.nan if name=='test' else frame.top.map(META.identity).eq(frame.right.map(META.identity))
    return frame


def build():
    import multiprocessing as mp
    global SPARSE,DENSE,POSES
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    raw = tiles()
    SPARSE = reg.extract()
    for k,(g,m) in raw.items():
        if SPARSE[k] is None:
            assert not m.any()
        else:
            assert np.array_equal(gland.dot_map(g,m),SPARSE[k]['dots']),(k,'different gland')
    DENSE = {k:signal(g,m) for k,(g,m) in raw.items()}
    POSES = reg.poses()
    keys = roles()
    shortlist = {}
    for name,ids in keys.items():
        path = DEST/f'{name}_pairs.csv.gz'
        if not path.exists():
            shortlist[name] = retrieve(name,ids)
    if not shortlist:
        return
    labels = ['top','right','dot_pose','texture_pose']
    jobs = pd.concat([frame[labels] for frame in shortlist.values()],ignore_index=True).drop_duplicates()
    print('unique pair refinements',len(jobs),flush=True)
    with ProcessPoolExecutor(5,mp_context=mp.get_context('fork')) as workers:
        # Keep a reusable block on disk after each part of the registration job.
        blocks = []
        for start in range(0,len(jobs),6000):
            block = jobs.iloc[start:start+6000].reset_index(drop=True)
            digest = hashlib.sha256(block.to_numpy(dtype=np.int64).tobytes()).hexdigest()[:16]
            path = DEST/f'features_{digest}.npz'
            if path.exists():
                with np.load(path) as cached:
                    values = pd.DataFrame(cached['scores'],columns=cached['columns'])
            else:
                work = block.itertuples(index=False,name=None)
                values = pd.DataFrame(workers.map(refine_pair,work,chunksize=24))
                tmp = path.with_suffix('.partial.npz')
                np.savez_compressed(tmp,scores=values.to_numpy(),columns=values.columns.to_numpy(dtype=str))
                tmp.replace(path)
            blocks.append(pd.concat([block,values],axis=1))
            print('refined',min(start+6000,len(jobs)),flush=True)
    features = pd.concat(blocks,ignore_index=True)
    for name,frame in shortlist.items():
        merged = frame.merge(features,on=labels,validate='one_to_one')
        path = DEST/f'{name}_pairs.csv.gz'
        tmp = path.with_suffix('.partial.gz')
        merged.to_csv(tmp,index=False)
        tmp.replace(path)


if __name__ == '__main__':
    build()
