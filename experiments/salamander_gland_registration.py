"""Retrieve salamanders across viewpoints by the geometry of the dots on the gland."""
import pickle
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import pandas as pd
import torch
from scipy.spatial.distance import cdist
from sklearn.preprocessing import normalize

from experiments.salamander_gland import local as gland
from experiments.graphs import META, OUT

DEST = OUT/'98_salamander_gland_registration'
SOURCE = OUT/'65_local_reference'
CENTER = gland.CENTER.astype('f')


def locate_one(task):
    image_id,view = task
    cv2.setNumThreads(1)
    return image_id,gland.locate(image_id,view)


def extract():
    path = DEST/'features.pkl'
    if path.exists():
        with path.open('rb') as stream:
            return pickle.load(stream)
    with (gland.OUT/'features.pkl').open('rb') as stream:
        features = pickle.load(stream)
    rows = META[META.dataset.eq('SalamanderID2025') & META.orientation.isin(['top','right'])]
    missing = rows[~rows.index.isin(features)]
    with ProcessPoolExecutor(5) as pool:
        features.update(pool.map(locate_one,missing.orientation.items(),chunksize=4))
    assert set(features)==set(rows.index)
    tmp = path.with_suffix('.partial')
    with tmp.open('wb') as stream:
        pickle.dump(features,stream,protocol=5)
    tmp.replace(path)
    print('glands',len(features),'usable',sum(v is not None and len(v['dots'])>=4 for v in features.values()),flush=True)
    return features


def poses():
    matrices = []
    for sx,sy in ((1,1),(1,-1),(-1,1),(-1,-1)):
        for angle in (-12,0,12):
            for scale in (.86,1.,1.16):
                rot = cv2.getRotationMatrix2D((0,0),angle,scale)[:,:2] @ np.diag([sx,sy])
                for dx in (-4,0,4):
                    for dy in (-4,0,4):
                        shift = CENTER + [dx,dy] - rot@CENTER
                        matrices.append(np.column_stack([rot,shift]))
    return np.asarray(matrices,dtype='f')


def dot_map(feature):
    dot = np.zeros((112,112),'f')
    if feature is not None and len(feature['dots'])>=4:
        x,y = np.rint(feature['dots']).astype(int).T
        np.add.at(dot,(y,x),1)
        dot = cv2.GaussianBlur(dot,(0,0),1.7)-cv2.GaussianBlur(dot,(0,0),4.5)
    return dot


@torch.inference_mode()
def search(left,right,transforms):
    # The output samples are in the same gland coordinates as the archived points.
    y,x = np.meshgrid(56+(np.arange(32)-15.5)*2,56+(np.arange(48)-23.5)*2,indexing='ij')
    grid = np.stack((x,y,np.ones_like(x)),axis=-1).astype('f')
    source = torch.from_numpy(left).cuda().unsqueeze(0)
    target = torch.from_numpy(right[:,25:89:2,9:105:2].copy()).cuda().flatten(1)
    target = torch.nn.functional.normalize(target)
    best = torch.full((len(left),len(right)),-2.,device=source.device)
    indexes = torch.zeros_like(best,dtype=torch.int)
    for start in range(0,len(transforms),8):
        chunk = transforms[start:start+8]
        inverse = np.stack([cv2.invertAffineTransform(t) for t in chunk])
        coords = np.einsum('hwc,nvc->nhwv',grid,inverse)
        sampling = torch.from_numpy(coords*(2/111)-1).cuda()
        warped = torch.nn.functional.grid_sample(source.expand(len(chunk),-1,-1,-1),sampling,
                                                  align_corners=True).flatten(2)
        scores = torch.nn.functional.normalize(warped,dim=2) @ target.T
        peak,at = scores.max(0)
        indexes = torch.where(peak>best,(at+start).int(),indexes)
        best = torch.maximum(best,peak)
    return best.cpu().numpy(),indexes.cpu().numpy()


def mutual(x,y,matrix,radius):
    dist = cdist(x@matrix[:,:2].T+matrix[:,2],y)
    j = dist.argmin(1)
    i = np.arange(len(x))
    keep = (dist.argmin(0)[j]==i) & (dist[i,j]<radius)
    return i[keep],j[keep],dist[i[keep],j[keep]]


GEOMETRY = ['peak','valid','min_dots','max_dots','inliers','inlier_fraction','strict_fraction',
            'sectors','span','precision','shape_dice','neck_dice','neck_specificity']


def verify(a,b,initial):
    result = dict.fromkeys(GEOMETRY[1:],0.)
    if a is None or b is None or min(len(a['dots']),len(b['dots']))<4:
        return result
    x,y = a['dots'],b['dots']
    t = initial.copy()
    # Penalize large adjustments to the pose found by the density map.
    anchors = np.column_stack(((x-CENTER)/25,np.ones(len(x))))
    for radius in (5.,4.,3.4):
        i,j,_ = mutual(x,y,t,radius)
        if len(i)<4:
            break
        residual = y[j]-(x[i]@initial[:,:2].T+initial[:,2])
        h = anchors[i]
        change = np.linalg.solve(h.T@h+np.diag([2.,2.,1.]),h.T@residual).T
        new = initial.copy()
        new[:,:2] += change[:,:2]/25
        new[:,2] += change[:,2] - change[:,:2]@CENTER/25
        if np.max(np.abs(new[:,:2]-initial[:,:2]))>.35:
            break
        t = new
    i,j,d = mutual(x,y,t,3.0)
    n = len(i)
    denom = np.sqrt(len(x)*len(y))
    def sectors(p):
        return len(np.unique((p[:,0]>56).astype(int)*2+(p[:,1]>56)))
    def hull(p):
        return cv2.contourArea(cv2.convexHull(p)) if len(p)>=3 else 0
    shape = cv2.warpAffine(a['shape'],t,(112,112),flags=cv2.INTER_NEAREST)
    neck_t = t.copy()
    neck_t[:,2] = t[:,2]/3 + (np.eye(2)-t[:,:2])@(CENTER*2/3)
    neck = cv2.warpAffine(a['neck'],neck_t,(112,112),flags=cv2.INTER_NEAREST)
    s = gland.dice(neck*CONTEXT,b['neck']*CONTEXT)
    alternatives = [gland.dice(np.roll(neck,shift,axis=axis)*CONTEXT,b['neck']*CONTEXT)
                    for shift,axis in ((4,0),(-4,0),(4,1),(-4,1))]
    result.update(valid=1,min_dots=min(len(x),len(y)),max_dots=max(len(x),len(y)),inliers=n,
                  inlier_fraction=n/denom,strict_fraction=(d<1.6).sum()/denom,
                  sectors=min(sectors(x[i]),sectors(y[j])),span=np.sqrt(min(hull(x[i]),hull(y[j]))),
                  precision=np.maximum(0,1-d/3).sum()/denom,shape_dice=gland.dice(shape,b['shape']),
                  neck_dice=s,neck_specificity=s-max(alternatives))
    return result


CONTEXT = np.ones((112,112),np.uint8)
cv2.ellipse(CONTEXT,(56,56),(21,12),0,0,360,0,-1)


def shortlist(matrix,k=10):
    # Preserve ties at the retrieval boundary; an exact tie in first place abstains later.
    k = min(k,*matrix.shape)
    rows = np.partition(matrix,-k,axis=1)[:,-k,None]
    cols = np.partition(matrix,-k,axis=0)[-k,None,:]
    return (matrix>=rows) | (matrix>=cols)


def splits():
    split = pd.read_csv(OUT.parent/'experiments/salamander_unordered/split.csv')
    keys = {r:pd.Index(g.image_id) for r,g in split.groupby('role')}
    bases = {r:pd.read_csv(SOURCE/f'{r}_spots_all.csv',dtype={'base':str}).set_index('image_id').base
             for r in ('common','extra','test')}
    assert set(keys.pop('eval'))==set(bases['common'].index)
    assert set(keys['test'])==set(bases['test'].index)
    keys.update({r:s.index for r,s in bases.items()})
    assert set(keys['common']).isdisjoint(keys['extra'])
    seen = [set(META.loc[keys[r]].identity) for r in ('fit','cal','common','extra')]
    assert seen[0].isdisjoint(seen[1]|seen[2]|seen[3]) and seen[1].isdisjoint(seen[2]|seen[3])
    return keys,bases


def arrays(ids,path,column):
    with np.load(path) as src:
        ix = pd.Index(src['image_id']).get_indexer(ids)
        assert ix.min()>=0
        return normalize(src[column][ix])


def build(keys=None,destination=DEST,*,same_day=False):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    features = extract()
    if keys is None:
        keys,_ = splits()
    matrices = poses()
    for role,ids in keys.items():
        path = destination/f'{role}_pairs.csv.gz'
        if path.exists():
            continue
        meta = META.loc[ids]
        left = ids[meta.orientation.eq('top')]
        right = ids[meta.orientation.eq('right')]
        order = left.append(right)
        miew = arrays(order,OUT/'62_reference_gallery/salamander/miew.npz','vectors')
        mega = arrays(order,OUT/'60_species_lora/salamander/vectors.npz','frozen')
        n = len(left)
        global_score = .3*np.clip((mega[:n]@mega[n:].T-.57)*12,-4,5)+np.clip((miew[:n]@miew[n:].T-.48)*19,-5,10)
        maps = np.stack([dot_map(features[i]) for i in order])
        peak,best = search(maps[:n],maps[n:],matrices)
        valid = maps.max(axis=(1,2))>0
        both = valid[:n,None]&valid[None,n:]
        peak[~both] = -1
        local = shortlist(peak)&both
        glob = shortlist(global_score)
        mask = local|glob
        if same_day:
            dates = meta.loc[order].date
            known = dates.notna().to_numpy()
            day = dates.fillna('').to_numpy()
            mask = (day[:n,None]==day[None,n:]) & known[:n,None] & known[None,n:]
        a,b = np.where(mask)
        values = [verify(features[left[i]],features[right[j]],matrices[best[i,j]]) for i,j in zip(a,b,strict=True)]
        pairs = pd.DataFrame(values).assign(top=left[a],right=right[b],peak=peak[a,b],global_score=global_score[a,b],
                                           retrieved_dots=local[a,b],retrieved_global=glob[a,b])
        pairs['same'] = np.nan if role=='test' else meta.loc[left[a]].identity.values==meta.loc[right[b]].identity.values
        temp = path.with_suffix('.partial.gz')
        pairs.to_csv(temp,index=False)
        temp.replace(path)
        print(role,'possible',n*len(right),'verified',len(pairs),flush=True)


if __name__ == '__main__':
    build()
