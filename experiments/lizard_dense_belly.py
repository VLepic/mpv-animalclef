"""Dense, anatomically normalised ventral descriptors for actual lizard recaptures."""
import argparse

import cv2
import numpy as np
import pandas as pd
import torch
from scipy.ndimage import gaussian_filter1d

from experiments.hsu_lizard_matching import OUTPUT, square_image
from experiments.graphs import OUT
from experiments.lizard_recapture_data import CACHE, DEST as PANELS

DEST = OUT/'126_lizard_dense_belly'
ROLES = ('fit','cal','holdout','test')
HEIGHT,WIDTH = 224,160
Y,X = np.indices((HEIGHT,WIDTH),dtype=np.float32)
GRID = np.array([(x,y) for y in range(24,201,16) for x in range(24,137,16)],np.float32)-.5
SIFT = cv2.SIFT_create()
CLAHE = cv2.createCLAHE(clipLimit=2.5,tileGridSize=(6,8))


def sources(role):
    if role=='fit':
        return pd.read_csv(OUT/'91_lizard_supervised_lora/training_photos.csv').set_index('image_id')
    if role=='test':
        ids = pd.read_csv(PANELS/'test_predictions.csv',dtype={'image_id':str}).set_index('image_id')
        return ids[['hsu']]
    photos = pd.read_csv(PANELS/'photos.csv').set_index('image_id')
    return photos[photos.role.eq(role)].join(pd.read_csv(PANELS/f'{role}_predictions.csv').set_index('image_id').hsu)


def raw_image(key,role):
    if role=='test':
        return (square_image(OUTPUT/'crops/body'/(key+'.png')),
                square_image(OUTPUT/'crops/body_mask'/(key+'.png'),mask=True)>127)
    im = cv2.imread(str(CACHE/(key+'.png')),cv2.IMREAD_UNCHANGED)
    return cv2.cvtColor(im[:,:,:3],cv2.COLOR_BGR2RGB),im[:,:,3]>127


def canonical(rgb,mask):
    # Estimate the axis from the mass close to the medial axis. Thin limbs and
    # tail then contribute considerably less than the thick ventral surface.
    distance = cv2.distanceTransform(np.pad(mask.astype('uint8'),1),cv2.DIST_L2,5)[1:-1,1:-1]
    core = distance>=distance.max()*.24
    y,x = np.where(core)
    points = np.column_stack([x,y])
    weights = distance[core]**2
    centre = np.average(points,axis=0,weights=weights)
    coords = points-centre
    _,eig = np.linalg.eigh((coords.T*weights)@coords)
    axis = eig[:,-1]
    if axis[1]<0:
        axis = -axis
    across = np.array([axis[1],-axis[0]])
    v = np.rint(coords@axis).astype(int)
    start = v.min()
    v -= start
    top = np.zeros(v.max()+1,'f')
    np.maximum.at(top,v,distance[core])
    close = distance[core]>=top[v]*.90
    smooth = gaussian_filter1d(top,5.)
    major = smooth>smooth.max()*.38
    peak = smooth.argmax()
    lo = np.flatnonzero(~major[:peak])
    hi = np.flatnonzero(~major[peak:])
    low = lo[-1]+1 if len(lo) else 0
    high = peak+hi[0]-1 if len(hi) else len(top)-1
    assert high>low+8 and top.max()>4
    mass = np.bincount(v[close],weights=weights[close],minlength=len(top))
    moment = np.bincount(v[close],weights=weights[close]*(coords[close]@across),minlength=len(top))
    centres = gaussian_filter1d(moment,4.)/np.maximum(1.,gaussian_filter1d(mass,4.))
    along = np.linspace(low,high,HEIGHT)
    u = np.interp(along,np.arange(len(top)),centres)[:,None]
    radius = np.interp(along,np.arange(len(top)),smooth)[:,None]
    horizontal = u+np.linspace(-.90,.90,WIDTH)[None,:]*radius
    vertical = along[:,None]+start
    map_x = (centre[0]+horizontal*across[0]+vertical*axis[0]).astype('f')
    map_y = (centre[1]+horizontal*across[1]+vertical*axis[1]).astype('f')
    image = cv2.remap(rgb,map_x,map_y,cv2.INTER_LINEAR)
    safe = cv2.remap(mask.astype('uint8'),map_x,map_y,cv2.INTER_NEAREST)
    gray = cv2.cvtColor(image,cv2.COLOR_RGB2GRAY)
    return gray,safe


def bands(gray):
    plane = np.log1p(gray.astype(np.float32))
    return np.stack([cv2.GaussianBlur(plane,(0,0),sigma)-cv2.GaussianBlur(plane,(0,0),sigma*3.5)
                     for sigma in (1.3,3.3)])


def descriptors(image):
    local = CLAHE.apply(image)
    levels = []
    for size in (5.,9.):
        kp = [cv2.KeyPoint(float(x),float(y),size,0.) for x,y in GRID]
        _,d = SIFT.compute(local,kp)
        d = np.sqrt(d/np.maximum(1.,d.sum(axis=1,keepdims=True)))
        levels.append(d)
    return np.concatenate(levels,axis=1)*np.float32(2**-.5)


def extract(role):
    rows = sources(role)
    vectors,textures,masks = [],[],[]
    for key in rows.index:
        gray,safe = canonical(*raw_image(key,role))
        textures.append(bands(gray))
        masks.append(safe)
        vectors.append([descriptors(gray),descriptors(np.ascontiguousarray(gray[::-1,::-1]))])
    np.savez(DEST/f'{role}_belly.npz',ids=rows.index.to_numpy(dtype=str),vectors=np.array(vectors,'float16'),
             textures=np.array(textures,'float16'),masks=np.array(masks,'uint8'))


def constraints():
    cells = torch.tensor(GRID,device='cuda')
    delta = (cells[:,None,:]-cells[None,:,:]).abs()
    nearby = (delta[:,:,0]<=48)&(delta[:,:,1]<=64)
    distinct = delta.amax(dim=2)>20
    return nearby,distinct


def correspond(sim,nearby,distinct):
    sim = sim.masked_fill(~nearby,-1.)
    high,j = sim.max(dim=2)
    alt = sim.masked_fill(~distinct[j],-1.).amax(dim=2)
    inverse = sim.argmax(dim=1)
    other_alt = sim.transpose(1,2).masked_fill(~distinct[inverse],-1.).amax(dim=2).gather(1,j)
    i = inverse.gather(1,j)
    mutual = i.eq(torch.arange(len(GRID),device='cuda')[None,:])
    # Suppress ambiguous regularly spaced scales by comparing to a separate location.
    merit = (high-torch.maximum(alt,other_alt)).clamp(min=0)*high.clamp(min=0).pow(4)*mutual
    quality = merit.topk(16,dim=1).values.mean(dim=1)
    return quality,j,merit


def similarity(vectors,a,b,flip):
    direct = torch.bmm(vectors[a,0],vectors[b,flip].transpose(1,2))
    rotated = torch.bmm(vectors[a,1],vectors[b,1-flip].transpose(1,2)).flip((1,2))
    return (direct+rotated)*.5


def retrieval(role):
    with np.load(DEST/f'{role}_belly.npz') as data:
        ids = data['ids']
        vectors = torch.as_tensor(data['vectors'],device='cuda')
    a,b = np.triu_indices(len(ids),1)
    near,distinct = constraints()
    coarse = np.zeros((len(a),2),'f')
    for s in range(0,len(a),256):
        block = slice(s,s+256)
        for flip in range(2):
            sim = similarity(vectors,a[block],b[block],flip)
            coarse[block,flip] = correspond(sim,near,distinct)[0].float().cpu().numpy()
    mat = np.full((len(ids),len(ids)),-np.inf)
    mat[a,b] = mat[b,a] = coarse.max(axis=1)
    ranked = np.argsort(-mat,kind='stable',axis=1)[:,:20]
    take = np.zeros_like(mat,dtype=bool)
    np.put_along_axis(take,ranked,True,axis=1)
    selected = np.flatnonzero(take[a,b]|take[b,a])
    all_pairs = pd.DataFrame({'a':ids[a],'b':ids[b],'forward':coarse[:,0],'flipped':coarse[:,1],
                              'selected':take[a,b]|take[b,a]})
    all_pairs.to_csv(DEST/f'{role}_retrieval.csv.gz',index=False)
    n = len(selected)
    matches = np.empty((n,2,len(GRID)),'uint8')
    merits = np.empty(matches.shape,'float16')
    for start in range(0,n,256):
        end = min(start+256,n)
        ix = selected[start:end]
        for flip in range(2):
            sim = similarity(vectors,a[ix],b[ix],flip)
            _,j,score = correspond(sim,near,distinct)
            matches[start:end,flip] = j.cpu().numpy()
            merits[start:end,flip] = score.cpu().numpy()
    np.savez_compressed(DEST/f'{role}_matches.npz',a=a[selected],b=b[selected],matches=matches,merits=merits,
                        coarse=coarse[selected])
    print(role,'photos',len(ids),'all pairs',len(a),'shortlist',len(selected),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage',choices=['extract','retrieval'])
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    for r in ROLES:
        (extract if args.stage=='extract' else retrieval)(r)
