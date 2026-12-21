"""Exhaustive two-scale geometric matching on SAM turtle head crops."""
import argparse
import cv2
import numpy as np
import pandas as pd
import torch
from kornia.feature import HardNet

from experiments.lynx_patch_matching.run import WIDTH, coverage, extract_body
from experiments.turtle_head_crops import DEST, PANELS


@torch.inference_mode()
def descriptors(rows, model):
    sizes = np.zeros(len(rows), dtype=int)
    xy = np.zeros((len(rows),WIDTH,2), dtype='f')
    vectors = np.zeros((2,len(rows),WIDTH,128), dtype=np.float32)
    for i, key in enumerate(rows.image_id):
        with np.load(DEST/'heads'/f'{key}.npz') as crop:
            mask = crop['mask'].astype('uint8')*255
            if not mask.any(): continue
            result = extract_body(cv2.cvtColor(crop['color'],cv2.COLOR_RGB2GRAY), mask)
        if result is None: continue
        coords, _, patches = result
        sizes[i] = n = len(coords)
        xy[i,:n] = coords
        for scale, values in enumerate(patches):
            batch = torch.from_numpy(values[:,None]).cuda().float()/255
            vectors[scale,i,:n] = model(batch).cpu().numpy()
    return xy, sizes, torch.from_numpy(vectors).cuda()


def geometry(left, right):
    matrix, mask = cv2.estimateAffinePartial2D(left,right,method=cv2.RANSAC,
                        ransacReprojThreshold=5,maxIters=350,refineIters=5)
    if matrix is None or not 0.4 < np.linalg.norm(matrix[:,0]) < 2.5:
        return 0
    valid = mask.ravel().astype(bool)
    return coverage(left[valid], right[valid])


@torch.inference_mode()
def all_scores(xy, sizes, vectors, a, b):
    scores = np.zeros((2,len(a)),np.int16)
    valid = torch.arange(WIDTH,device='cuda')[None,:]<torch.as_tensor(sizes,device='cuda')[:,None]
    points = torch.arange(WIDTH,device='cuda')[None,:]
    for start in range(0,len(a),96):
        left, right = a[start:start+96],b[start:start+96]
        for scale, bank in enumerate(vectors):
            sim = torch.bmm(bank[left], bank[right].transpose(1,2))
            sim.masked_fill_(~(valid[left,:,None]&valid[right,None,:]), -2.)
            values, index = sim.topk(2,dim=2)
            nearest = index[:,:,0]
            mutual = sim.argmax(dim=1).gather(1,nearest)==points
            keep = mutual & valid[left] & (values[:,:,0]>-1) & (values[:,:,1]>-1)
            keep &= (1-values[:,:,0]) < .85**2*(1-values[:,:,1])
            # Only transfer matches that can participate in a geometric verification.
            chosen = torch.where(keep & (keep.sum(1)[:,None]>=3))
            if not chosen[0].numel(): continue
            matches = torch.stack([chosen[0],chosen[1],nearest[chosen]]).cpu().numpy().T
            for block in np.split(matches, np.flatnonzero(np.diff(matches[:,0]))+1):
                j = block[0,0]
                scores[scale,start+j] = geometry(xy[left[j],block[:,1]],xy[right[j],block[:,2]])
    return scores


def main(roles):
    cv2.setNumThreads(1)
    cv2.setRNGSeed(73)
    torch.set_num_threads(2)
    model=HardNet().cuda().eval()
    for role in roles:
        rows = pd.read_csv(PANELS/role/'images.csv')
        xy, sizes, vectors = descriptors(rows, model)
        a,b = np.triu_indices(len(rows),1)
        p,q = all_scores(xy,sizes,vectors,a,b)
        pairs = pd.DataFrame(dict(a=rows.image_id.to_numpy()[a], b=rows.image_id.to_numpy()[b],
                                  patch6=p, patch10=q, evidence=np.minimum(p,q)))
        pairs.to_csv(DEST/f'{role}_pairs.csv',index=False)
        rows[['image_id']].assign(points=sizes).to_csv(DEST/f'{role}_points.csv',index=False)
        print(role,len(pairs),np.count_nonzero(sizes),int((pairs.evidence>0).sum()),flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--roles',nargs='+',choices=['tune','holdout','test'],default=['tune','holdout','test'])
    main(parser.parse_args().roles)
