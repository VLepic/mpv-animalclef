"""Verify lizard recaptures by matching both rectified belly images at once."""
import hashlib
import json

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from kornia.feature import LoFTR
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiments.graphs import OUT
from experiments.lizard_dense_belly import canonical, raw_image, sources
from experiments.lizard_geometric_rivals import GEOMETRY, matrix, read_pairs
from experiments.lizard_new_recaptures import DEST as FRESH, NEW
from experiments.lizard_unused_recaptures import DEST as NATURAL

DEST = OUT / '188_lizard_loftr'
ROLES = ('fit', 'cal', 'holdout', *NEW, 'natural176', 'test')
FEATURES = ('mass', 'inliers', 'fraction', 'cells', 'contrast', 'texture')


def directory(role):
    if role == 'natural176':
        return NATURAL
    return FRESH if role in NEW else GEOMETRY


def population(role):
    if role == 'fit':
        return sources(role)
    if role == 'natural176' or role in NEW:
        rows = pd.read_csv(directory(role)/'photos.csv', dtype=str).set_index('image_id')
        return rows.loc[rows.role.eq(role)]
    return sources(role)


def parent(role):
    folder = NATURAL if role == 'natural176' else FRESH
    return pd.read_csv(folder/f'{role}_predictions.csv', dtype=str).set_index('image_id')


def sparse_verifier():
    fit = read_pairs(GEOMETRY/'fit_pairs.csv.gz').dropna(subset=['separate'])
    truth = population('fit').identity
    same = truth.loc[fit.a].to_numpy() == truth.loc[fit.b].to_numpy()
    return make_pipeline(StandardScaler(), LogisticRegression(C=.3, max_iter=500)).fit(matrix(fit, False), same)


def shortlist(similarity, count):
    top = np.argsort(-similarity, axis=1, kind='stable')[:, :count]
    return {tuple(sorted((i, j))) for i, row in enumerate(top) for j in row
            if i != j and np.isfinite(similarity[i, j])}


def images(role, keys):
    gray, safe = zip(*(canonical(*raw_image(key,role)) for key in keys), strict=True)
    gray = np.stack(gray)
    safe = np.stack([cv2.erode(im, np.ones((9,9), np.uint8)) > 0 for im in safe])
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(6,8))
    enhanced = np.stack([clahe.apply(im) for im in gray])
    planes = gray.astype('float32') / 255
    highpass = np.stack([cv2.GaussianBlur(im,(0,0),1) - cv2.GaussianBlur(im,(0,0),4) for im in planes])
    return torch.as_tensor(enhanced, device='cuda')[:,None].float()/255, safe, highpass


def retrieval(model, pictures):
    embeddings = []
    for flipped in (False, True):
        batches = []
        for batch in pictures.split(12):
            batch = batch.flip((-2,-1)) if flipped else batch
            coarse, _ = model.backbone(batch)
            appearance = F.adaptive_avg_pool2d(coarse, (4,3)).flatten(1)
            batches.append(F.normalize(appearance).cpu().numpy())
        embeddings.append(np.concatenate(batches))
    first, reverse = embeddings
    sim = np.maximum((first@first.T + reverse@reverse.T)/2, (first@reverse.T + reverse@first.T)/2)
    np.fill_diagonal(sim, -np.inf)
    return sim


def candidate_pairs(role, keys, model, similarity):
    geo = read_pairs(directory(role)/f'{role}_pairs.csv.gz').dropna(subset=['separate'])
    a, b = keys.get_indexer(geo.a), keys.get_indexer(geo.b)
    assert min(a.min(), b.min()) >= 0
    sparse = np.full(similarity.shape, -np.inf)
    sparse[a,b] = sparse[b,a] = model.decision_function(matrix(geo, False))
    dense_set = shortlist(similarity, 4)
    sparse_set = shortlist(sparse, 3)
    extra = set()
    if role != 'fit':
        groups = parent(role).loc[keys]
        alternatives = list(groups.columns.difference(['before']))
        if role != 'natural176':
            texture = pd.read_csv(OUT/'132_lizard_registered_belly_texture'/f'{role}_predictions.csv',dtype=str).set_index('image_id')
            groups['texture'] = texture.loc[keys,'rank_texture']
            alternatives.append('texture')
        old = groups.before.to_numpy()
        for method in alternatives:
            labels = groups[method].to_numpy()
            i, j = np.where(np.triu((labels[:,None] == labels) & (old[:,None] != old), 1))
            extra.update(zip(i,j))
    pairs = sorted(dense_set | sparse_set | extra)
    frame = pd.DataFrame(pairs, columns=['i','j'])
    i,j = frame.i.to_numpy(), frame.j.to_numpy()
    frame['a'], frame['b'] = keys[i], keys[j]
    frame['from_dense'] = [p in dense_set for p in pairs]
    frame['from_sparse'] = [p in sparse_set for p in pairs]
    frame['previous_proposal'] = [p in extra for p in pairs]
    frame['sparse_known'] = np.isfinite(sparse[i,j])
    frame['sparse'] = np.where(frame.sparse_known,sparse[i,j],-12.)
    return frame


def local_correlation(left, right, mask0, mask1, affine):
    h,w = left.shape
    y,x = np.mgrid[8:h-8:3, 8:w-8:3]
    points = np.column_stack((x.ravel(),y.ravel())).astype('float32')
    mapped = points @ affine[:,:2].T + affine[:,2]
    xy = np.rint(mapped).astype(int)
    ix,iy = xy.T
    # Keep one common support for the true alignment and the four control shifts.
    safe = (ix>=10)&(ix<w-10)&(iy>=10)&(iy<h-10)&mask0[y.ravel(),x.ravel()]
    ix,iy = ix[safe],iy[safe]
    dxdy = ((0,0),(8,0),(-8,0),(0,8),(0,-8))
    inside = np.ones(len(ix), bool)
    for dx,dy in dxdy:
        inside &= mask1[iy+dy,ix+dx]
    if inside.sum() < 60:
        return 0., 0.
    src = left[y.ravel()[safe][inside],x.ravel()[safe][inside]]
    src = src-src.mean()
    correlations = []
    for dx,dy in dxdy:
        tgt = right[iy[inside]+dy,ix[inside]+dx]
        tgt = tgt-tgt.mean()
        correlations.append(float(np.dot(src,tgt)/max(1e-8,np.linalg.norm(src)*np.linalg.norm(tgt))))
    return correlations[0]-max(correlations[1:]), correlations[0]


def evidence(p,q,confidence,m0,m1,img0,img1):
    xy0,xy1 = np.rint(p).astype(int),np.rint(q).astype(int)
    h,w = m0.shape
    indices = ((xy0 >= 0) & (xy0 < [w,h]) & (xy1 >= 0) & (xy1 < [w,h])).all(axis=1)
    p,q,confidence,xy0,xy1 = (a[indices] for a in (p,q,confidence,xy0,xy1))
    take = m0[xy0[:,1],xy0[:,0]] & m1[xy1[:,1],xy1[:,0]]
    p,q,confidence = p[take],q[take],confidence[take]
    if len(p)<4:
        return (0.,)*len(FEATURES)
    affine, inside = cv2.estimateAffinePartial2D(p,q, method=cv2.RANSAC, ransacReprojThreshold=4., maxIters=1000)
    if affine is None or not .55 <= np.linalg.norm(affine[0,:2]) <= 1.8:
        return (0.,)*len(FEATURES)
    use = inside.ravel().astype(bool)
    def cells(points):
        return len(np.unique((points[:,0]/(w/4)).astype(int) + 4*(points[:,1]/(h/5)).astype(int)))
    count = min(cells(p[use]), cells(q[use]))
    contrast, texture = local_correlation(img0,img1,m0,m1,affine)
    return (float(confidence[use].sum()), use.sum(), use.mean(), count, contrast, texture)


def evaluate_pairs(model, pictures, masks, textures, candidates):
    rows = []
    for offset in range(0,len(candidates),8):
        batch = candidates.iloc[offset:offset+8]
        i,j = batch.i.to_numpy(copy=True), batch.j.to_numpy(copy=True)
        both = []
        for flip in (False, True):
            query, partner = pictures[i],pictures[j]
            if flip:
                partner = partner.flip((-2,-1))
            match = model({'image0':query, 'image1':partner})
            pts0,pts1,weights,ids = [match[k].cpu().numpy() for k in ('keypoints0','keypoints1','confidence','batch_indexes')]
            per_pair = []
            for idx,(left,right) in enumerate(zip(i,j)):
                mask, img = masks[right], textures[right]
                use = ids==idx
                if flip:
                    mask, img = mask[::-1,::-1], img[::-1,::-1]
                per_pair.append(evidence(pts0[use],pts1[use],weights[use],masks[left],mask,textures[left],img))
            both.append(per_pair)
        for forward,reverse in zip(*both, strict=True):
            # Geometric support chooses orientation independently of identity labels.
            rows.append(max((forward,reverse), key=lambda values: values[0]*np.sqrt(values[3])))
    return pd.DataFrame(rows,columns=FEATURES)


@torch.inference_mode()
def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    model = LoFTR(pretrained='outdoor').eval().cuda()
    sparse = sparse_verifier()
    from pathlib import Path
    weights = Path(torch.hub.get_dir())/'checkpoints/loftr_outdoor.ckpt'
    (DEST/'weights.json').write_text(json.dumps({'model':'Kornia LoFTR outdoor','sha256':hashlib.sha256(weights.read_bytes()).hexdigest()},indent=2)+'\n')
    for role in ROLES:
        path = DEST/f'{role}_scores.csv.gz'
        if path.exists():
            continue
        keys = population(role).index.astype(str)
        pics, masks, planes = images(role,keys)
        if role=='fit':
            sample = pics[:8]
            transformed = .75*sample.roll((3,4),dims=(-2,-1))+.1
            correct = model({'image0':sample,'image1':transformed})
            delta = correct['keypoints1']-correct['keypoints0']
            accurate = (torch.linalg.vector_norm(delta-delta.new_tensor([4.,3.]),dim=1) < 3)
            counts = torch.bincount(correct['batch_indexes'][accurate],minlength=len(sample)).tolist()
            assert min(counts)>=5, counts
            (DEST/'synthetic.json').write_text(json.dumps({'correct_interior_shift_matches':counts},indent=2)+'\n')
        candidates = candidate_pairs(role,keys,sparse,retrieval(model,pics))
        total = pd.concat([candidates,evaluate_pairs(model,pics,masks,planes,candidates)],axis=1)
        tmp = path.with_suffix('.partial.gz')
        total.to_csv(tmp,index=False)
        tmp.replace(path)
        print(role,len(total),flush=True)


if __name__ == '__main__':
    main()
