"""Measure registered, off-landmark HardNet patches in both photographs."""
import argparse

import cv2
import numpy as np
import pandas as pd
import torch
from kornia.feature import HardNet

from experiments import lizard_registered_texture as rank
from experiments.lizard_dense_belly import OUT, PANELS, ROLES, raw_image, sources
from experiments.lizard_recapture_evaluate import masks_for

DEST = OUT/'177_lizard_registered_hardnet'
FIELDS = ['patch_sites','patch_cosine','patch_advantage','patch_wins','mean_patch_advantage']
SHIFT = np.array([(0, 0), (16, 0), (-16, 0), (0, 16), (0, -16)], np.int32)
GRID = np.array([(x, y) for y in range(24, 488, 12) for x in range(24, 488, 12)], np.int32)
PATCH = np.ones((32, 32), np.uint8)


def prepare(rgb, mask):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    assert gray.shape == mask.shape == (512, 512)
    pix = gray.astype('float32')
    avg = cv2.blur(pix, (32, 32))
    variance = cv2.blur(pix*pix, (32, 32)) - avg*avg
    return gray, mask.astype('uint8'), variance[GRID[:, 1], GRID[:, 0]]


def away(mask, points):
    safe = mask.copy()
    for x, y in np.rint(points).astype(int):
        cv2.circle(safe, (x, y), 6, 0, thickness=-1)
    return safe


def patches(source, target, matrix, first, second):
    image, mask, contrast = source
    dest, other, _ = target
    a = away(mask, first)
    b = cv2.warpAffine(away(other, second).astype('float32'), matrix, (512,512),
                       flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    a = cv2.erode(a, PATCH, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    b = cv2.erode((b >= .999).astype('uint8'), PATCH, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    positions = GRID[:,None,:] + SHIFT
    valid = b[positions[:,:,1], positions[:,:,0]] > 0
    use = (a[GRID[:,1], GRID[:,0]] > 0) & valid[:,0] & (valid[:,1:].sum(axis=1) >= 2)
    use &= (GRID >= first.min(axis=0)-54).all(axis=1) & (GRID <= first.max(axis=0)+54).all(axis=1)
    locations = np.flatnonzero(use)
    order = locations[np.argsort(-contrast[locations], kind='stable')]
    chosen = []
    for i in order:
        if all(np.square(GRID[i]-GRID[j]).sum() >= 24**2 for j in chosen):
            chosen.append(i)
        if len(chosen) == 10:
            break
    if len(chosen) < 3:
        return None
    warped = cv2.warpAffine(dest, matrix, (512,512), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    blocks = []
    for idx in chosen:
        x, y = GRID[idx]
        tiles = [image[y-16:y+16,x-16:x+16]]
        for (x, y), usable in zip(positions[idx], valid[idx], strict=True):
            patch = warped[y-16:y+16,x-16:x+16] if usable else np.zeros((32,32),np.uint8)
            tiles.append(patch)
        blocks.append(tiles)
    return np.array(blocks), valid[chosen,1:]


@torch.inference_mode()
def measure(network, jobs):
    sizes = [len(blocks) for _, _, blocks, _ in jobs]
    tiles = torch.from_numpy(np.concatenate([blocks for _, _, blocks, _ in jobs]).reshape(-1,1,32,32))
    values = []
    for block in tiles.split(1024):
        feat = network(block.cuda().to(torch.float32)/255.)
        values.append(feat.cpu().numpy())
    desc = np.concatenate(values).reshape(-1,6,128)
    cosine = (desc[:,0:1] * desc[:,1:]).sum(axis=2)
    offset = 0
    records = []
    for (row, direction, _, valid), n in zip(jobs, sizes, strict=True):
        cos = cosine[offset:offset+n]
        alt = np.where(valid, cos[:,1:], -np.inf).max(axis=1)
        gap = cos[:,0] - alt
        records.append(dict(row=row, direction=direction, sites=n, cosine=cos[:,0].mean(),
                            advantage=gap.mean(), wins=(gap>0).mean()))
        offset += n
    return records


def collect(role, ids, frame, body, panel_dir=None):
    fresh = panel_dir is not None
    fits = panel_dir/role if fresh else rank.PRIOR/'fit' if role=='fit' else rank.OUTPUT if role=='test' else PANELS/role
    d, pairs = rank.shortlist(role, panel_dir/'population' if fresh else rank.POP, ids)
    assert np.array_equal(frame[['a','b']], d[['a','b']])
    index = np.arange(len(d)) if role=='fit' else d.index.to_numpy()
    for detector in ('aliked', 'sift'):
        with np.load(fits/f'{detector}_matches.npz') as data:
            edges, points, triples = (data[key] for key in ('pairs','keypoints','matches'))
            assert np.array_equal(data['image_ids'], ids) and np.array_equal(edges[index], pairs)
        limits = np.searchsorted(triples[:,0], np.arange(len(edges)+1))
        inside = np.array([mask[np.clip(np.rint(v[:,1]).astype(int),0,511),
                                np.clip(np.rint(v[:,0]).astype(int),0,511)] > 0
                           for (mask, _), v in zip(body, points, strict=True)])
        for k in np.flatnonzero(frame.chosen_detector.eq(detector) & frame[detector+'_inliers'].ge(4)):
            j = index[k]
            a, b = edges[j]
            u, v = triples[limits[j]:limits[j+1],1:].T
            use = inside[a,u] & inside[b,v]
            landmarks = rank.landmarks(points[a,u[use]], points[b,v[use]])
            if landmarks is not None:
                yield k, a, b, landmarks


def extract(role, network):
    extra = role in ('natural176','texas176')
    panel_dir = OUT/'176_lizard_unused_recaptures' if extra else rank.FRESH if role in rank.NEW else None
    if panel_dir is not None:
        tab = pd.read_csv(panel_dir/'photos.csv')
        ids = pd.Index(tab.loc[tab.role.eq(role),'image_id'])
    else:
        ids = sources(role).index
    feature_dir = panel_dir/'rank132' if extra else rank.DEST
    frame = pd.read_csv(feature_dir/f'{role}_pairs.csv.gz', dtype={'a':str,'b':str})
    body = masks_for(role, ids)
    images = [prepare(raw_image(key,role)[0], item[0]) for key,item in zip(ids,body,strict=True)]
    jobs, records = [], []
    for row, a, b, (mx, u, v) in collect(role, ids, frame, body, panel_dir):
        for direction, p, q, m, x, y in [(0,a,b,mx,u,v), (1,b,a,cv2.invertAffineTransform(mx),v,u)]:
            parts = patches(images[p], images[q], m, x, y)
            if parts is not None:
                jobs.append((row, direction, *parts))
        if len(jobs) >= 42:
            records.extend(measure(network,jobs))
            jobs.clear()
    if jobs:
        records.extend(measure(network,jobs))
    stats = pd.DataFrame(records)
    two = stats.groupby('row').filter(lambda g: len(g)==2)
    low = two.groupby('row')[['sites','cosine','advantage','wins']].min()
    low.columns = FIELDS[:4]
    low[FIELDS[-1]] = two.groupby('row').advantage.mean()
    frame = frame.join(low)
    frame['usable_patches'] = frame.patch_sites.notna()
    frame.to_csv(DEST/f'{role}_pairs.csv.gz', index=False)
    print(role,len(ids),len(frame),len(low), flush=True)


def synthetic(network):
    ids = sources('fit').groupby('identity').head(1).index[:32]
    jobs = []
    for n,key in enumerate(ids):
        rgb, alpha = raw_image(key,'fit')
        origin = prepare(rgb,alpha)
        distance = cv2.distanceTransform(alpha.astype('uint8'), cv2.DIST_L2, 5)
        ys,xs = np.nonzero(distance > .45*distance.max())
        sites = np.column_stack((xs,ys))
        points = sites[np.linspace(0,len(sites)-1,7).astype(int)].astype('float32')
        mx = cv2.getRotationMatrix2D(tuple(sites.mean(axis=0)), 19., .92)
        moved = cv2.warpAffine(rgb,mx,(512,512))
        moved = np.clip(moved.astype('float32')*.81+19,0,255).astype('uint8')
        alpha2 = cv2.warpAffine(alpha.astype('uint8'),mx,(512,512),flags=cv2.INTER_NEAREST)>0
        target = prepare(moved,alpha2)
        for offset in (0,16):
            trans = mx.copy()
            trans[0,2] += offset
            other = points@trans[:,:2].T+trans[:,2]
            parts = patches(origin,target,trans,points,other)
            if parts is not None:
                jobs.append((n,offset,*parts))
    report = pd.DataFrame(measure(network,jobs))
    assert len(report) and report.direction.nunique() == 2
    report.to_csv(DEST/'synthetic.csv',index=False)
    print(report.groupby('direction').advantage.describe().to_string(),flush=True)


if __name__ == '__main__':
    args = argparse.ArgumentParser()
    args.add_argument('roles',nargs='+',choices=(*ROLES,*rank.NEW,'synthetic','natural176','texas176'))
    cv2.setNumThreads(1)
    cv2.setRNGSeed(129)
    torch.set_num_threads(2)
    net = HardNet().cuda().eval()
    for role in args.parse_args().roles:
        synthetic(net) if role=='synthetic' else extract(role,net)
