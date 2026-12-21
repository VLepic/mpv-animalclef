"""Sample transverse stripes along a central geodesic in a segmented animal."""
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

from experiments.post40.salamanders import RECORDS, SEG
from experiments.graphs import OUT

DEST = OUT / '63_salamander_pattern'
LENGTH, WIDTH = 40, 12


def graph(mask, radius):
    yy, xx = np.where(mask)
    index = np.full(mask.shape, -1, int)
    index[yy, xx] = np.arange(len(yy))
    edges = []
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        ty, tx = yy+dy, xx+dx
        inside = (ty>=0) & (ty<mask.shape[0]) & (tx>=0) & (tx<mask.shape[1])
        a = np.flatnonzero(inside)
        b = index[ty[a], tx[a]]
        keep = b >= 0
        edges.append((a[keep], b[keep], np.full(keep.sum(), np.hypot(dx, dy))))
    a, b, weight = (np.concatenate(part) for part in zip(*edges))
    size = (len(xx), len(xx))
    simple = coo_matrix((weight, (a, b)), shape=size).tocsr()
    rad = radius[yy, xx]
    cost = weight * (1 + 4 / np.maximum(.5, np.minimum(rad[a], rad[b])))
    central = coo_matrix((cost, (a, b)), shape=size).tocsr()
    return np.column_stack((xx, yy)), simple, central


def ribbon(image_id):
    empty = (np.zeros((LENGTH, WIDTH), np.float32), False)
    rec = RECORDS[image_id]
    x, y, u, v = rec['crop_box']
    mask = cv2.imread(str(SEG/rec['mask_path']), 0)[y:v, x:u]
    spots = cv2.imread(str(SEG/rec['spot_path']), 0)
    scale = 152 / max(mask.shape)
    shape = tuple(max(4, round(k*scale)) for k in mask.shape[::-1])
    mask = (cv2.resize(mask, shape, interpolation=cv2.INTER_AREA)>127).astype(np.uint8)
    soft = cv2.resize(spots, shape, interpolation=cv2.INTER_AREA).astype(np.float32)/255
    mask = np.pad(mask, 2)
    soft = np.pad(soft, 2)
    radius = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    core = (radius >= max(1., .16*radius.max())).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(core)
    if n < 2:
        return empty
    core = labels == (1+np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if core.sum() < 60:
        return empty
    coords, simple, central = graph(core, radius)
    r = radius[core]
    start = r.argmax()
    for _ in range(2):
        length = dijkstra(simple, indices=start, directed=False)
        end = length.argmax()
        start, previous = end, start
    _, parent = dijkstra(central, indices=previous, directed=False, return_predecessors=True)
    route = [end]
    while route[-1] != previous:
        route.append(parent[route[-1]])
    if len(route) < 12:
        return empty
    curve = gaussian_filter1d(coords[route].astype(float), 1.8, axis=0, mode='nearest')
    dist = np.r_[0, np.cumsum(np.linalg.norm(np.diff(curve, axis=0), axis=1))]
    at = np.linspace(.035*dist[-1], .965*dist[-1], LENGTH)
    xy = np.column_stack([np.interp(at, dist, axis) for axis in curve.T])
    delta = np.gradient(xy, axis=0)
    normal = np.column_stack((-delta[:, 1], delta[:, 0])) / np.maximum(np.linalg.norm(delta, axis=1)[:, None], 1e-6)
    def sample(field, offset):
        pos = xy[:, None, :] + offset[:, :, None]*normal[:, None, :]
        return cv2.remap(field, pos[:, :, 0].astype('f'), pos[:, :, 1].astype('f'), cv2.INTER_LINEAR)
    steps = np.broadcast_to(np.arange(90, dtype='f'), (LENGTH, 90))
    def extent(direction):
        inside = sample(mask.astype('f'), steps*direction)>.45
        return np.cumprod(inside, axis=1).sum(axis=1).clip(1, 89)-.5
    left, right = extent(-1), extent(1)
    offset = -left[:, None] + (left+right)[:, None]*np.linspace(.08, .92, WIDTH)
    pattern = sample(cv2.GaussianBlur(soft, (3, 3), .6), offset)
    return pattern, bool(pattern.std()>.025)


def compute():
    cv2.setNumThreads(1)
    ids = np.asarray(list(RECORDS))
    with ProcessPoolExecutor(5) as pool:
        values = list(pool.map(ribbon, ids.tolist(), chunksize=8))
    patterns, valid = zip(*values)
    np.savez(DEST/'ribbons.npz', image_id=ids, patterns=np.stack(patterns), valid=valid)
    print('usable', sum(valid), 'of', len(ids), flush=True)


if __name__ == '__main__':
    compute()
