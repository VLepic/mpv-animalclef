"""Align each dorsal gland on alternate pore tiles, then measure the unseen texture."""
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from experiments.salamander_gland import local as gland
from experiments.graphs import META, OUT
from experiments.salamander_gland_registration import dot_map

DEST = OUT / '158_salamander_bilateral_pores'
CENTER = np.float32([56, 56])


def extract_one(key):
    cv2.setNumThreads(1)
    arrays = np.zeros((2, 3, 112, 112), dtype=np.float32)
    count = np.zeros(2, dtype=int)
    item = gland.selected_gland(int(key), 'top', paired=True)
    if item is None:
        return arrays, count
    gray, _, _, right, left = item
    for side, region in enumerate((right, left)):
        _, _, _, transform, sil, dots = region
        count[side] = len(dots)
        if len(dots) < 4:
            continue
        tile = cv2.warpAffine(gray, transform, (112, 112)).astype('f')
        mask = cv2.erode((sil > 0).astype('uint8'), np.ones((5, 5), np.uint8))
        blurred = cv2.GaussianBlur(tile, (0, 0), 2.5)
        residual = blurred - cv2.GaussianBlur(tile, (0, 0), .65)
        scale = np.sqrt(cv2.GaussianBlur(residual**2, (0, 0), 6) + 9.)
        arrays[side] = [dot_map({'dots': dots}), (residual/scale).clip(-3, 3)*mask, mask]
    return arrays, count


def extract():
    ids = META.index[META.dataset.eq('SalamanderID2025') & META.orientation.eq('top')]
    path = DEST / 'glands.npz'
    if not path.exists():
        with ProcessPoolExecutor(5) as pool:
            arrays, counts = zip(*pool.map(extract_one, ids, chunksize=4), strict=True)
        np.savez_compressed(path, ids=ids.to_numpy(), maps=np.stack(arrays).astype('float16'), counts=counts)
    with np.load(path) as data:
        assert np.array_equal(data['ids'], ids)
        return ids, data['maps'].astype('f'), data['counts']


def transforms():
    result = []
    for angle in (-9, 0, 9):
        for scale in (.94, 1., 1.06):
            for dx in (-3, 0, 3):
                for dy in (-3, 0, 3):
                    t = cv2.getRotationMatrix2D(tuple(CENTER.astype(float)), angle, scale)
                    t[:, 2] += [dx, dy]
                    result.append(cv2.invertAffineTransform(t))
    return np.stack(result).astype('f')


def sample(maps, coords):
    grid = torch.as_tensor(coords*2/111 - 1, device=maps.device)
    grid = grid.unsqueeze(0).expand(len(maps), -1, -1, -1)
    values = F.grid_sample(maps, grid, align_corners=True, mode='bilinear')
    return values.flatten(2)


@torch.inference_mode()
def compare(source, target, poses, coords, halves):
    fixed = sample(target, coords)
    nd = len(source)
    chosen = torch.full((2, nd, nd), -2., device=source.device)
    texture = torch.zeros_like(chosen)
    support = torch.zeros_like(chosen)
    fixed_fields = []
    for h in halves:
        fixed_fields.append((F.normalize(fixed[:, 0, h]), F.normalize(fixed[:, 1, ~h]), fixed[:, 2, ~h].contiguous()))
    constant = np.concatenate([coords, np.ones_like(coords[:, :, :1])], axis=-1)
    for transform in poses:
        warped = sample(source, constant @ transform.T)
        for k, h in enumerate(halves):
            points, pixels, mask = fixed_fields[k]
            train = F.normalize(warped[:, 0, h]) @ points.T
            overlap = warped[:, 2, ~h] @ mask.T
            available = torch.maximum(warped[:, 2, ~h].sum(1)[:, None], mask.sum(1)[None, :])
            coverage = overlap / available.clamp_min(1)
            eligible = (overlap >= 20) & (coverage >= .40)
            train = torch.where(eligible, train, -2.)
            win = train > chosen[k]
            validation = F.normalize(warped[:, 1, ~h]) @ pixels.T
            chosen[k] = torch.where(win, train, chosen[k])
            texture[k] = torch.where(win, validation, texture[k])
            support[k] = torch.where(win, coverage, support[k])
    valid = (chosen > -1.5).all(0)
    return {name: torch.where(valid, value, 0.).cpu().numpy() for name, value in
            [('peak', chosen.mean(0)), ('texture', texture.mean(0)), ('weaker', texture.amin(0)),
             ('visible', support.mean(0)), ('valid', valid.float())]}


def main():
    ids, values, n = extract()
    torch.set_float32_matmul_precision('high')
    x = torch.from_numpy(values).to('cuda')
    y0, x0 = np.meshgrid(np.arange(32, 82, 2), np.arange(15, 98, 2), indexing='ij')
    coords = np.stack((x0, y0), axis=-1).astype('f')
    first = torch.from_numpy(((x0//12 + y0//12) % 2).ravel().astype(bool)).cuda()
    masks = (first, ~first)
    output = {}
    for label, src, dst in [('right', 0, 0), ('left', 1, 1), ('opposite', 0, 1)]:
        target = x[:, dst]
        if label == 'opposite':
            # Mirror around the horizontal major axis passing through y=56.
            target = torch.roll(torch.flip(target, dims=[2]), 1, dims=[2])
        result = compare(x[:, src], target, transforms(), coords, masks)
        for k, v in result.items():
            output[label + '_' + k] = (v + v.T) * .5
        print(label, float(np.mean(output[label + '_valid'])), flush=True)
    np.savez_compressed(DEST / 'similarities.npz', ids=ids.to_numpy(), **output)
    pd.DataFrame(dict(image_id=ids, right=n[:, 0], left=n[:, 1], both=(n >= 4).all(1))).to_csv(DEST / 'coverage.csv', index=False)
    paired = np.flatnonzero((n >= 4).all(1))
    probes = paired[:32]
    ident = np.array([[[1, 0, 0], [0, 1, 0]]], dtype='f')
    check = compare(x[probes, 0], x[probes, 0], ident, coords, masks)
    valid = np.diag(check['valid']) == 1
    assert valid.sum() >= 28 and np.min(np.diag(check['texture'])[valid]) > .995


if __name__ == '__main__':
    torch.set_num_threads(2)
    main()
