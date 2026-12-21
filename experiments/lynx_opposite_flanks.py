"""Fit masked MiewID LoRA adapters by matching the opposite flank of the same lynx."""
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from experiments.hsu_reproduction.features import Miew, normalize
from experiments.graphs import EMB, META, OUT
from experiments.lynx_masked_miew import Crops, Head
from experiments.lynx_registered_fur import parents

DEST = OUT/'163_lynx_opposite_flanks'


class SideImages(Dataset):
    def __init__(self, rows):
        self.photos = Crops(rows)

    def __len__(self):
        return len(self.photos)

    def __getitem__(self, i):
        return self.photos[i][1]


@torch.inference_mode()
def prefixes(model, rows, directory):
    prefix = torch.nn.Sequential(model.backbone.conv_stem, model.backbone.bn1, model.backbone.blocks)
    photos = SideImages(rows)
    assert photos.photos.valid.all()
    loader = DataLoader(photos, batch_size=12, num_workers=4, pin_memory=True)
    arrays = {}
    start = 0
    for images in loader:
        stop = start + len(images)
        left = rows.orientation.iloc[start:stop].eq('left').to_numpy(copy=True)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            raw = normalize(images)
            features = prefix(raw)
            other = features.clone()
            if left.any():
                other[left] = prefix(raw[left].flip([-1]))
        for name, value in [('native', features), ('aligned', other)]:
            if name not in arrays:
                arrays[name] = np.lib.format.open_memmap(Path(directory)/f'{name}.npy', mode='w+',
                        shape=(len(rows), *value.shape[1:]), dtype=np.float16)
            arrays[name][start:stop] = value.float().cpu().numpy()
        start = stop
    assert start == len(rows)
    return arrays


def batches(rows, training):
    pool = rows.loc[rows.index.intersection(training)]
    split = {(who, side): rows.index.get_indexer(part.index) for (who, side), part in pool.groupby(['identity','orientation'])}
    names = sorted(pool.identity.unique())
    rng = np.random.default_rng(163)
    result = []
    for _ in range(96):
        indices = []
        for who in rng.permutation(names):
            for side in ('left','right'):
                candidates = split.get((who, side), [])
                if len(candidates):
                    indices.extend(rng.choice(candidates, min(2, len(candidates)), replace=False))
        result.append(np.asarray(indices))
    return result


@torch.inference_mode()
def encode(head, array):
    return np.concatenate([head(torch.as_tensor(array[i:i+32], device='cuda', dtype=torch.bfloat16)).cpu().numpy()
                           for i in range(0, len(array), 32)])


def cross_entropy(logits, same):
    valid = same.any(dim=1)
    target = same[valid].float()
    target /= target.sum(dim=1, keepdim=True)
    return -(target * F.log_softmax(logits[valid], dim=1)).sum(dim=1).mean()


def train(head, array, frozen, rows, samples):
    touched = np.unique(np.concatenate(samples))
    loc = pd.Index(touched)
    x = torch.as_tensor(array[touched], device='cuda', dtype=torch.bfloat16)
    y = torch.tensor(pd.factorize(rows.identity.iloc[touched])[0], device='cuda')
    side = torch.tensor(rows.orientation.iloc[touched].eq('left').to_numpy(), device='cuda')
    reference = torch.tensor(frozen[touched], device='cuda')
    params = [p for p in head.parameters() if p.requires_grad]
    assert sum(p.numel() for p in params) == 19840
    opt = torch.optim.AdamW(params, lr=.0005, weight_decay=.01)
    stats = []
    for i, batch in enumerate(samples):
        pos = torch.tensor(loc.get_indexer(batch), device='cuda')
        v = head(x[pos])
        left = side[pos]
        label = y[pos]
        truth = label[left, None] == label[~left][None, :]
        z = v[left] @ v[~left].T / .09
        pair = (cross_entropy(z, truth) + cross_entropy(z.T, truth.T))/2
        drift = (1 - (reference[pos]*v).sum(dim=1)).mean()
        loss = pair + .25*drift
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 3)
        opt.step()
        stats.append(dict(step=i+1, loss=float(loss.detach()), pair=float(pair.detach()), drift=float(drift.detach())))
    return stats


def main():
    torch.set_num_threads(2)
    torch.manual_seed(163)
    rows = META[META.dataset.eq('LynxID2025') & META.orientation.isin(['left','right'])]
    base = OUT/'135_lynx_masked_miew/vectors.npz'
    with np.load(base) as archive:
        pos = pd.Index(archive['ids']).get_indexer(rows.index)
        assert pos.min() >= 0
        ok = archive['valid'][pos].astype(bool)
        rows = rows.iloc[np.flatnonzero(ok)]
        expected = archive['body'][pos[ok]]
    model = Miew().cuda().eval().requires_grad_(False)
    weights = EMB.parent/'weights/LynxID2025.pt'
    check = model.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True), strict=False)
    assert not check.unexpected_keys
    training = parents()['train'].index
    samples = batches(rows, training)
    assert set(rows.index[np.concatenate(samples)]).issubset(training)
    pd.DataFrame([rows.index[s].to_numpy() for s in samples]).to_csv(DEST/'training_batches.csv', index=False)
    rows.loc[rows.index.intersection(training), ['identity','orientation']].to_csv(DEST/'training_photos.csv')
    embeddings, fits = {}, []
    with TemporaryDirectory(prefix='lynx_flanks_') as folder:
        arrays = prefixes(model, rows, folder)
        print('extracted', len(rows), flush=True)
        for mode, array in arrays.items():
            torch.manual_seed(163)
            head = Head(model).cuda().eval()
            frozen = encode(head, array)
            embeddings['frozen_'+mode] = frozen
            if mode == 'native':
                cosine = np.einsum('ij,ij->i', expected, frozen)
                assert cosine.min() > .998, cosine.min()
                pd.DataFrame({'image_id':rows.index, 'cosine':cosine}).to_csv(DEST/'reproduction.csv', index=False)
            stats = train(head, array, frozen, rows, samples)
            fits.append(pd.DataFrame(stats).assign(model=mode))
            state = {n:p.detach().cpu() for n,p in head.named_parameters() if p.requires_grad}
            torch.save(dict(rank=8,alpha=16,base_sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),
                            weights=state), DEST/f'{mode}_adapter.pt')
            embeddings['lora_'+mode] = encode(head, array)
            print('trained', mode, flush=True)
    pd.concat(fits).to_csv(DEST/'training.csv', index=False)
    assert all(np.isfinite(v).all() for v in embeddings.values())
    np.savez(DEST/'vectors.npz', ids=rows.index.to_numpy(), **embeddings)


if __name__ == '__main__':
    main()
