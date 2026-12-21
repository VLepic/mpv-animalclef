"""Fit masked adapters with all large-group identities and separate recurrence controls held out."""
import hashlib
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from experiments.hsu_reproduction.features import Miew
from experiments import salamander_same_view as old
from experiments.graphs import EMB,META,OUT

DEST = OUT/'151_salamander_connected_recaptures'
STRESS = OUT/'150_salamander_density_stress'


def draw(table,fraction,seed):
    rng = np.random.default_rng(seed)
    topo = table.groupby('identity').orientation.apply(lambda v:min(4,int(v.eq('top').sum())))
    chosen = []
    for _,names in topo.groupby(topo):
        shuffled = rng.permutation(names.index)
        chosen.extend(shuffled[:round(fraction*len(shuffled))])
    return table.index[table.identity.isin(chosen)]


def designs():
    selected = pd.read_csv(STRESS/'selected_groups.csv',dtype={'cluster':str})
    target = np.unique(np.concatenate([np.fromstring(s,sep=',',dtype=int) for s in selected.members]))
    known = META[META.dataset.eq('SalamanderID2025') & META.split.eq('train')]
    pool = known[~known.identity.isin(known.identity.loc[target])]
    control = draw(pool,.25,15100)
    dev = pool.drop(control)
    folds = {}
    for i in range(3):
        fit = draw(dev,.64,15101+i)
        cal = dev.index.difference(fit)
        excluded = set(known.identity.loc[np.r_[target,control]])
        assert excluded.isdisjoint(known.identity.loc[fit.union(cal)]) and set(known.identity.loc[fit]).isdisjoint(known.identity.loc[cal])
        folds[f'fold{i}'] = dict(fit=fit,cal=cal)
    return folds,control,target


def main():
    rows = META[META.dataset.eq('SalamanderID2025')]
    weights = EMB.parent/'weights/SalamanderID2025.pt'
    checksum = hashlib.sha256(weights.read_bytes()).hexdigest()
    model = Miew().cuda().eval().requires_grad_(False)
    loaded = model.load_state_dict(torch.load(weights,weights_only=True,map_location='cpu'),strict=False)
    assert not loaded.unexpected_keys
    with np.load(old.BODY/'vectors.npz') as data:
        assert np.array_equal(rows.index,data['ids'])
        raw = data['body']
    design,control,target = designs()
    pool = [rows.loc[control,['identity']].assign(role='control',fold='all'),
            rows.loc[target,['identity']].assign(role='target',fold='all')]
    for fold,roles in design.items():
        pool.extend(rows.loc[ix,['identity']].assign(role=role,fold=fold) for role,ix in roles.items())
    pd.concat(pool).to_csv(DEST/'splits.csv.gz')
    bank = {}
    with patch.object(old,'DEST',DEST):
        pre = old.prefix(model,rows,raw)
        for fold,s in design.items():
            bank[fold] = old.train(model,rows,s['fit'],pre,raw,fold,checksum)
            batches = pd.read_csv(DEST/f'{fold}_batches.csv').to_numpy()
            assert batches.shape==(96,32) and np.isin(batches,s['fit']).all()
            print(fold,len(s['fit']),len(s['cal']),flush=True)
    np.savez(DEST/'adapted.npz',ids=rows.index.to_numpy(),**bank)


if __name__=='__main__':
    torch.set_num_threads(2)
    main()
