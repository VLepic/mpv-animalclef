"""Refit two additional same-view adapters for each identity-disjoint evaluation panel."""
import hashlib
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from experiments.hsu_reproduction.features import Miew
from experiments import salamander_same_view as old
from experiments.graphs import EMB,META,OUT

DEST = OUT/'145_salamander_consensus_transfer'


def designs():
    first = old.splits()
    records = []
    out = {}
    for name,s in first.items():
        dev = s['fit'].union(s['cal']).sort_values()
        counts = pd.crosstab(META.identity.loc[dev],META.orientation.loc[dev])
        strata = 2*counts.top.ge(2).astype(int)+counts.right.ge(2).astype(int)
        for rep in (1,2):
            rng = np.random.default_rng(14500+rep)
            train = []
            for _,group in strata.groupby(strata):
                sample = rng.permutation(group.index.to_numpy(dtype=str))
                train.extend(sample[:round(0.63*len(sample))])
            fit = dev[META.identity.loc[dev].isin(train)]
            cal = dev.difference(fit)
            fold = f'{name}_r{rep}'
            out[fold] = dict(fit=fit,cal=cal,eval=s['eval'])
            populations = [set(META.identity.loc[v]) for v in out[fold].values()]
            assert populations[0].isdisjoint(populations[1]|populations[2]) and populations[1].isdisjoint(populations[2])
            for role,idx in out[fold].items():
                records.append(META.loc[idx,['identity']].assign(fold=fold,role=role))
    return out,pd.concat(records)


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
    design, table = designs()
    table.to_csv(DEST/'splits.csv.gz')
    bank = {}
    with patch.object(old,'DEST',DEST):
        pre = old.prefix(model,rows,raw)
        for fold,s in design.items():
            bank[fold] = old.train(model,rows,s['fit'],pre,raw,fold,checksum)
            batches = pd.read_csv(DEST/f'{fold}_batches.csv').to_numpy()
            assert batches.shape==(96,32) and np.isin(batches,s['fit']).all()
            print(fold,flush=True)
    np.savez(DEST/'adapted.npz',ids=rows.index.to_numpy(),**bank)


if __name__=='__main__':
    torch.set_num_threads(2)
    main()
