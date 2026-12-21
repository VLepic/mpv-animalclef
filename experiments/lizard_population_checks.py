"""Cross-check the population voter against float32 exhaustive nearest neighbours."""
import numpy as np
import pandas as pd
import torch

from experiments.lizard_population_spots import DEST,ROLES


def check():
    rng = np.random.default_rng(127)
    stats = []
    torch.backends.cuda.matmul.allow_tf32 = False
    for role in ROLES:
        with np.load(DEST/f'{role}_spots.npz') as data:
            vec = torch.as_tensor(data['vec'],device='cuda').float()
            counts = data['n']
        with np.load(DEST/f'{role}_votes.npz') as data:
            idx = data['index']
            weights = data['weight'].astype(float)
        for i in rng.choice(len(counts),20,replace=False):
            u = rng.integers(counts[i])
            ref = vec[i,u]
            val,_ = torch.matmul(vec,ref).max(dim=1)
            val[i] = -1.
            top,image = val.topk(6)
            val,image = top.cpu().numpy(),image.cpu().numpy()
            strength = np.log(np.maximum(1e-5,1-val[-1])/np.maximum(1e-5,1-val[:5]))
            use = (idx[:,0]==i)&(idx[:,2]==u)
            observed = {int(j):w for j,w in zip(idx[use,1],weights[use],strict=True)}
            reference = dict(zip(image[:5],strength,strict=True))
            assert i not in observed and len(observed)<=5
            difference = max((abs(observed.get(j,0.)-reference.get(j,0.)) for j in observed.keys()|reference.keys()),default=0.)
            stats.append(dict(role=role,source=int(i),point=int(u),top_equal=bool(observed and max(observed,key=observed.get)==image[0]),
                             gap=float(val[0]-val[1]),largest_log_weight_error=float(difference)))
    result = pd.DataFrame(stats)
    result.to_csv(DEST/'precision_check.csv',index=False)
    assert result.loc[result.gap>.002,'top_equal'].all() and result.largest_log_weight_error.max()<.05


if __name__=='__main__':
    check()
