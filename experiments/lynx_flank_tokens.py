"""Cache each foreground token's closest match in every same-flank photograph."""
import os

import numpy as np
import pandas as pd
import torch

from experiments import graphs
from experiments.lynx_regions import DEST as REGIONS

DEST = graphs.OUT / '83_lynx_flank_gallery'


@torch.inference_mode()
def main():
    with np.load(REGIONS/'regions.npz') as data:
        images = pd.Index(data['image_id'])
        features, valid = data['vectors'], data['valid']
    checks = []
    for side in ('left','right'):
        selected = np.flatnonzero(graphs.META.loc[images].orientation.eq(side).to_numpy())
        ids = images[selected]
        tokens = features[selected]
        mask = valid[selected]
        counts = mask.sum(axis=1)
        # Pack each reference's foreground tokens at the start of its row.
        packing = np.argsort(~mask,axis=1,kind='stable')[:,:counts.max()]
        ref = torch.from_numpy(np.take_along_axis(tokens,packing[:,:,None],axis=1)).cuda()
        usable = torch.arange(ref.shape[1],device='cuda')[None,:] < torch.from_numpy(counts).cuda()[:,None]
        q = torch.from_numpy(tokens[mask]).cuda()
        assert q.shape[0]==counts.sum()
        name = DEST/f'{side}_matches.npy'
        tmp = name.with_suffix('.tmp.npy')
        out = np.lib.format.open_memmap(tmp,mode='w+',dtype=np.uint8,shape=(len(q),len(ids)))
        for r in range(0,len(ids),72):
            batch = ref[r:r+72]
            columns = batch.flatten(0,1).T
            active = usable[r:r+72]
            for a in range(0,len(q),1536):
                sim = (q[a:a+1536]@columns).reshape(-1,len(batch),ref.shape[1])
                best = sim.masked_fill_(~active,-1.).amax(dim=2).float()
                out[a:a+len(best),r:r+len(batch)] = ((best.clamp(-1,1)+1)*127.5).round().byte().cpu().numpy()
        out.flush()
        starts = np.r_[0,np.cumsum(counts)]
        rng = np.random.default_rng(83)
        usable_pos = np.flatnonzero(counts>=8)
        for left,right in rng.choice(usable_pos,(16,2)):
            full = tokens[left,mask[left]].astype('f')@tokens[right,mask[right]].astype('f').T
            actual = out[starts[left]:starts[left+1],right].astype(float)/127.5-1
            error = float(np.max(np.abs(full.max(axis=1)-actual)))
            assert error < .005, (side,error)
            checks.append(dict(side=side,query=ids[left],reference=ids[right],max_error=error))
        del out
        os.replace(tmp,name)
        pd.DataFrame(dict(image_id=ids,start=starts[:-1],end=starts[1:])).to_csv(DEST/f'{side}_tokens.csv',index=False)
        print(side,len(ids),len(q),'tokens',flush=True)
    pd.DataFrame(checks).to_csv(DEST/'quantization_check.csv',index=False)


if __name__ == '__main__':
    main()
