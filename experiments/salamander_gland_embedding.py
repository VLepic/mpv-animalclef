"""Learn a compact parotoid texture representation on real and deformed training crops."""
import cv2
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from experiments.graphs import OUT
from experiments.salamander_gland_texture import signal
from experiments.salamander_masked_miew import DEST as BODY

DEST = OUT/'139_salamander_gland_embedding'


class Descriptor(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        channels = 3
        for width in [24,48,64]:
            layers.extend([nn.Conv2d(channels,width,3,padding=1,bias=False),nn.GroupNorm(8,width),nn.SiLU(),
                           nn.Conv2d(width,width,3,stride=2,padding=1,bias=False),nn.GroupNorm(8,width),nn.SiLU()])
            channels = width
        self.convs = nn.Sequential(*layers)
        self.linear = nn.Linear(64*3*7,128)
    def forward(self,x):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            h = self.convs(x)
            h = F.adaptive_avg_pool2d(h,(3,7)).flatten(1)
            h = self.linear(h)
        return F.normalize(h.float())


def augment(x):
    n,c,h,w = x.shape
    mat = torch.eye(2,3,device='cuda').repeat(n,1,1)
    mat[:,:,:2] += torch.randn(n,2,2,device='cuda')*.08
    mat[:,0,2] = torch.randn(n,device='cuda')*.05
    mat[:,1,2] = torch.randn(n,device='cuda')*.09
    grid = F.affine_grid(mat,x.shape,align_corners=False)
    disp = F.interpolate(torch.randn(n,2,4,6,device='cuda'),size=(h,w),mode='bicubic',align_corners=False)*.026
    y = F.grid_sample(x,grid+disp.permute(0,2,3,1),align_corners=False)
    y[:,:2] *= torch.rand((n,2,1,1),device='cuda')*.6+.7
    y[:,:2] += torch.randn_like(y[:,:2])*.06*y[:,2:3]
    return y


def loss(a,b):
    s = a@b.T/.09
    target = torch.arange(len(a),device='cuda')
    return .5*(F.cross_entropy(s,target)+F.cross_entropy(s.T,target))


@torch.inference_mode()
def encode(net,x):
    return torch.cat([net(v) for v in x.split(64)]).cpu().numpy()


def main():
    cv2.setNumThreads(1)
    with np.load(OUT/'102_salamander_gland_texture/tiles.npz') as data:
        ids = pd.Index(data['image_id'])
        valid = (data['mask']>0).sum((1,2))>=200
        images = []
        for g,m in zip(data['gray'],data['mask'],strict=True):
            f = signal(g,m)[24:88,8:104]
            images.append(np.stack((f[...,0],f[...,3],f[...,4])))
    x = torch.tensor(np.stack(images),device='cuda')
    folds = pd.read_csv(BODY/'folds.csv').set_index('image_id')
    vectors,report = {},[]
    for name in ('new0','new1'):
        torch.manual_seed(139)
        rng = np.random.default_rng(139)
        fit = folds[folds.panel.eq(name)&folds.part.eq('fit')&folds.index.isin(ids[valid])]
        pos = ids.get_indexer(fit.index)
        groups = [g for _,g in fit.groupby('identity') if {'right','top'}.issubset(set(g.orientation))]
        sources = [[ids.get_indexer(g.index[g.orientation.eq(k)]) for k in ('top','right')] for g in groups]
        net = Descriptor().cuda()
        opt = torch.optim.AdamW(net.parameters(),lr=.0008,weight_decay=.001)
        for step in range(260):
            photos = rng.choice(pos,32,replace=False)
            a,b = net(augment(x[photos])),net(augment(x[photos]))
            synthetic = loss(a,b)
            objective = synthetic
            real = None
            if step>=160:
                selected = rng.choice(len(sources),20,replace=False)
                left,right = zip(*[(rng.choice(sources[i][0]),rng.choice(sources[i][1])) for i in selected],strict=True)
                real = loss(net(augment(x[list(left)])),net(augment(x[list(right)])))
                objective = .35*synthetic+.65*real
            opt.zero_grad(set_to_none=True)
            objective.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),3.)
            opt.step()
            report.append(dict(fold=name,step=step+1,synthetic=float(synthetic.detach()),paired=None if real is None else float(real.detach())))
            if step in (159,259):
                tag = ('synthetic_' if step==159 else 'paired_')+name
                vectors[tag] = encode(net,x)
                torch.save(net.state_dict(),DEST/f'{tag}.pt')
                print(name,step+1,flush=True)
    pd.DataFrame(report).to_csv(DEST/'training.csv',index=False)
    np.savez(DEST/'vectors.npz',ids=ids,valid=valid,**vectors)


if __name__=='__main__':
    torch.set_num_threads(2)
    main()
