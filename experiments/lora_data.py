"""Cache the frozen prefix of the pinned MegaDescriptor for matched LoRA experiments."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import timm
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import functional as TF, InterpolationMode
from baseline.features import FeatureConfig
from experiments.graphs import META, ROOT, NAMES

OUT=ROOT/'experiments/60_species_lora'
CACHE=Path('/tmp/animalclef60-prefix')
SPECIES={**NAMES,'lizard':'TexasHornedLizards'}
CONFIG=FeatureConfig()
SEED=608
MODEL_ROOT=Path('/config/home/.cache/huggingface/hub/models--BVRA--MegaDescriptor-L-384/snapshots')/CONFIG.revision


def backbone():
    model=timm.create_model('local-dir:'+str(MODEL_ROOT),pretrained=True,num_classes=0)
    return model.eval().requires_grad_(False).cuda()


def frame(kind):
    rows=META.loc[META.dataset.eq(SPECIES[kind])].copy()
    if kind=='lizard':
        folder=ROOT/'outputs/lizard_local/crops/center'
    elif kind=='salamander':
        folder=ROOT/'outputs/salamander_ablation/processed/c2f9213b56caba0e/rgb'
    else:
        root=ROOT/'outputs/animal_sam_ablation'/SPECIES[kind]
        folder=Path(json.loads((root/'segmentation_manifest.json').read_text())['root'])/'rgb'
    rows['crop']=[folder/f'{i}.png' for i in rows.index]
    if kind=='lizard':
        perm=np.random.default_rng(SEED).permutation(len(rows))
        rows['role']='instance_test'
        rows.loc[rows.index[perm[int(.7*len(rows)):int(.85*len(rows))]],'role']='instance_check'
        rows.loc[rows.index[perm[:int(.7*len(rows))]],'role']='instance_fit'
    return rows


class Inputs(Dataset):
    def __init__(self,rows,view):
        self.items=list(zip(rows.index,rows.crop,strict=True))
        self.view=view
    def __len__(self):return len(self.items)
    def __getitem__(self,idx):
        identifier,path=self.items[idx]
        if path.suffix=='.npz':
            with np.load(path) as crop:
                im=Image.fromarray(crop['color']).resize((384,384),Image.Resampling.BILINEAR)
        else:
            with Image.open(path) as source:
                im=source.convert('RGB').resize((384,384),Image.Resampling.BILINEAR)
        if self.view:
            rng=np.random.default_rng([SEED,int(identifier),self.view])
            im=TF.affine(im,float(rng.uniform(-15,15)),[int(v) for v in rng.integers(-17,18,2)],
                         float(rng.uniform(.85,1.12)),[0.,0.],InterpolationMode.BILINEAR)
            if rng.random()<.5:im=TF.hflip(im)
            im=TF.adjust_brightness(im,float(rng.uniform(.75,1.25)))
            im=TF.adjust_contrast(im,float(rng.uniform(.8,1.2)))
        return TF.pil_to_tensor(im)


@torch.inference_mode()
def prepare(kind,model,*,rows=None,target=None,folder=None):
    rows=frame(kind) if rows is None else rows
    target=OUT/kind if target is None else target
    target.mkdir(exist_ok=True,parents=True)
    folder=CACHE/kind if folder is None else folder
    folder.mkdir(exist_ok=True,parents=True)
    for view in range(2 if kind!='lizard' else 3):
        part=rows if view==0 or kind=='lizard' else rows.loc[rows.role.eq('gallery')]
        path=folder/f'view{view}.npy'
        idxpath=folder/f'ids{view}.npy'
        if path.exists() and idxpath.exists():
            assert np.array_equal(np.load(idxpath),part.index)
            continue
        loader=DataLoader(Inputs(part,view),batch_size=16,num_workers=6,pin_memory=True)
        tmp=path.with_suffix('.partial.npy')
        array=None
        i=0
        for raw in loader:
            images=raw.cuda(non_blocking=True).float().div_(127.5).sub_(1)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                x=model.patch_embed(images)
                for stage in model.layers[:-1]:
                    x=stage(x)
                x=model.layers[-1].downsample(x)
                if i==0:
                    direct=model(images[:1])
                    split=model.forward_head(model.norm(model.layers[-1].blocks(x[:1])))
                    assert torch.cosine_similarity(direct.float(),split.float()).min()>.999
            values=x.half().cpu().numpy()
            if array is None:array=np.lib.format.open_memmap(tmp,mode='w+',dtype='float16',shape=(len(part),*values.shape[1:]))
            array[i:i+len(raw)]=values
            i+=len(raw)
            if i%1024==0:print(kind,'view',view,i,'/',len(part),flush=True)
        assert i==len(part)
        array.flush()
        del array
        np.save(idxpath,part.index.to_numpy())
        tmp.replace(path)
        print(kind,'view',view,'done',i,flush=True)


if __name__=='__main__':
    import sys
    torch.set_num_threads(3)
    model=backbone()
    for kind in sys.argv[1:] or ('lynx','salamander','lizard','turtle'):
        prepare(kind,model)
