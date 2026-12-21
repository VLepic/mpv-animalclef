"""Complete the frozen visual feature tables for identity-disjoint calibration episodes."""
import numpy as np
import pandas as pd
import torch

from experiments.hsu_reproduction.data import ROOT, OUTPUT, LYNX, TURTLE, SALAMANDER, splits
from experiments.hsu_reproduction.features import load_global, embed

DEST = ROOT / "experiments"
def main():
    torch.set_num_threads(2)
    meta,_,split=splits()
    for species in (TURTLE,LYNX,SALAMANDER):
        ev=split[species]["holdout"]
        outside=meta[meta.dataset.eq(species)&meta.split.eq("train")&~meta.identity.isin(ev.identity)]
        for name,size in [("miew_ft",512),("dino",518)]:
            gallery=split[species]["gallery"]
            selected=outside[~outside.image_id.isin(gallery.image_id)].reset_index(drop=True)
            dest=DEST/"embeddings"/species/f"cal_{name}.npz"
            if dest.exists():
                with np.load(dest) as x:
                    assert x["image_ids"].tolist()==selected.image_id.tolist()
                continue
            print(species,name,len(selected),flush=True)
            model=load_global("miew" if name=="miew_ft" else "dino")
            if name=="miew_ft":
                model.load_state_dict(torch.load(OUTPUT/"weights"/f"{species}.pt",weights_only=True),strict=False)
            embed(name,model.cuda().eval(),selected,species,"cal",size,destination=DEST)
            del model
if __name__=="__main__":
    main()
