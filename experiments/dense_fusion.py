"""Add appearance and residual patch histograms from frozen DINOv3 to experiment 56."""
from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.preprocessing import normalize

from experiments import graphs
from experiments.dense import CACHE
from experiments.fusion import fit_run, save


@lru_cache(maxsize=2)
def vectors(kind):
    with np.load(CACHE/f'{kind}_descriptors.npz') as data:
        ids=data['image_id']
        is_gallery = graphs.META.loc[ids,'role'].eq('gallery').to_numpy()
        embeddings={}
        for name in ('cls','mean'):
            x=data[name].astype(np.float32)
            x-=x[is_gallery].mean(axis=(0,1))
            for v in range(2):
                embeddings[f'{name}{v}']=normalize(x[:,v])
            if kind=='lynx':
                embeddings[name]=normalize(embeddings.pop(name+'0')+embeddings.pop(name+'1'))
        patches=data['patch'].astype(np.float32)
        mask=data['mask']
    train=patches[is_gallery][mask[is_gallery]]
    rng=np.random.default_rng(57)
    sampled=train[rng.choice(len(train),min(len(train),60000),replace=False)]
    bias=sampled.mean(axis=0)
    kmeans=MiniBatchKMeans(n_clusters=32,n_init=3,random_state=57,batch_size=2048)
    kmeans.fit(normalize(sampled-bias))
    for v in range(2):
        desc=np.zeros((len(ids),32,128),np.float32)
        for i in range(len(ids)):
            p=normalize(patches[i,v,mask[i,v]]-bias) if mask[i,v].any() else None
            if p is None:continue
            groups=kmeans.predict(p)
            np.add.at(desc[i],groups,p-kmeans.cluster_centers_[groups])
        desc=normalize(desc.reshape(-1,128)).reshape(len(ids),-1)
        embeddings['vlad'+str(v)]=normalize(np.sign(desc)*np.sqrt(abs(desc)))
    if kind=='lynx':
        embeddings['vlad']=normalize(embeddings.pop('vlad0')+embeddings.pop('vlad1'))
    return pd.Index(ids),embeddings


def extension(kind,ids):
    index,embeddings=vectors(kind)
    pos=index.get_indexer(ids)
    assert (pos>=0).all()
    return {f'dinov3_{name}':x[pos]@x[pos].T for name,x in embeddings.items()}


if __name__=='__main__':
    import sys
    for kind in sys.argv[1:] or ('lynx','salamander'):
        save(CACHE,kind,fit_run(kind,extension))
