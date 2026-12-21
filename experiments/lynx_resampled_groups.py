"""Recluster perturbed sets of photos and record which lynx pairs remain separated."""
import numpy as np
import pandas as pd
from sklearn.cluster import HDBSCAN, MiniBatchKMeans
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

from experiments.graphs import META, OUT
from experiments.lynx_conflicting_gallery import panels
from experiments.lynx_registered_fur import parents

DEST = OUT/'120_lynx_resampled_groups'
ENCODERS = ('miew','lora_texture')


def cases():
    return {'cal':parents()['cal'],**panels()}


def image_banks():
    with np.load(OUT/'64_lynx_patch_geometry/regions.npz') as data:
        ids = pd.Index(data['image_id'])
        local = data['vectors'].astype(np.float32)
        mask = data['valid'].astype(bool)
    train = pd.read_csv(OUT/'87_lynx_merge_compatibility/train_parent.csv').image_id
    fit = ids.get_indexer(train)
    assert fit.min()>=0 and META.identity.loc[train].nunique()==15
    dictionary = MiniBatchKMeans(32,n_init=3,random_state=120,batch_size=2048).fit(local[fit][mask[fit]])
    vlad = np.zeros((len(ids),32,local.shape[-1]),np.float32)
    for i in np.flatnonzero(mask.any(axis=1)):
        tokens = local[i,mask[i]]
        words = dictionary.predict(tokens)
        np.add.at(vlad[i],words,tokens-dictionary.cluster_centers_[words])
    vlad = normalize(normalize(vlad.reshape(-1,local.shape[-1])).reshape(len(ids),-1))
    texture = vlad@vlad.T
    banks = []
    for path,col in [(OUT/'62_reference_gallery/lynx/miew.npz','vectors'),(OUT/'60_species_lora/lynx/vectors.npz','adapted')]:
        with np.load(path) as data:
            pos = pd.Index(data['image_id']).get_indexer(ids)
            assert min(pos)>=0
            features = normalize(data[col][pos])
            banks.append(features@features.T)
    valid = mask.any(axis=1)
    banks[1] = np.where(valid[:,None]&valid,.75*banks[1]+.25*texture,banks[1])
    np.savez_compressed(DEST/'dictionary.npz',centers=dictionary.cluster_centers_,fit_ids=train.to_numpy(),
                        ids=ids.to_numpy(),valid_tokens=mask.sum(axis=1))
    return ids,banks


def context_splits(keys,refs,rng):
    v = META.orientation.fillna('unknown')
    assert keys.intersection(refs).empty
    for round_id in range(2):
        fold = np.empty(len(keys),int)
        for side in sorted(v.loc[keys].unique()):
            where = np.flatnonzero(v.loc[keys].eq(side))
            for f,group in enumerate(np.array_split(rng.permutation(where),5)):
                fold[group] = f
        for f in range(5):
            held = keys[fold!=f]
            take = []
            for side,n in v.loc[keys[fold==f]].value_counts().items():
                pool = refs[v.loc[refs].eq(side)]
                assert len(pool)>=n
                take.extend(rng.choice(pool,int(n),replace=False))
            combined = pd.Index(np.concatenate([held,take]))
            assert combined.is_unique and len(combined)==len(keys)
            assert v.loc[combined].value_counts().to_dict()==v.loc[keys].value_counts().to_dict()
            yield round_id*5+f,held,combined


def cluster(sim,min_size):
    raw = sim.copy()
    np.fill_diagonal(raw,-np.inf)
    k = min(20,len(raw)-1)
    idx = np.argsort(-raw,axis=1,kind='stable')[:,:k]
    neighbors = np.zeros_like(raw)
    np.put_along_axis(neighbors,idx,1.,axis=1)
    overlap = neighbors@neighbors.T/k
    dist = 1.-np.clip(.75*sim+.25*overlap,-1.,1.)
    dist = .5*(dist+dist.T)
    np.fill_diagonal(dist,0.)
    return HDBSCAN(min_cluster_size=min_size,min_samples=2,metric='precomputed',
                   cluster_selection_method='eom',copy=True).fit_predict(dist)


def main():
    ids,banks = image_banks()
    data = cases()
    training = ids[META.split.loc[ids].eq('train')]
    rows = []
    for i,(role,base) in enumerate(data.items()):
        keys = base.index
        if role in ('mixed','unseen','familiar'):
            exclude = data['mixed'].index
        elif role in ('panel_a','panel_b'):
            exclude = data['panel_a'].index.union(data['panel_b'].index)
        elif role in ('holdout','extra'):
            exclude = data['holdout'].index.union(data['extra'].index)
        else:
            exclude = keys
        refs = training.difference(exclude)
        experiments = []
        for rep,held,combined in context_splits(keys,refs,np.random.default_rng(12000+i)):
            pos = ids.get_indexer(combined)
            assert pos.min()>=0
            frame = pd.DataFrame({'image_id':combined,'original':combined.isin(held),'rep':rep})
            for name,bank in zip(ENCODERS,banks,strict=True):
                pred = cluster(bank[np.ix_(pos,pos)],6 if rep<5 else 12)
                frame[name] = pred
                rows.append(dict(role=role,rep=rep,encoder=name,original_images=len(held),reference_images=len(combined)-len(held),
                                 assigned_original=int((pred[:len(held)]>=0).sum()),groups=len(set(pred)-{-1})))
            experiments.append(frame)
        pd.concat(experiments).to_csv(DEST/f'{role}_resamples.csv.gz',index=False)
        print('Reclustered',role,len(keys),flush=True)
    pd.DataFrame(rows).to_csv(DEST/'coverage.csv',index=False)


if __name__=='__main__':
    with threadpool_limits(limits=2,user_api='blas'):
        main()
