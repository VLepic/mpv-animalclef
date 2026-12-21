"""Identity-disjoint calibration of visual neighbourhood graphs on the archived holdouts."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import normalize

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'experiments'
EMB=ROOT/'experiments/results/08_hsu_full/embeddings'
BASE=ROOT/'outputs/baseline/cache/8bb81e21d7dd781741f8'
META=pd.read_csv(ROOT/'outputs/baseline/split_manifest.csv').set_index('image_id')
NAMES={'lynx':'LynxID2025','turtle':'SeaTurtleID2022','salamander':'SalamanderID2025'}


def archives(species,model):
    bank={}
    paths=[EMB/species/f'{s}_{model}.npz' for s in ('gallery','holdout')]
    paths += [OUT/'embeddings'/species/f'cal_{model}.npz']
    if species=='LynxID2025':
        paths.append(ROOT/'experiments/lynx_pair_verifier/embeddings'/species/f'tuning_{model}.npz')
    if species=='SalamanderID2025' and model=='miew_ft':
        paths.append(ROOT/'experiments/salamander_unordered/embeddings'/species/'extra_miew_ft.npz')
    for p in paths:
        if p.exists():
            with np.load(p) as x:
                bank.update(zip(x['image_ids'].astype(int),x['vectors'],strict=True))
    return bank


def read(kind):
    species=NAMES[kind]
    with np.load(EMB/species/'holdout_miew_ft.npz') as x:
        ev=x['image_ids'].astype(int)
    local=META[(META.dataset==species)&(META.split=='train')]
    gal=local.index[local.role.eq('gallery')].to_numpy()
    cal=local.index[local.role.eq('tuning')&~local.identity.isin(local.loc[ev].identity)].to_numpy()
    assert set(local.loc[cal].identity).isdisjoint(local.loc[ev].identity)
    mega_rows=pd.read_csv(BASE/'rows.csv').set_index('image_id')
    mega=np.load(BASE/'embeddings.npy',mmap_mode='r')
    banks=[dict(zip(local.index,mega[mega_rows.index.get_indexer(local.index)],strict=True))]
    for model in ['miew_ft','dino']:
        bank=archives(species,model)
        if all(i in bank for i in np.r_[cal,ev,gal]):
            banks.append(bank)
        elif model=='miew_ft':
            raise RuntimeError(f'Missing calibration embeddings for {kind}')
    return ev,cal,gal,banks


def neighbourhood(x,k):
    n=len(x)
    neighbors=np.argsort(-x,axis=1,kind='stable')[:,:k]
    values=np.take_along_axis(x,neighbors,axis=1)
    w=np.zeros((n,n),dtype=np.float32)
    np.put_along_axis(w,neighbors,np.exp((values-values[:,:1])*12),axis=1)
    return normalize(w,norm='l1')


def features(ids,gal,banks,dates):
    ys=META.loc[gal,'identity'].to_numpy()
    order=np.argsort(ys,kind='stable')
    starts=np.r_[0,np.flatnonzero(ys[order][1:]!=ys[order][:-1])+1]
    frame=META.loc[ids]
    a,b=np.triu_indices(len(ids),1)
    out=[]
    def add(x):out.append(np.asarray(x,np.float32))
    for bank in banks:
        q=normalize(np.stack([bank[i] for i in ids]))
        g=normalize(np.stack([bank[i] for i in gal]))
        sim=np.clip(q@q.T,-1,1); np.fill_diagonal(sim,-1)
        add(sim[a,b])
        top=np.sort(sim,axis=1)[:,-5]
        add(sim[a,b]-(top[a]+top[b])/2)
        w=neighbourhood(sim,min(8,len(sim)-1))
        context=normalize(q+0.9*w@q)
        add((context@context.T)[a,b])
        shared=normalize(w)@normalize(w).T
        add(shared[a,b])
        gallery=np.maximum.reduceat((q@g.T)[:,order],starts,axis=1)
        belief=np.exp(17*(gallery-gallery.max(axis=1,keepdims=True)))
        add((normalize(belief)@normalize(belief).T)[a,b])
        nearest=gallery.argmax(axis=1)
        add(np.minimum(gallery[a,nearest[b]],gallery[b,nearest[a]]))
        add((nearest[a]==nearest[b]).astype(float))
    views=frame.orientation.fillna('unknown').to_numpy()
    add(views[a]==views[b]);add((views[a]=='unknown')|(views[b]=='unknown'))
    if dates:
        day=frame.date.fillna('').to_numpy()
        add((day[a]!='')&(day[a]==day[b]))
    return np.stack(out,axis=-1),a,b


def episodes(cal,kind):
    # Assign whole identities to folds, balancing image count as well as fold size.
    y=META.loc[cal].identity
    groups=[[] for _ in range(3)]
    sizes=np.zeros(3,int)
    for name,n in y.value_counts().items():
        fold=sizes.argmin();groups[fold].append(name);sizes[fold]+=n
    data=[]
    for f,group in enumerate(groups):
        perm=np.random.default_rng(20260+f).permutation(group)
        episode=[];n=0
        for name in perm:
            imgs=y.index[y==name].tolist()
            if n>210 and n+len(imgs)>440:
                data.append((f,np.array(episode)));episode=[];n=0
            episode.extend(imgs);n+=len(imgs)
        if episode:data.append((f,np.array(episode)))
    return data


def fit(x,y):
    # Reweight negatives for stable small-sample training and discriminative precision.
    model=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,min_samples_leaf=40,l2_regularization=4,early_stopping=False,random_state=57)
    return model.fit(x,y,sample_weight=np.where(y,1.,min(1.,6*y.mean())))


def tree_scores(probs,n,a,b,method):
    v=np.zeros((n,n),np.float64);v[a,b]=v[b,a]=1-probs
    return linkage(squareform(v,checks=False),method=method)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('kind',choices=NAMES)
    parser.add_argument('--date',action='store_true')
    args=parser.parse_args()
    species=NAMES[args.kind];folder=OUT/(args.kind+('_date' if args.date else '_image'))
    folder.mkdir(exist_ok=True)
    ev,cal,gal,banks=read(args.kind)
    samples=[];sweep=[]
    for fold,ids in episodes(cal,args.kind):
        x,a,b=features(ids,gal,banks,args.date)
        y=META.loc[ids].identity.to_numpy()
        samples.append((fold,ids,x,a,b,y))
    for fold in range(3):
        others=[s for s in samples if s[0]!=fold]
        model=fit(np.concatenate([s[2] for s in others]),np.concatenate([s[5][s[3]]==s[5][s[4]] for s in others]))
        for f,ids,x,a,b,y in samples:
            if f!=fold:continue
            prob=model.predict_proba(x)[:,1]
            for method in ('average','single','complete'):
                tree=tree_scores(prob,len(ids),a,b,method)
                for threshold in np.linspace(.05,.95,37):
                    pred=fcluster(tree,1-threshold,criterion='distance')
                    sweep.append(dict(fold=f,method=method,threshold=threshold,ari=adjusted_rand_score(y,pred)))
    table=pd.DataFrame(sweep)
    table.to_csv(folder/'calibration.csv',index=False)
    scores=table.groupby(['method','threshold']).ari.mean()
    method,cut=scores.idxmax()
    model=fit(np.concatenate([s[2] for s in samples]),np.concatenate([s[5][s[3]]==s[5][s[4]] for s in samples]))
    x,a,b=features(ev,gal,banks,args.date)
    probs=model.predict_proba(x)[:,1]
    pred=fcluster(tree_scores(probs,len(ev),a,b,method),1-cut,criterion='distance')
    pd.DataFrame({'image_id':ev,'cluster':pred}).to_csv(folder/'holdout.csv',index=False)
    res={'species':species,'holdout':len(ev),'calibration':len(cal),'gallery':len(gal),'encoders':len(banks),'method':method,'cut':float(cut),'cal_ari':scores.max(),'holdout_ari':adjusted_rand_score(META.loc[ev].identity,pred)}
    (folder/'metrics.json').write_text(json.dumps(res,indent=2)+'\n')
    print(res,flush=True)
if __name__=='__main__':
    main()
