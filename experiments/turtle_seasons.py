"""Fit on early years and validate turtle grouping on two later two-year windows."""
import json

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage,fcluster
from scipy.spatial.distance import squareform
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import adjusted_rand_score, average_precision_score
from sklearn.preprocessing import normalize

from experiments import graphs
from experiments.season_features import DEST,SPECIES
from experiments.shared_reference import union_once
from experiments.pattern_clusters import audit

PARENT=graphs.OUT/'63_salamander_pattern/autonomous.csv'


def load():
    rows=graphs.META[graphs.META.dataset.eq(SPECIES)].copy()
    rows['year']=pd.to_datetime(rows.date).dt.year
    vec=[]
    idx=pd.read_csv(graphs.BASE/'rows.csv').set_index('image_id').index
    pos=idx.get_indexer(rows.index)
    assert (pos>=0).all()
    vec.append(normalize(np.load(graphs.BASE/'embeddings.npy',mmap_mode='r')[pos]))
    for path,col,key in [(graphs.OUT/'60_species_lora/turtle/vectors.npz','frozen','image_id'),
                         (DEST/'dino.npz','vectors','image_id'),
                         (DEST/'embeddings'/SPECIES/'all_miew.npz','vectors','image_ids')]:
        with np.load(path) as data:
            pos=pd.Index(data[key].astype(int)).get_indexer(rows.index)
            assert (pos>=0).all()
            vec.append(normalize(data[col][pos]))
    return rows,vec


def sample(rows,lo,hi,profile,seed):
    rng=np.random.default_rng(seed)
    subset=rows[rows.year.between(lo,hi)]
    by_day=[g.index.to_numpy() for _,g in subset.groupby('date')]
    sizes=np.array([len(g) for g in by_day])
    p=np.sqrt(sizes); p=p/p.sum()
    selected=rng.choice(len(sizes),min(len(profile),len(sizes)),replace=False,p=p)
    while sizes[selected].sum()<500:
        rest=np.setdiff1d(np.arange(len(sizes)),selected)
        selected=np.r_[selected,rng.choice(rest)]
    # Match the empirical profile approximately when there are fewer available days.
    preference=np.sort(rng.choice(profile,len(selected),replace=len(selected)>len(profile)))
    selected=selected[np.argsort(sizes[selected],kind='stable')]
    take=np.ones(len(selected),int)
    for _ in range(500-len(take)):
        weights=preference*(take<sizes[selected])
        take[rng.choice(len(take),p=weights/weights.sum())]+=1
    photos=np.concatenate([rng.choice(by_day[d],n,replace=False) for d,n in zip(selected,take,strict=True)])
    return pd.Index(rng.permutation(photos),name='image_id')


def features(rows,vectors,ids):
    ix=rows.index.get_indexer(ids)
    dates=rows.loc[ids].date.to_numpy(dtype='datetime64[D]')
    gap=np.abs((dates[:,None]-dates[None,:]).astype(int))
    today=gap==0
    a,b=np.triu_indices(len(ix),1)
    image=[]
    calendar=[today[a,b],np.log1p(gap[a,b])]
    raw=np.zeros((len(ix),len(ix)),dtype='f')
    for bank in vectors:
        v=bank[ix]
        sim=v@v.T
        raw+=sim/len(vectors)
        s=sim.copy()
        np.fill_diagonal(s,-2.)
        near=np.partition(s,-5,axis=1)[:,-5]
        image.extend((s[a,b],s[a,b]-np.maximum(near[a],near[b])))
        for mask,cols in [(None,image),(today,calendar)]:
            eligible=np.where(mask,s,-2.) if mask is not None else s
            best=np.argpartition(eligible,-2,axis=1)[:,-2:]
            cos=np.take_along_axis(eligible,best,axis=1)
            w=np.exp(8*(cos-cos.max(axis=1,keepdims=True)))*(cos>0)
            w/=np.maximum(1.e-6,w.sum(axis=1,keepdims=True))
            context=normalize(v+.8*(w[:,:,None]*v[best]).sum(axis=1))
            cols.append((context@context.T)[a,b])
        other=np.where(~today,s,-2)
        rival=other.max(axis=1)
        calendar.append(s[a,b]-(rival[a]+rival[b])/2)
    direct=np.column_stack(image).astype('f')
    full=np.column_stack([direct,*calendar]).astype('f')
    return raw,direct,full


def sim_matrix(prob,n):
    a,b=np.triu_indices(n,1)
    m=np.eye(n,dtype='f')
    m[a,b]=m[b,a]=prob
    return m


def tree(s):
    return linkage(squareform(np.clip(1.-s,0.,2.),checks=False),method='average')


def labels(t,cut):
    return fcluster(t,1-cut,criterion='distance')


def split_groups(base,sim,cut):
    pred=base.to_numpy(dtype=object).copy()
    for name,members in base.groupby(base,sort=False).indices.items():
        if 2<=len(members)<=12:
            pieces=labels(tree(sim[np.ix_(members,members)]),cut)
            if len(set(pieces))>1:
                pred[members]=[f'{name}_season_{k}' for k in pieces]
    return pred


def paired(base,pred,y):
    r=audit(base.to_numpy(),np.asarray(pred),y)
    if y is not None:
        r['delta']=r['ari']-adjusted_rand_score(y,base)
    return r


def pair_count(pred):
    n=pd.Series(pred).value_counts()
    return int((n*(n-1)//2).sum())


def fit_models(rows,vectors,episodes):
    train_image=[];train_time=[];ys=[]
    for ids in episodes:
        _,image,calendar=features(rows,vectors,ids)
        y=rows.loc[ids].identity.to_numpy()
        i,j=np.triu_indices(len(ids),1)
        ys.append(y[i]==y[j]);train_image.append(image);train_time.append(calendar)
    y=np.concatenate(ys)
    models=[]
    for xs in (train_image,train_time):
        classifier=HistGradientBoostingClassifier(max_iter=70,max_leaf_nodes=12,min_samples_leaf=55,
                        l2_regularization=7,early_stopping=False,random_state=71)
        classifier.fit(np.concatenate(xs),y,sample_weight=np.where(y,1.,min(1.,10*y.mean())))
        models.append(classifier)
    return models


def main():
    rows,vectors=load()
    test=rows.index[rows.split.eq('test')]
    profile=rows.loc[test].groupby('date').size().to_numpy()
    eras={'fit':(2010,2016),'tune':(2017,2018),'2019_20':(2019,2020),'2021_22':(2021,2022)}
    panels={k:[sample(rows,*bounds,profile,71_000+100*j+s) for s in range(4)]
            for j,(k,bounds) in enumerate(eras.items())}
    panels['test']=[test]
    data={}
    models=fit_models(rows,vectors,panels['fit'])
    for era,sets in panels.items():
        if era=='fit':
            continue
        for seed,ids in enumerate(sets):
            raw,im,cal=features(rows,vectors,ids)
            sims={'raw':raw, 'image':sim_matrix(models[0].predict_proba(im)[:,1],len(ids)),
                  'calendar':sim_matrix(models[1].predict_proba(cal)[:,1],len(ids))}
            data[era,seed]=(ids,sims,{k:tree(m) for k,m in sims.items()})
    trials=[]
    for (era,seed),(ids,sims,trees) in data.items():
        if era!='tune': continue
        truth=rows.loc[ids].identity
        for model,t in trees.items():
            grid=np.arange(.15,.96,.025) if model=='raw' else np.arange(.05,.99,.025)
            for cut in grid:
                trials.append((seed,model,cut,adjusted_rand_score(truth,labels(t,cut))))
    trials=pd.DataFrame(trials,columns=['seed','model','cut','ari'])
    trials.to_csv(DEST/'tuning.csv',index=False)
    chosen={}
    for name,g in trials.groupby('model'):
        values=g.groupby('cut').ari.mean()
        chosen[name]=float(values[values>=values.max()-.001].index.max())
    parent=pd.read_csv(PARENT).set_index('image_id').cluster.loc[test]
    cuts={}
    change_trials=[]
    for name in ('image','calendar'):
        for stage,grid in [('merge',[.80,.90,.95,.975,.99,.995,1.01]),('split',[0.,.005,.01,.025,.05,.10,.20])]:
            candidates=[]
            for cut in grid:
                gains=[]; good=total=0
                for (era,_),(ids,sims,trees) in data.items():
                    if era!='tune':continue
                    truth=rows.loc[ids].identity.to_numpy()
                    for anchor in ('raw','image'):
                        base=pd.Series(labels(trees[anchor],chosen[anchor]).astype(str),index=ids)
                        p=union_once(base,sims[name],cut) if stage=='merge' else split_groups(base,sims[name],cut)
                        r=paired(base,p,truth)
                        gains.append(r['delta']); good+=r['correct_added']+r['wrong_removed'];total+=r['added']+r['removed']
                precision=good/max(1,total)
                gain=float(np.mean(gains))
                change_trials.append((name,stage,cut,gain,total,precision))
                if total and precision>=.90 and gain>0:
                    candidates.append((gain,cut))
            cuts[name,stage]=max(candidates)[1] if candidates else (1.01 if stage=='merge' else 0.)
    settings={'years':eras,'full':chosen,'corrections':{f'{k}_{s}':v for (k,s),v in cuts.items()}}
    (DEST/'settings.json').write_text(json.dumps(settings,indent=2)+'\n')
    pd.DataFrame(change_trials,columns=['model','stage','cut','mean_delta','edits','precision']).to_csv(DEST/'tuning_corrections.csv',index=False)
    res=[]
    for (era,seed),(ids,sims,trees) in data.items():
        truth=rows.loc[ids].identity.to_numpy() if era!='test' else None
        full={k:pd.Series(labels(t,chosen[k]).astype(str),index=ids) for k,t in trees.items()}
        bases={'raw':full['raw'],'image':full['image']}
        if era=='test':bases['parent']=parent
        date=rows.loc[ids].date.to_numpy()
        a,b=np.triu_indices(len(ids),1)
        day=date[a]==date[b]
        for anchor,base in bases.items():
            for name in ('image','calendar'):
                proposals=dict(full=full[name].to_numpy(),merge=union_once(base,sims[name],cuts[name,'merge']),
                               split=split_groups(base,sims[name],cuts[name,'split']))
                for stage,p in proposals.items():
                    stats=paired(base,p,truth)
                    if truth is not None and stage=='full':
                        equal=truth[a]==truth[b]
                        stats['same_day_ap']=average_precision_score(equal[day],sims[name][a[day],b[day]])
                        stats['other_day_ap']=average_precision_score(equal[~day],sims[name][a[~day],b[~day]])
                    res.append(dict(era=era,seed=seed,anchor=anchor,model=name,stage=stage,days=len(set(date)),
                                    pairs=pair_count(p),base_pairs=pair_count(base),**stats))
                    if era=='test' and anchor=='parent':
                        pd.DataFrame({'before':base,'after':p}).to_csv(DEST/f'test_{name}_{stage}.csv',index_label='image_id')
        pd.DataFrame({'image_id':ids,'date':date}).to_csv(DEST/f'{era}_{seed}_photos.csv',index=False)
    result=pd.DataFrame(res)
    result.to_csv(DEST/'evaluation.csv',index=False)
    scored=result[result.era.isin(['2019_20','2021_22'])]
    summary=scored.groupby(['era','anchor','model','stage']).agg(delta=('delta','mean'),min_delta=('delta','min'),ari=('ari','mean'),
                    correct=('correct_added','sum'),wrong_removed=('wrong_removed','sum'),added=('added','sum'),removed=('removed','sum')).reset_index()
    summary.to_csv(DEST/'summary.csv',index=False)
    print(summary.query("anchor=='image' and model=='calendar'").to_string(index=False),flush=True)
    print(result.query("era=='test' and anchor=='parent'")[['model','stage','pairs','added','removed']].to_string(index=False),flush=True)


if __name__=='__main__':
    main()
