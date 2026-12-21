"""Fit clustering thresholds on tuning; compare both encoders on paired holdouts."""
import json
import sys
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage,fcluster
from scipy.spatial.distance import squareform
from sklearn.metrics import adjusted_rand_score, average_precision_score
from sklearn.preprocessing import normalize
from baseline.features import write_json
from experiments.competition_graph import BASELINE, export
from experiments.lora_data import OUT, ROOT, SPECIES, SEED, frame
from experiments.lora_train import validation_ids, positions


def cluster(matrix,cut):
    if len(matrix)==1:return np.ones(1,int)
    tree=linkage(squareform(np.clip(1.-matrix,0,2),checks=False),method='average')
    return fcluster(tree,1.-cut,criterion='distance')


def similarities(gal,labels,q):
    score=q@q.T
    nearest=q@gal.T
    order=np.argsort(labels,kind='stable')
    starts=np.r_[0,np.flatnonzero(labels[order][1:]!=labels[order][:-1])+1]
    class_scores=np.maximum.reduceat(nearest[:,order],starts,axis=1)
    post=normalize(np.exp(25*(class_scores-class_scores.max(axis=1,keepdims=True))),norm='l1')
    return score,post@post.T


def sparsify(y,seed,cap):
    rng=np.random.default_rng(seed)
    selected=[]
    for label in np.unique(y):
        group=np.flatnonzero(y==label)
        n=min(len(group),rng.integers(1,cap+1))
        selected.extend(rng.choice(group,n,replace=False))
    return np.array(selected)


def direct_calibration(raw,known,y):
    # Compare an encounter-rich and a sparsely sampled set from the same tuning images.
    sparse=sparsify(y,SEED,4)
    trials=[]
    for weight in (0.,.25,.5):
        sim=(1-weight)*raw+weight*known
        subsets=[np.arange(len(y)),sparse]
        curves=[]
        cuts=np.arange(.10,1.,.015)
        for sub in subsets:
            tree=linkage(squareform(np.clip(1.-sim[np.ix_(sub,sub)],0.,2.),checks=False),method='average')
            curves.append([adjusted_rand_score(y[sub],fcluster(tree,1-c,criterion='distance')) for c in cuts])
        means=np.mean(curves,axis=0)
        i=means.argmax()
        trials.append((means[i],weight,cuts[i]))
    score,weight,cut=max(trials,key=lambda t:t[0])
    return dict(weight=float(weight),cut=float(cut),tuning_ari=float(score))


def neighbors(sim):
    temp=sim.copy()
    np.fill_diagonal(temp,-np.inf)
    best=np.argsort(-temp,axis=1,kind='stable')[:,:2]
    selected=np.zeros_like(sim,dtype=bool)
    np.put_along_axis(selected,best,True,axis=1)
    return np.triu_indices_from(sim,1),selected & selected.T


def correction_calibration(matrix,y,views):
    (a,b),mutual=neighbors(matrix)
    same=y[a]==y[b]
    match_view=views[a]==views[b]
    floors=[]
    for v in (False,True):
        data=matrix[a,b][same & (match_view==v)]
        floors.append(float(np.quantile(data,.05)) if len(data)>=10 else float(np.quantile(matrix[a,b][same],.05)))
    edge=mutual[a,b]
    sim=matrix[a[edge],b[edge]]
    ok=same[edge]
    # Require at least 10 examples before accepting a high-confidence boundary.
    cuts=[c for c in np.unique(sim) if (sim>=c).sum()>=10 and ok[sim>=c].mean()>=.98]
    return dict(split=floors,merge=min(map(float,cuts),default=1.01))


def correct(matrix,views,base,rule):
    floor=np.asarray(rule['split'])[(views[:,None]==views[None,:]).astype(int)]
    # 0.5 marks the view-specific lower fifth percentile of genuine calibration matches.
    adjusted=.5+.5*(matrix-floor)
    parts=np.zeros(len(base),int)
    offset=0
    for label in np.unique(base):
        members=np.flatnonzero(base==label)
        groups=cluster(adjusted[np.ix_(members,members)],.5)
        parts[members]=groups+offset
        offset+=groups.max()
    (_, _),mutual=neighbors(matrix)
    a,b=np.where(np.triu(mutual & (matrix>=rule['merge']),1))
    touched=set()
    for pos in np.argsort(-matrix[a,b],kind='stable'):
        left,right=parts[a[pos]],parts[b[pos]]
        if left==right or left in touched or right in touched:continue
        one=np.flatnonzero(parts==left)
        two=np.flatnonzero(parts==right)
        if len(one)*len(two)>64:continue
        if min(len(one),len(two))>1:
            edge=matrix[np.ix_(one,two)]>=rule['merge']
            if min(edge.any(0).sum(),edge.any(1).sum())<2:continue
        parts[two]=left
        touched.update((left,right))
    return parts


def paircount(p):
    _,n=np.unique(p,return_counts=True)
    return int(np.sum(n*(n-1)//2))


def score(y,p):
    return float(adjusted_rand_score(y,p)) if len(np.unique(y))>1 else None


def run(kind):
    rows=frame(kind)
    folder=OUT/kind
    t=json.loads((folder/'training.json').read_text())
    with np.load(folder/'vectors.npz') as data:
        assert np.array_equal(data['image_id'],rows.index)
        models={k:data[k] for k in ['frozen','adapted']}
    if kind=='lizard':
        write_json(folder/'decision.json',dict(action='keep_existing',reason='No labelled recapture holdout',mrr=t['adapted_test_mrr']))
        return
    if kind=='lynx':
        old=ROOT/'outputs/lynx_finetune'
        order=pd.Index(pd.read_csv(old/'frozen_rows.csv').image_id)
        models['older_finetune']=np.load(old/'evaluated_embeddings.npy')[positions(order,rows.index)]
    development=validation_ids(rows,kind)
    base_path,col={'lynx':('experiments/lynx_pair_verifier/predictions.csv','base'),
                   'salamander':('experiments/salamander_unordered/holdout.csv','split_veto'),
                   'turtle':('experiments/post40/turtles/holdout_groups.csv','hardnet')}[kind]
    base=pd.read_csv(ROOT/base_path).set_index('image_id')[col].astype(str)
    test=pd.read_csv(BASELINE).set_index('image_id').cluster
    gallery=rows.role.eq('gallery').to_numpy()
    idx=rows.index
    original=rows.index[rows.role.eq('holdout')].to_numpy()
    test_ids=rows.index[rows.split.eq('test')].to_numpy()
    assert len(base)==384 and set(base.index)<=set(original)
    assert not set(rows.loc[development].identity)&set(rows.loc[base.index].identity)
    gel=rows.identity[gallery].to_numpy()
    results=[]
    predictions={}
    configs={}
    for name,vectors in models.items():
        if name=='older_finetune':
            # The historical evaluation archive intentionally leaves test features missing.
            available=rows.split.eq('train').to_numpy()
            vec=np.full_like(vectors,np.nan)
            vec[available]=normalize(vectors[available])
        else:
            vec=normalize(vectors)
        def matrices(ids):
            return similarities(vec[gallery],gel,vec[positions(idx,ids)])
        x,k=matrices(development)
        y=rows.loc[development].identity.to_numpy()
        angles=rows.loc[development].orientation.fillna('').to_numpy()
        config=direct_calibration(x,k,y)
        rule=correction_calibration(x,y,angles)
        configs[name]={'direct':config,'correction':rule}
        for part,ids in [('common',base.index),('full',original),('test',test_ids)]:
            if part=='test' and name=='older_finetune':continue
            raw,known=matrices(ids)
            p=cluster((1-config['weight'])*raw+config['weight']*known,config['cut'])
            groups={'direct':p}
            if part in ('common','test'):
                old=(base if part=='common' else test).loc[ids].to_numpy()
                views=rows.loc[ids].orientation.fillna('').to_numpy()
                groups['corrected']=correct(raw,views,old,rule)
                groups['base']=old
            for method,p in groups.items():
                stat=dict(encoder=name,split=part,method=method,clusters=len(set(p)),pairs=paircount(p))
                if part!='test':
                    truth=rows.loc[ids].identity.to_numpy()
                    new=~np.isin(truth,gel)
                    stat.update(ari=score(truth,p),new_ari=score(truth[new],p[new]))
                    if method=='direct':
                        a,b=np.triu_indices(len(ids),1)
                        stat['ap']=float(average_precision_score(truth[a]==truth[b],raw[a,b]))
                        stat['sparse_ari']=np.mean([score(truth[sub],p[sub]) for sub in [sparsify(truth,s,4) for s in range(8)]])
                results.append(stat)
                predictions[(part,name,method)]=pd.Series(p,index=ids)
    table=pd.DataFrame(results)
    table.to_csv(folder/'evaluation.csv',index=False)
    write_json(folder/'thresholds.json',configs)
    stat=table.set_index(['split','encoder','method'])
    options=[]
    for method in ('direct','corrected'):
        loc=stat.loc[('common','adapted',method)]
        bench=stat.loc[('common','frozen','base')]
        better=loc.ari>bench.ari and loc.ari>stat.loc[('common','frozen',method)].ari
        if method=='direct':
            better &= stat.loc[('full','adapted','direct')].ari>stat.loc[('full','frozen','direct')].ari
        prior=predictions['test','frozen','base']
        updated=predictions['test','adapted',method]
        ratio=paircount(updated)/max(1,paircount(prior))
        if better and .5<=ratio<=2 and adjusted_rand_score(prior,updated)<1:
            options.append((loc.ari,method))
    method=max(options)[1] if options else None
    if method:
        pred=predictions['test','adapted',method].map(lambda v:f'cluster_{SPECIES[kind]}_lora_{v}')
        pred.rename('cluster').to_csv(folder/'selected_test.csv',index_label='image_id')
    for split in ('test','common','full'):
        tabs={f'{name}_{method}':p for (part,name,method),p in predictions.items() if part==split}
        pd.DataFrame(tabs).to_csv(folder/f'{split}_clusters.csv',index_label='image_id')
    write_json(folder/'decision.json',dict(action=method or 'keep_existing',choices=options))
    print(kind,table[table.split=='common'][['encoder','method','ari']].to_string(index=False),method,flush=True)


if __name__=='__main__':
    for kind in sys.argv[1:] or ('lynx','salamander','turtle','lizard'):
        run(kind)
