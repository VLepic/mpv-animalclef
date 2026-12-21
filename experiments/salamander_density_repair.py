"""Calibrate and validate a within-cluster split using resampling and pigment evidence."""
import json

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster,linkage
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import squareform
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score, average_precision_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiments import graphs
from experiments.local_reference import load
from experiments.pattern_clusters import audit, ribbon_similarity
from experiments.salamander_density_panels import DEST

STABILITY=['affinity','eom','leaf']
PIGMENT=['log_spots','spot_fraction','miew','lora','elastic','rigid','density_difference','contrast_difference']
VARIANTS={'stability':STABILITY,'pigment':PIGMENT,'combined':STABILITY+PIGMENT}
CUTS=[0,.025,.05,.10,.20,.35,.50,.65,.80,.90,.97]


def sources(rows,raw,banks,ribbon,role):
    with np.load(DEST/f'{role}_density.npz') as data:
        ids=pd.Index(data['image_id'],name='image_id')
        initial=pd.Series(data['base'].astype(str),index=ids)
        affinity,hits,seen=(data[k] for k in ('affinity','hits','seen'))
    base=initial.copy()
    if role=='holdout':
        base=pd.read_csv(graphs.OUT/'63_salamander_pattern/eval_selected.csv',dtype={'after':str}).set_index('image_id').loc[ids].after
    elif role=='test':
        base=pd.read_csv(graphs.OUT/'63_salamander_pattern/autonomous.csv').set_index('image_id').loc[ids].cluster
    a,b=np.triu_indices(len(ids),1)
    pure=rows.loc[ids].orientation.eq('top').groupby(base).all()
    count_same=pd.crosstab(base,initial)
    direct={g for g,v in count_same.iterrows() if (v>0).sum()==1 and int(v.max())==int(count_same[v.idxmax()].sum())}
    eligible=base.isin(direct & set(pure.index[pure])).to_numpy()
    keep=eligible[a]&(base.to_numpy()[a]==base.to_numpy()[b])
    a,b=a[keep],b[keep]
    ia,ib=rows.index.get_indexer(ids[a]),rows.index.get_indexer(ids[b])
    pats,means,spreads=ribbon
    dist=ribbon_similarity(pats,ia,ib)
    table=pd.DataFrame(dict(role=role,g=role+'_'+base.iloc[a].to_numpy(dtype=str),size=base.map(base.value_counts()).to_numpy()[a],
                            a=ids[a],b=ids[b],affinity=affinity[a,b],d=raw[ia,ib],
                            miew=banks[0][ia,ib],lora=banks[1][ia,ib],log_spots=banks[2][ia,ib],spot_fraction=banks[3][ia,ib],
                            elastic=dist[:,0],rigid=dist[:,1],density_difference=-np.abs(means[ia]-means[ib]),
                            contrast_difference=-np.abs(spreads[ia]-spreads[ib])))
    for k,name in enumerate(('eom','leaf')):
        table[name]=hits[:,k,a,b].sum(0)/seen[:,a,b].sum(0).clip(1)
        for half in (0,1):table[f'{name}{half}']=hits[half,k,a,b]/seen[half,a,b].clip(1)
    if role!='test':
        y=rows.identity
        table['same']=y.loc[ids[a]].to_numpy()==y.loc[ids[b]].to_numpy()
    return base,table


def fit(p,cols):
    model=make_pipeline(StandardScaler(),LogisticRegression(C=.7,max_iter=400))
    weight=1/np.sqrt(p.groupby('g').g.transform('size').to_numpy())
    return model.fit(p[cols],p.same.astype(int),logisticregression__sample_weight=weight/weight.mean())


def structure(group,scores):
    keys=pd.Index(np.union1d(group.a,group.b))
    n=len(keys)
    i,j=keys.get_indexer(group.a),keys.get_indexer(group.b)
    assert len(group)==n*(n-1)//2
    sim=np.eye(n)
    sim[i,j]=sim[j,i]=scores
    protect=np.eye(n,dtype=bool)
    strong=group.d.to_numpy()>=24
    protect[i[strong],j[strong]]=protect[j[strong],i[strong]]=True
    tree=linkage(squareform(np.clip(1.-sim,0,1),checks=False),method='average')
    return keys,tree,protect


def classify(tree,protect,cut):
    leaves=fcluster(tree,1.-cut,criterion='distance')
    return connected_components((leaves[:,None]==leaves)|protect,directed=False)[1]


def predict(base,groups,cut,scope='all'):
    result=base.astype(str).copy()
    for keys,tree,protect in groups:
        if len(keys)<5 or (scope=='medium' and len(keys)>12) or (scope=='large' and len(keys)<=12):
            continue
        pieces=classify(tree,protect,cut)
        if len(set(pieces))>1:
            label=base.loc[keys[0]]
            assert base.loc[keys].nunique()==1
            largest=np.bincount(pieces).argmax()
            result.loc[keys]=[str(label) if k==largest else f'{label}_kresba77_{k}' for k in pieces]
    return result


def structures(p,scores):
    return [structure(v,v.score.to_numpy()) for _,v in p.assign(score=scores).groupby('g',sort=False) if len(v)>=10]


def total(table,bases,cols):
    oof=np.zeros(len(table))
    folds=GroupKFold(n_splits=4)
    for train,valid in folds.split(table,groups=table.g):
        oof[valid]=fit(table.iloc[train],cols).predict_proba(table.iloc[valid][cols])[:,1]
    saved={}
    for role,base in bases.items():
        subset=table.role.eq(role)
        saved[role]=structures(table[subset],oof[subset])
    records=[]
    for cut in CUTS:
        good=removed=0
        deltas=[]
        for role,base in bases.items():
            y=graphs.META.loc[base.index].identity
            pred=predict(base,saved[role],cut)
            info=audit(base.to_numpy(),pred.to_numpy(),y.to_numpy())
            good+=info['wrong_removed'];removed+=info['removed']
            deltas.append(info['ari']-adjusted_rand_score(y,base))
        records.append(dict(cut=cut,removed=removed,good=good,gain=float(np.mean(deltas))))
    eligible=[r for r in records if r['good']>=3 and r['good']>=.95*r['removed'] and r['gain']>0]
    rule=max(eligible,key=lambda r:(r['gain'],-r['cut']))['cut'] if eligible else 0.
    return fit(table,cols),rule,records


def main():
    rows,raw,banks=load()
    with np.load(graphs.OUT/'63_salamander_pattern/ribbons.npz') as data:
        pos=pd.Index(data['image_id']).get_indexer(rows.index)
        assert (pos>=0).all() and data['valid'][pos].all()
        pats=data['patterns'][pos]
    means=pats.mean(axis=(1,2))
    spread=pats.std(axis=(1,2))
    ribbon=(np.ascontiguousarray((pats-means[:,None,None])/np.maximum(.08,spread[:,None,None])),means,spread)
    bases={};pairs={}
    for role in ('panel0','panel1','holdout','test'):
        bases[role],pairs[role]=sources(rows,raw,banks,ribbon,role)
    all_pairs=pd.concat(list(pairs.values()),ignore_index=True)
    all_pairs.to_csv(DEST/'pair_evidence.csv',index=False)
    decisions=[];trials=[];records=[];breakdown=[]
    for role,base in bases.items():
        training=[k for k in ('panel0','panel1') if k!=role]
        data=pd.concat([pairs[k] for k in training],ignore_index=True)
        eval_ids=set(rows.loc[base.index].identity.dropna())
        contaminated=set(data.loc[data.a.map(rows.identity).isin(eval_ids) | data.b.map(rows.identity).isin(eval_ids),'g'])
        data=data[~data.g.isin(contaminated)].reset_index(drop=True)
        train_bases={k:bases[k][~rows.loc[bases[k].index].identity.isin(eval_ids)] for k in training}
        assert not eval_ids.intersection(rows.loc[np.union1d(data.a,data.b)].identity)
        old=base.to_numpy()
        truth=rows.loc[base.index].identity.to_numpy() if role!='test' else None
        original=adjusted_rand_score(truth,old) if truth is not None else None
        output=pd.DataFrame({'base':base})
        p=pairs[role]
        for method,cols in VARIANTS.items():
            model,cut,sweep=total(data,train_bases,cols)
            trials.extend(dict(role=role,method=method,**r) for r in sweep)
            decisions.append(dict(role=role,method=method,cut=cut,fit_pairs=len(data),fit_groups=data.g.nunique()))
            prob=model.predict_proba(p[cols])[:,1]
            trees=structures(p,prob)
            for scope in ('all','medium','large'):
                pred=predict(base,trees,cut,scope)
                out=audit(old,pred.to_numpy(),truth)
                if truth is not None:out['delta']=out['ari']-original
                records.append(dict(role=role,method=method,scope=scope,**out))
                output[method+'_'+scope]=pred
            out=output[method+'_all']
            for keys,tree,protect in trees:
                idx=base.index.get_indexer(keys)
                y=truth[idx] if truth is not None else None
                obs=audit(old[idx],out.loc[keys].to_numpy(),y)
                breakdown.append(dict(role=role,method=method,base=base.loc[keys[0]],size=len(keys),**obs))
            if role=='test' and method=='combined':
                for half in (0,1):
                    temp=p.copy()
                    for name in ('leaf','eom'):temp[name]=temp[f'{name}{half}']
                    output[f'half{half}']=predict(base,structures(p,model.predict_proba(temp[cols])[:,1]),cut)
        output.to_csv(DEST/f'{role}_groups.csv',index_label='image_id')
    pd.DataFrame(trials).to_csv(DEST/'calibration.csv',index=False)
    pd.DataFrame(decisions).to_csv(DEST/'cuts.csv',index=False)
    pd.DataFrame(breakdown).to_csv(DEST/'groups_audit.csv',index=False)
    report=pd.DataFrame(records)
    report.to_csv(DEST/'evaluation.csv',index=False)
    print(report[report.scope.eq('all')][['role','method','removed','wrong_removed','delta']].to_string(index=False),flush=True)


if __name__=='__main__':main()
