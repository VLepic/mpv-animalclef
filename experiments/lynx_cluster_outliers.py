"""Learn to identify one inconsistent flank photograph in a larger lynx group."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits

from experiments import graphs
from experiments.lynx_flank_gallery import Banks,splits
from experiments.pattern_clusters import audit

DEST=graphs.OUT/'85_lynx_cluster_outliers'
SHADOW=graphs.OUT/'84_lynx_full_panel'


def local_similarity(banks):
    n=len(banks.meta)
    sim=np.full((n,n),np.nan,dtype=np.float32)
    for positions,matches in banks.tokens.values():
        ids=banks.meta.index.get_indexer(positions.index)
        usable=(positions.end-positions.start).to_numpy()>=8
        target=ids[usable]
        for i,(start,end) in enumerate(positions.itertuples(index=False,name=None)):
            if not usable[i]:
                continue
            block=matches[start:end,usable]
            k=max(4,len(block)//3)
            sim[ids[i],target]=np.partition(block,-k,axis=0)[-k:].mean(axis=0)/127.5-1
    return (sim+sim.T)*.5


def group_features(meta,matrices,keys,original):
    pos=meta.index.get_indexer(keys)
    assert (pos>=0).all()
    view=meta.loc[keys].orientation.to_numpy()
    results=[]
    for side in ('left','right'):
        mask=view==side
        if mask.sum()<4:
            continue
        selected=keys[mask]
        a=pos[mask]
        data={}
        for name,sim in matrices.items():
            distances=sim[np.ix_(a,a)].copy()
            np.fill_diagonal(distances,np.nan)
            valid=np.isfinite(distances).sum(axis=1)>=3
            data[name+'_valid']=valid
            for k in ('best','second','top3','median','centered','relative_best','support'):
                data[name+'_'+k]=np.full(len(a),np.nan)
            if not valid.any():
                continue
            rows=distances[valid]
            top=np.sort(np.nan_to_num(rows,nan=-2.),axis=1)[:,-3:]
            typical=np.nanmedian(rows,axis=1)
            close=top[:,-1]
            vals={'best':close,'second':top[:,-2],'top3':top.mean(axis=1),'median':typical,
                  'centered':typical-np.median(typical),'relative_best':close-np.median(close),
                  'support':(rows>=np.median(typical)).sum(axis=1)/np.isfinite(rows).sum(axis=1)}
            for k,v in vals.items():
                data[name+'_'+k][valid]=v
        frame=pd.DataFrame(data,index=selected)
        frame['size']=len(keys)
        frame['same_side']=len(selected)
        frame['group']=str(original)
        results.append(frame)
    return pd.concat(results) if results else pd.DataFrame()


def simulate(banks,matrices,ids,seed):
    m=banks.meta
    population=m.loc[ids]
    sizes=population.identity.value_counts()
    labels=sizes.index[sizes>=8]
    rng=np.random.default_rng(seed)
    frames=[];inventory=[]
    for i in range(600):
        major=rng.choice(labels)
        own=population.index[population.identity.eq(major)]
        others=population.index[~population.identity.eq(major)]
        target=int(rng.choice([8,10,15,20,30,50,80]))
        pure=(i%3)==0
        outsiders=0 if pure else int(rng.integers(1,max(2,min(10,target//5)+1)))
        n=min(len(own),target-outsiders)
        outsiders=min(outsiders,n//3)
        if rng.random()<.5:
            core=rng.choice(own,n,replace=False)
        else:
            pick=m.index.get_loc(rng.choice(own))
            avail=m.index.get_indexer(own)
            scores=(matrices['miew'][pick,avail]+matrices['lora'][pick,avail])*.5
            nearest=own[np.argsort(-scores)[:min(len(own),2*n)]]
            core=rng.choice(nearest,n,replace=False)
        core_pos=m.index.get_indexer(core)
        other_pos=m.index.get_indexer(others)
        if outsiders:
            score=(matrices['miew'][np.ix_(other_pos,core_pos)]+matrices['lora'][np.ix_(other_pos,core_pos)]).max(axis=1)
            pool=others[np.argsort(-score)[:max(8,4*outsiders)]]
            extra=rng.choice(pool,outsiders,replace=False)
        else:
            extra=[]
        keys=pd.Index(np.asarray(rng.permutation([*core,*extra]),dtype=int),name='image_id')
        f=group_features(m,matrices,keys,i)
        inventory.append(dict(group=str(i),major=major,images=len(keys),pure=pure,eligible=len(f)))
        if f.empty:
            continue
        f['truth']=m.loc[f.index].identity
        f['major']=major
        f['pure']=pure
        f['outlier']=f.truth.ne(major)
        f['good']=len(keys)-f.truth.map(m.loc[keys].identity.value_counts())
        f['removed']=len(keys)-1
        frames.append(f)
    return pd.concat(frames),pd.DataFrame(inventory)


def winner(frame,model,features):
    scores=model.predict_proba(frame[features])[:,1]
    ordered=frame.assign(score=scores,image_id=frame.index.to_numpy()).sort_values(
        'score',ascending=False,kind='stable')
    return ordered.drop_duplicates('group').reset_index(drop=True)


def learn(train,cal,inv):
    methods={};tables=[];boundary=[]
    for name,prefixes in [('global',('miew_','lora_')),('fur',('miew_','lora_','fur_'))]:
        clean=name=='fur'
        fit=train[train.fur_valid] if clean else train
        valid=cal[cal.fur_valid] if clean else cal
        features=[c for c in fit if c.startswith(prefixes) and not c.endswith('_valid')]
        features+=['size','same_side']
        weight=1/fit.groupby('group').group.transform('size').to_numpy()
        model=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=7,min_samples_leaf=40,
                                             l2_regularization=4,early_stopping=False,random_state=85)
        model.fit(fit[features],fit.outlier,sample_weight=weight/weight.mean())
        pred=winner(valid,model,features)
        correct=pred.good.cumsum()
        removed=pred.removed.cumsum()
        enough=(~pred.truth.where(pred.outlier).duplicated()&pred.outlier).cumsum()>=3
        usable=enough & (correct>=.95*removed) & (pred.pure.cumsum()<=.02*inv.pure.sum()) & ~pred.score.duplicated(keep='last')
        gain=2*correct-removed
        cut=float(pred.loc[gain[usable].idxmax(),'score']) if usable.any() else 1.01
        methods[name]=(model,features,cut)
        tables.append(pred.assign(method=name,accepted=pred.score.ge(cut)))
        boundary.append(dict(method=name,cut=cut,fit_groups=fit.group.nunique(),cal_groups=valid.group.nunique(),
                             pure_cal=int(inv.pure.sum())))
    pd.concat(tables).to_csv(DEST/'calibration_candidates.csv',index=False)
    pd.DataFrame(boundary).to_csv(DEST/'thresholds.csv',index=False)
    return methods


def main():
    banks=Banks()
    m=banks.meta
    roles,parents=splits(banks)
    matrices=dict(zip(('miew','lora'),banks.global_sim,strict=True),fur=local_similarity(banks))
    train,train_inv=simulate(banks,matrices,roles['train'],85000)
    cal,cal_inv=simulate(banks,matrices,roles['cal'],85100)
    pd.concat([train_inv.assign(role='train'),cal_inv.assign(role='cal')]).to_csv(DEST/'episodes.csv',index=False)
    methods=learn(train,cal,cal_inv)
    for role in ('mixed','unseen','familiar'):
        parents[role]=pd.read_csv(SHADOW/f'{role}_parent.csv',dtype={'final':str}).set_index('image_id').final
    scores=[];report=[]
    for role,base in parents.items():
        blocks=[group_features(m,matrices,pd.Index(keys),g) for g,keys in base.groupby(base).groups.items() if len(keys)>=8]
        features=pd.concat(blocks)
        accepted={}
        full=pd.DataFrame({'base':base})
        for name,(model,cols,cut) in methods.items():
            use=features[features.fur_valid] if name=='fur' else features
            ranked=winner(use,model,cols)
            accepted[name]=set(ranked.loc[ranked.score>=cut,'image_id'])
            scores.append(ranked.assign(role=role,method=name,accepted=ranked.score.ge(cut)))
        accepted['agreement']=accepted['global']&accepted['fur']
        y=m.loc[base.index].identity.to_numpy() if role!='test' else None
        for name,keys in accepted.items():
            pred=base.copy()
            for image in keys:
                pred.loc[image]=f'{base.loc[image]}_oddeleny_{image}'
            row=audit(base.to_numpy(),pred.to_numpy(),y)
            if y is not None:
                before=adjusted_rand_score(y,base)
                row.update(base_ari=before,delta=row['ari']-before)
            report.append(dict(role=role,method=name,detached=len(keys),**row))
            full[name]=pred
        full.to_csv(DEST/f'{role}_predictions.csv')
    pd.concat(scores).to_csv(DEST/'candidates.csv',index=False)
    pd.DataFrame(report).to_csv(DEST/'evaluation.csv',index=False)


if __name__=='__main__':
    with threadpool_limits(limits=2):
        main()
