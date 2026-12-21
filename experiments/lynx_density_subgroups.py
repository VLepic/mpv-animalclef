"""Split stable subgroups inside the original density seeds, keeping verified links."""
import hashlib
import json

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits

from experiments.hsu_reproduction.data import LYNX,OUTPUT,splits
from experiments.hsu_reproduction.local import LocalEvidence,calibration_rows
from experiments.hsu_reproduction.stage_a import density_clusters,fit_calibrations,stage_a,join
from experiments import graphs
from experiments.lynx_cluster_outliers import local_similarity
from experiments.lynx_flank_gallery import Banks
from experiments.lynx_foreground_merges import DEST as EDGES,collect
from experiments.lynx_merge_compatibility import DEST as DEV,SHADOW,pairs,stages_for,train_models
from experiments.lynx_shadow_parent import disagreements
from experiments.pattern_clusters import audit

DEST=graphs.OUT/'88_lynx_density_subgroups'
ROLES=('train','cal','holdout','mixed','familiar','unseen','test')
SIZES=(3,5,8,12,15)


class CachedCounts:
    def __init__(self,role,rows,base,flipped=False):
        separate=role in ('test','holdout')
        name=role if separate else 'mixed'
        all_ids=rows.image_id if separate else pd.read_csv(
            base/('dev_photos.csv' if base==DEV else 'panel_photos.csv'),dtype={'image_id':str}).image_id
        self.pos=pd.Index(all_ids).get_indexer(rows.image_id)
        assert (self.pos>=0).all()
        tag=hashlib.sha256(','.join(all_ids).encode()).hexdigest()[:12]
        path=base/'counts'/LYNX/f'{name}_512_{tag}{"_mirror" if flipped else ""}.npz'
        with np.load(path) as data:
            self.values=data['counts']
        self.flipped=flipped
        self.strong=[]

    def counts(self,indices):
        actual=self.pos[indices]
        if not self.flipped:
            actual=np.sort(actual,axis=1)
        values=self.values[actual[:,0],actual[:,1]]
        assert (values>=0).all(), 'An original score is absent from the source cache'
        self.strong.extend(map(tuple,indices[values>75]))
        return values


def split_candidates(base,matrix,views):
    partitions={(n,m):density_clusters(matrix,n,m) for n in SIZES for m in ('eom','leaf')}
    assert disagreements(base,partitions[15,'eom'])==0
    result={}
    for seed,loc in pd.Series(base).groupby(base).indices.items():
        if len(loc)<15:continue
        possible={}
        for (size,method),p in partitions.items():
            groups=pd.Series(p[loc]).groupby(p[loc]).indices
            big=[np.sort(v) for v in groups.values() if len(v)>=3]
            if len(big)<2:continue
            for block in big:
                rem=np.setdiff1d(np.arange(len(loc)),block,assume_unique=True)
                if (len(block),tuple(block))>(len(rem),tuple(rem)):
                    left,right=rem,block
                else:
                    left,right=block,rem
                if not any((views[loc[left]]==s).sum()>=2 and (views[loc[right]]==s).sum()>=2 for s in ('left','right')):
                    continue
                possible.setdefault(tuple(left),set()).add(size)
        stable={k:len(v) for k,v in possible.items() if len(v)>=2}
        if stable:result[seed]=(loc,stable)
    return result


def prepare(role,stages,meta,calibrators):
    base=OUTPUT if role in ('test','holdout') else (DEV if role in ('train','cal') else SHADOW)
    rows=meta.loc[stages.index].reset_index()
    rows.image_id=rows.image_id.astype(str)
    local=CachedCounts(role,rows,base)
    initial,_,matrix=stage_a(LYNX,role,rows,local,calibrators,80,reciprocal_weight=.25,
                             skip_representatives=True,primary_root=base,feature_root=base)
    seed=stages.A_HDBSCAN.to_numpy()
    assert not disagreements(initial,seed)
    strong=list(local.strong)
    if role=='test':
        from experiments.lynx_patch_matching.run import DEST as PATCH
        patch_pairs=pd.read_csv(PATCH/'competition/pair_scores.csv')
    else:
        patch_pairs=pd.read_csv((DEV if base==DEV else SHADOW)/f'{role}_local_pairs.csv')
    strong.extend(patch_pairs.loc[patch_pairs.lg>75,['i','j']].itertuples(index=False,name=None))
    edges=[(int(i),int(j),1) for i,j in strong if seed[i]==seed[j]]
    if role in ('train','cal'):
        accepted=collect(role,stages,rows,base,local,CachedCounts(role,rows,base,True),patch_pairs)
    else:
        accepted=pd.read_csv(EDGES/f'{role}_evidence.csv')
    edges.extend(accepted[['i','j','archive']].itertuples(index=False,name=None))
    assert disagreements(join(seed,edges),stages.final.to_numpy())==0
    return edges,split_candidates(seed,matrix,rows.orientation.to_numpy())


def score_candidates(role,stages,options,meta,matrices,models):
    choices=[]
    keep={}
    for seed,(loc,splits_) in options.items():
        ids=stages.index[loc]
        i,j,x=pairs(ids,meta,matrices)
        scores={}
        for name in ('global','fur'):
            trained=[group[name] for source,group in models.items() if source!=role]
            scores[name]=np.mean([model.predict_proba(x[:,cols])[:,1] for model,cols in trained],axis=0)
        truth=meta.loc[ids].identity.to_numpy() if role!='test' else None
        for left,resolutions in sorted(splits_.items()):
            inside=np.isin(np.arange(len(ids)),left)
            cross=inside[i]^inside[j]
            key=len(keep)
            keep[key]=loc[np.array(left)]
            row=dict(key=key,seed=seed,group_size=len(ids),side_size=len(left),resolutions=resolutions,
                     cut_pairs=int(cross.sum()),wrong_cut=int((truth[i[cross]]!=truth[j[cross]]).sum()) if truth is not None else None)
            for name,p in scores.items():
                score=p[cross].mean()
                internal=min(p[inside[i]&inside[j]].mean(),p[~inside[i]&~inside[j]].mean())
                row[name]=score
                row[name+'_advantage']=internal-score
            choices.append(row)
    columns=['key','seed','group_size','side_size','resolutions','cut_pairs','wrong_cut',
             'global','global_advantage','fur','fur_advantage']
    return pd.DataFrame(choices,columns=columns),keep


def pick(table,name,cut):
    valid=table[(table[name]<=cut)&(table[name+'_advantage']>0)]
    return set(valid.sort_values([name,'key'],kind='stable').drop_duplicates('seed').key)


def apply(stages,protected,locations,chosen):
    base=stages.final
    raw=stages.A_HDBSCAN.to_numpy().copy()
    for part in sorted(chosen):
        raw[locations[part]]=raw.max()+1
    labels=join(raw,protected)
    pred=base.copy()
    changed=[]
    for group,loc in base.groupby(base).indices.items():
        parts=labels[loc]
        if len(set(parts))<2:continue
        biggest=pd.Series(parts).value_counts().index[0]
        pred.iloc[loc]=[str(group) if k==biggest else f'{group}_hustota88_{k}' for k in parts]
        changed.append(loc)
    return pred,changed


def evaluate(role,stages,edges,locations,chosen,meta):
    base=stages.final
    pred,changes=apply(stages,edges,locations,chosen)
    truth=None if role=='test' else meta.loc[base.index].identity.to_numpy()
    info=audit(base.to_numpy(),pred.to_numpy(),truth)
    assert not info['added']
    groups=[]
    for loc in changes:
        before=base.iloc[loc].to_numpy()
        change=audit(before,pred.iloc[loc].to_numpy(),None if truth is None else truth[loc])
        groups.append(dict(group=before[0],images=len(loc),**change))
    if truth is not None:
        info['delta']=info['ari']-adjusted_rand_score(truth,base)
        info['helpful']=sum(2*g['wrong_removed']>g['removed'] for g in groups)
    info.update(proposed=len(chosen),changed=len(changes))
    return pred,info,groups


def main():
    banks=Banks();meta=banks.meta
    matrices=[*banks.global_sim,local_similarity(banks)]
    _,_,views=splits()
    gallery=views[LYNX]['gallery']
    calibration=fit_calibrations(LYNX,gallery,LocalEvidence(LYNX,'gallery',calibration_rows(gallery),512))
    stages={r:stages_for(r) for r in ROLES}
    models={r:train_models(stages[r],meta,matrices) for r in ('train','cal')}
    data={}
    for role,base in stages.items():
        edges,options=prepare(role,base,meta,calibration)
        table,parts=score_candidates(role,base,options,meta,matrices,models)
        table.to_csv(DEST/f'{role}_options.csv',index=False)
        members=[(key,int(base.index[pos])) for key,positions in parts.items() for pos in positions]
        pd.DataFrame(members,columns=['key','image_id']).to_csv(DEST/f'{role}_members.csv',index=False)
        pd.DataFrame(edges,columns=['i','j','strength']).to_csv(DEST/f'{role}_protected.csv',index=False)
        data[role]=(edges,parts,table)
    calibration_rows_=[];rules={}
    for name in ('global','fur'):
        viable=[]
        for cut in np.arange(10,81,5)/100:
            checks=[]
            for role in ('train','cal'):
                edges,parts,table=data[role]
                chosen=pick(table,name,cut)
                _,report,_=evaluate(role,stages[role],edges,parts,chosen,meta)
                calibration_rows_.append(dict(role=role,method=name,cut=cut,**report))
                checks.append(report)
            gains=[r['delta'] for r in checks]
            if min(gains)>=0 and sum(gains)>0 and sum(r['helpful'] for r in checks)>=2:
                viable.append((sum(gains),-cut))
        rules[name]=-max(viable)[1] if viable else -1.
    (DEST/'thresholds.json').write_text(json.dumps(rules,indent=2)+'\n')
    pd.DataFrame(calibration_rows_).to_csv(DEST/'calibration.csv',index=False)
    results=[];groups=[]
    for role,(edges,parts,table) in data.items():
        out=pd.DataFrame({'base':stages[role].final})
        selections={n:pick(table,n,cut) for n,cut in rules.items()}
        selections['agreement']=selections['global']&selections['fur']
        for name,chosen in selections.items():
            pred,report,items=evaluate(role,stages[role],edges,parts,chosen,meta)
            results.append(dict(role=role,method=name,**report))
            groups.extend(dict(role=role,method=name,**row) for row in items)
            out[name]=pred
        out.to_csv(DEST/f'{role}_predictions.csv')
    pd.DataFrame(results).to_csv(DEST/'evaluation.csv',index=False)
    columns = ['role', 'method', 'group', 'images', 'groups', 'added', 'removed',
               'ari', 'correct_added', 'wrong_removed', 'beneficiaries']
    pd.DataFrame(groups, columns=columns).to_csv(DEST/'changed_groups.csv',index=False)


if __name__=='__main__':
    with threadpool_limits(limits=4,user_api='blas'):
        main()
