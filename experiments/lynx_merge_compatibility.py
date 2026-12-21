"""Calibrate how much of a historical lynx merge is supported by the full groups."""
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits

from experiments import graphs
from experiments.lynx_cluster_outliers import local_similarity
from experiments.lynx_flank_gallery import Banks
from experiments.pattern_clusters import audit

DEST=graphs.OUT/'87_lynx_merge_compatibility'
SHADOW=graphs.OUT/'84_lynx_full_panel'


def stages_for(role):
    if role in ('train','cal','mixed','familiar','unseen'):
        source=DEST if role in ('train','cal') else SHADOW
        return pd.read_csv(source/f'{role}_parent.csv',dtype={'final':str}).set_index('image_id')
    with np.load(graphs.EMB.parent/'combined_k80_p512/partitions'/f'LynxID2025_{role}.npz') as saved:
        ix=pd.Index(saved['image_ids'].astype(int),name='image_id')
        out=pd.DataFrame({k:saved[k] for k in ('A_HDBSCAN','A','F')},index=ix)
    old=pd.read_csv(SHADOW/f'{role}_predictions.csv',dtype={'base':str}).set_index('image_id')
    return out.assign(final=old.loc[ix].base)


def pairs(ids,meta,matrices):
    a,b=np.triu_indices(len(ids),1)
    pos=meta.index.get_indexer(ids)
    views=meta.loc[ids].orientation.to_numpy()
    flank=np.isin(views,('left','right'))
    x=np.column_stack([mat[pos[a],pos[b]] for mat in matrices]+
                      [(views[a]==views[b]),flank[a]&flank[b]&(views[a]!=views[b])])
    return a,b,x


def train_models(stages,meta,matrices):
    frame=[];values=[];weights=[]
    for _,idx in stages.groupby('final').groups.items():
        ids=pd.Index(idx)
        if len(ids)<2:continue
        y=meta.loc[ids].identity.to_numpy()
        a,b,x=pairs(ids,meta,matrices)
        frame.append(x);values.append(y[a]==y[b]);weights.append(np.full(len(a),1./np.sqrt(len(a))))
    x=np.concatenate(frame);y=np.concatenate(values);w=np.concatenate(weights)
    models={}
    for name,cols in [('global',[0,1,3,4]),('fur',[0,1,2,3,4])]:
        model=HistGradientBoostingClassifier(max_leaf_nodes=9,max_iter=100,min_samples_leaf=45,
                                             l2_regularization=5,early_stopping=False,random_state=87)
        model.fit(x[:,cols],y,sample_weight=w/w.mean())
        models[name]=(model,cols)
    return models


def boundaries(stages,meta,matrices,models):
    tables=[];parts={}
    for group,idx in stages.groupby('final').groups.items():
        ids=pd.Index(idx)
        for stage,prev in [('final','F'),('F','A'),('A','A_HDBSCAN')]:
            prior=stages.loc[ids,prev]
            sizes=prior.value_counts()
            if len(sizes)>1:break
        else:
            continue
        a,b,x=pairs(ids,meta,matrices)
        y=meta.loc[ids].identity.to_numpy()
        probs={k:model.predict_proba(x[:,cols])[:,1] for k,(model,cols) in models.items()}
        candidates=sizes.index if len(sizes)>2 else [sizes.idxmin()]
        for child in candidates:
            key=len(parts)
            member=prior.eq(child).to_numpy()
            parts[key]=ids[member]
            cross=member[a]^member[b]
            wrong=int((y[a[cross]]!=y[b[cross]]).sum()) if pd.notna(y).all() else None
            row=dict(key=key,group=group,stage=stage,left=int(member.sum()),right=int((~member).sum()),
                     count=int(cross.sum()),wrong=wrong)
            for name,p in probs.items():
                row[name]=float(p[cross].mean())
                row[name+'_best']=float(p[cross].max())
            tables.append(row)
    return pd.DataFrame(tables),parts


def proposals(table,name):
    return table.sort_values([name,'key'],kind='stable').drop_duplicates('group')


def split(base,parts,keys):
    pred=base.copy()
    for key in keys:
        ids=parts[key]
        pred.loc[ids]=f'{base.loc[ids[0]]}_cast87_{key}'
    return pred


def tune(table,parts,base,truth):
    records=[];rules={}
    for name in ('global','fur','global_best','fur_best'):
        choices=proposals(table,name)
        before=adjusted_rand_score(truth,base)
        sweep=[]
        for cut in np.sort(choices[name].unique()):
            chosen=choices[choices[name]<=cut]
            removed=int(chosen['count'].sum())
            good=int(chosen.wrong.sum())
            gain=adjusted_rand_score(truth,split(base,parts,chosen.key))-before
            helpful=int((2*chosen.wrong>chosen['count']).sum())
            sweep.append(dict(method=name,cut=float(cut),removed=removed,good=good,helpful=helpful,delta=gain))
        valid=[x for x in sweep if x['delta']>0 and x['good']>=.9*x['removed'] and x['helpful']>=2]
        rules[name]=max(valid,key=lambda r:(r['delta'],-r['cut']))['cut'] if valid else -1.
        records.extend(sweep)
    pd.DataFrame(records).to_csv(DEST/'calibration.csv',index=False)
    (DEST/'thresholds.json').write_text(json.dumps(rules,indent=2)+'\n')
    return rules


def main():
    banks=Banks();meta=banks.meta
    matrices=[*banks.global_sim,local_similarity(banks)]
    stages={r:stages_for(r) for r in ('train','cal','holdout','mixed','familiar','unseen','test')}
    models=train_models(stages['train'],meta,matrices)
    candidates={r:boundaries(t,meta,matrices,models) for r,t in stages.items()}
    cal=stages['cal'].final
    rules=tune(*candidates['cal'],cal,meta.loc[cal.index].identity)
    summary=[];boundaries_out=[]
    for role,base_stages in stages.items():
        base=base_stages.final
        table,parts=candidates[role]
        boundaries_out.append(table.assign(role=role))
        output=pd.DataFrame({'base':base})
        decisions={}
        for name,cut in rules.items():
            opts=proposals(table,name)
            decisions[name]=set(opts.loc[opts[name]<=cut,'key'])
        decisions['agreement']=decisions['global']&decisions['fur']
        truth=meta.loc[base.index].identity.to_numpy() if role!='test' else None
        for name,chosen in decisions.items():
            pred=split(base,parts,chosen)
            output[name]=pred
            state=audit(base.to_numpy(),pred.to_numpy(),truth)
            assert state['added']==0
            if truth is not None:
                state['delta']=state['ari']-adjusted_rand_score(truth,base)
            summary.append(dict(role=role,method=name,split_groups=len(chosen),**state))
        output.to_csv(DEST/f'{role}_predictions.csv')
    pd.DataFrame(summary).to_csv(DEST/'evaluation.csv',index=False)
    pd.concat(boundaries_out,ignore_index=True).to_csv(DEST/'boundaries.csv',index=False)


if __name__=='__main__':
    with threadpool_limits(limits=2):
        main()
