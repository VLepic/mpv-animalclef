"""Move one same-flank lynx only with measured source contradiction and independent destination witnesses."""
import hashlib
import json
from itertools import combinations

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiments.lynx_patch_matching import run as patch
from experiments.graphs import META,OUT
from experiments import lynx_verified_small_merges as frozen
from experiments.lynx_merge_ari_transfer_panels import DEST as FRESH,NAMES

DEST=OUT/'193_lynx_two_sided_relocation'
HELD=(*frozen.HELD,*NAMES)
Q=(5,10,20)
K=(3,8,16)
ROOTS=('original','after189')
COLS=['one','two','image','weak','rank','margin','target_a','target_b','source_a','source_b','fur']
PAIR=['a','b','action','known','right','animal']
MODES=('two_sided','direct_fur')
EPS=1e-12


def load_inputs(name):
    if name in NAMES:
        f=frozen.read(FRESH/f'{name}_predictions.csv')
        base=f.parent63
        local=pd.read_csv(FRESH/f'{name}_local_pairs.csv')
    else:
        f=frozen.read(frozen.DEST/f'{name}_predictions.csv')
        base=f.original
        local=frozen.inputs(name)[2]
    return pd.DataFrame({'original':base,'after189':f.main}),local


class Coat:
    def __init__(self):
        with np.load(frozen.SPATIAL/'spatial.npz') as data:
            self.ids=pd.Index(data['ids'])
            device='cuda' if torch.cuda.is_available() else 'cpu'
            self.device=device
            self.v={k:torch.nn.functional.normalize(torch.as_tensor(data[k],dtype=torch.float32,device=device),dim=-1)
                    for k in ('region','residual','body')}
            self.mass=data['mass'].astype('f')
        self.orient=META.orientation.loc[self.ids].fillna('').to_numpy()
        with np.load(frozen.BODY/'vectors.npz') as data:
            pos=pd.Index(data['ids']).get_indexer(self.ids)
            assert pos.min()>=0
            self.miew=data['adapted'][pos].astype('f')
            self.valid=data['valid'][pos].astype(bool)
        self.miew/=np.maximum(np.linalg.norm(self.miew,axis=1,keepdims=True),1e-8)

    def features(self,u,v):
        def vec(key,region=None):
            data=self.v[key] if region is None else self.v[key][:,region,:]
            return (data[u] @ data[v].T).cpu().numpy()
        cover=(self.mass[u,None,:]>=2)&(self.mass[v]>=2)
        count=cover.sum(axis=2)
        valid=(count>=3)&(self.orient[u,None]==self.orient[v])&np.isin(self.orient[u,None],['left','right'])
        valid&=u[:,None]!=v
        out=[]
        for key in ('region','residual'):
            c=np.stack([vec(key,i) for i in range(6)],axis=2)
            out.append(np.where(cover,c,0).sum(axis=2)/np.maximum(count,1))
            out.append(np.partition(np.where(cover,c,np.inf),1,axis=2)[:,:,1])
            if key=='residual':
                out.append(((c>0)&cover).sum(axis=2)/np.maximum(count,1))
        out.append(vec('body'))
        return np.stack(out,axis=-1),valid

    def train(self,training):
        ids=np.sort(np.unique(training))
        u=self.ids.get_indexer(ids)
        assert u.min()>=0
        data,valid=self.features(u,u)
        i,j=np.where(np.triu(valid,1))
        t=META.identity.loc[ids].to_numpy()
        f=pd.DataFrame({'i':i,'j':j,'x':np.minimum(t[i],t[j]),'y':np.maximum(t[i],t[j])})
        rng=np.random.default_rng(193)
        pick=np.concatenate([rng.choice(v,min(200,len(v)),replace=False) for v in f.groupby(['x','y']).indices.values()])
        i,j=i[pick],j[pick]
        target=t[i]==t[j]
        fit=data[i,j]
        self.model=make_pipeline(StandardScaler(),LogisticRegression(C=.3,max_iter=400)).fit(fit,target)
        self.features_definition=['mean_region','second_lowest_region','mean_residual','second_lowest_residual','positive_residual_fraction','body_cosine']
        p=self.model.predict_proba(fit)[:,1]
        self.high=float(np.median(p[target]))
        self.low={q:float(np.percentile(p[target],q)) for q in Q}
        audit=dict(training_images=len(ids),training_animals=len(set(t)),available_pairs=len(f),
                   positive_trained=int(target.sum()),negative_trained=int((~target).sum()),
                   high=self.high,low=self.low,features=self.features_definition)
        (DEST/'appearance.json').write_text(json.dumps(audit,indent=2)+'\n')
        joblib.dump(self.model,DEST/'regional_model.joblib')

    def make(self,indices):
        allpos=self.ids.get_indexer(indices)
        assert allpos.min()>=0
        self.query_ids=pd.Index(indices)
        n=len(indices)
        self.pattern=np.full((n,n),np.nan,dtype='f')
        for s in range(0,n,96):
            e=min(n,s+96)
            data,valid=self.features(allpos[s:e],allpos)
            self.pattern[s:e][valid]=self.model.predict_proba(data[valid])[:,1]
        assert np.allclose(self.pattern,self.pattern.T,atol=2e-5,equal_nan=True)
        self.pattern=(self.pattern+self.pattern.T)/2
        self.v.clear()


def pair_lists(chosen,base,ids,truth):
    pred=base.copy()
    rows=[]
    for r in chosen.itertuples():
        i=r.image
        assert pred[i]==r.one
        pred[i]=r.two
        for group,action in ((r.one,'remove'),(r.two,'add')):
            for j in np.flatnonzero(base==group):
                if i==j:
                    continue
                known=bool(pd.notna(truth[i]) and pd.notna(truth[j]))
                right=(bool(truth[i]==truth[j])==(action=='add')) if known else None
                a,b=sorted((ids[i],ids[j]))
                rows.append((a,b,action,known,right,truth[i] if known and right else None))
    return pred,pd.DataFrame(rows,columns=PAIR)


def select(bids,low,k,mode):
    sel=bids[bids.weak.le(low)&bids['rank'].eq(k)]
    if mode=='direct_fur':
        sel=sel[sel.fur.eq(True)]
    sel=sel.sort_values(['margin','image','two'],ascending=[False,True,True]).drop_duplicates('image')
    busy=set()
    keep=[]
    for row in sel.itertuples():
        if row.one not in busy and row.two not in busy:
            keep.append(row.Index)
            busy.update([row.one,row.two])
    return sel.loc[keep]


class Panel:
    def __init__(self,name,roots,local,model,root,geo_cut,source_limit=25):
        self.name,self.root=name,root
        ids=roots.index
        self.ids=ids.to_numpy()
        self.base=pd.factorize(roots[root])[0]
        self.truth=META.identity.loc[ids].to_numpy()
        self.known=pd.notna(self.truth)
        self.ari0=self.ari(self.base)
        pos=model.query_ids.get_indexer(ids)
        bankpos=model.ids.get_indexer(ids)
        sim=model.pattern[np.ix_(pos,pos)]
        miew=model.miew[bankpos] @ model.miew[bankpos].T
        views=model.orient[bankpos]
        valid=model.valid[bankpos]
        same=(views[:,None]==views)&np.isin(views[:,None],['left','right'])&(valid[:,None]&valid)
        miew[~same]=-np.inf
        geom=np.zeros_like(same)
        vals=np.log1p(local.lg.astype(float))+.25*np.log1p(local.hardnet_10.astype(float))
        strong=local[vals>=geo_cut]
        geom[strong.i,strong.j]=geom[strong.j,strong.i]=True
        group=self.base
        external=np.where((group[:,None]!=group)&same,miew,-np.inf)
        order=np.argsort(-external,axis=1,kind='stable')[:,:max(K)]
        rank=np.full(external.shape,999,dtype='int16')
        rank[np.arange(len(ids))[:,None],order]=np.arange(1,max(K)+1)
        rank[~np.isfinite(external)]=999
        members=[np.flatnonzero(group==g) for g in range(group.max()+1)]
        sizes=np.bincount(group)
        feats=[]
        stages=[]
        for i in range(len(ids)):
            own=group[i]
            if not (3<=sizes[own]<=source_limit and same[i,i]):
                continue
            src=members[own]
            others=src[src!=i]
            measured=others[same[i,others]&np.isfinite(sim[i,others])]
            row=dict(image=int(ids[i]),source=own,source_size=len(src),two_measured=len(measured)>=2,
                     strong_core=False,measured_conflict=False,veto_source=False,two_targets=False,reciprocal=False,
                     positive_local_source=False,positive_region_source=False,negative_truth_known=False,
                     both_actual_mismatches=False,actual_core_same=False,any_target=False,any_reciprocal=False,
                     reach_known_clean=False,reach_known_measurable=False)
            stages.append(row)
            dests=np.flatnonzero((sizes>=2)&(sizes<=12))
            own_match=miew[i,others].max()
            witnesses=np.flatnonzero((group!=own)&(sizes[group]>=2)&(sizes[group]<=12)&(sim[i]>=model.high)&(miew[i]>own_match))
            row['any_target']=np.unique(group[witnesses],return_counts=True)[1].max(initial=0)>=2
            reciprocal=witnesses[rank[witnesses,i]<=max(K)]
            row['any_reciprocal']=np.unique(group[reciprocal],return_counts=True)[1].max(initial=0)>=2
            if self.known[src].all() and (self.truth[i]!=self.truth[others]).all():
                for g in dests:
                    if g!=own and self.known[members[g]].all() and (self.truth[members[g]]==self.truth[i]).all():
                        target=members[g]
                        if same[i,others].sum()>=2 and same[i,target].sum()>=2:
                            row['reach_known_clean']=True
                            if len(measured)>=2 and np.isfinite(sim[i,target]).sum()>=2:
                                row['reach_known_measurable']=True
                            break
            if len(measured)<2:
                continue
            aa,bb=np.triu_indices(len(measured),1)
            u,v=measured[aa],measured[bb]
            cohere=sim[u,v]>=model.high
            if not cohere.any():
                continue
            row['strong_core']=True
            u,v=u[cohere],v[cohere]
            worst=np.maximum(sim[i,u],sim[i,v])
            w=np.argmin(worst)
            weak=worst[w]
            if weak>model.low[20]:
                continue
            row['measured_conflict']=True
            a,b=u[w],v[w]
            row['negative_truth_known']=self.known[[i,a,b]].all()
            if row['negative_truth_known']:
                row['actual_core_same']=self.truth[a]==self.truth[b]
                row['both_actual_mismatches']=self.truth[i]!=self.truth[a] and self.truth[i]!=self.truth[b]
            row['positive_local_source']=geom[i,others].any()
            row['positive_region_source']=np.any(sim[i,measured]>=model.high)
            if row['positive_local_source'] or row['positive_region_source']:
                row['veto_source']=True
                continue
            for g in np.unique(group[witnesses]):
                ws=witnesses[group[witnesses]==g]
                if len(ws)<2:
                    continue
                row['two_targets']=True
                for k in K:
                    back=ws[rank[ws,i]<=k]
                    if len(back)<2:
                        continue
                    row['reciprocal']=True
                    targets=back[np.lexsort((ids[back],-miew[i,back]))[:2]]
                    c,d=targets
                    feats.append((own,g,i,weak,k,float(miew[i,d]-own_match),c,d,a,b,bool(geom[i,c] or geom[i,d])))
        self.bids=pd.DataFrame(feats,columns=COLS)
        self.stages=pd.DataFrame(stages)
        self.ceiling=[]
        for i in np.flatnonzero(self.known):
            g=group[i]
            src=members[g]
            if sizes[g]<2 or not valid[i] or not same[i,i] or not self.known[src].all():
                continue
            rest=src[src!=i]
            if (self.truth[i]==self.truth[rest]).any():
                continue
            for dest in range(len(members)):
                tgt=members[dest]
                if dest==g or len(tgt)<2 or not self.known[tgt].all() or not (self.truth[tgt]==self.truth[i]).all():
                    continue
                self.ceiling.append(dict(panel=name,base=root,image=ids[i],source_size=len(src),target_size=len(tgt),
                    source_flank=int(same[i,rest].sum()),target_flank=int(same[i,tgt].sum()),target_group=dest,
                    source_group=g,animal=self.truth[i]))

    def ari(self,pred):
        return adjusted_rand_score(self.truth[self.known],pred[self.known]) if self.known.any() else np.nan

    def evaluate(self,chosen):
        pred,pairs=pair_lists(chosen,self.base,self.ids,self.truth)
        data=dict(moves=len(chosen),ari=self.ari(pred),base_ari=self.ari0)
        data['delta']=data['ari']-self.ari0
        for a in ('add','remove'):
            take=pairs[pairs.action.eq(a)]
            data[a]=len(take)
            data[a+'_known']=int(take.known.eq(True).sum())
            data[a+'_right']=int(take.right.eq(True).sum())
        truth_by_query=[]
        for r in chosen.itertuples():
            q=self.truth[r.image]
            involved=np.flatnonzero((self.base==r.one)|(self.base==r.two))
            if pd.notna(q) and self.known[involved].all():
                truth_by_query.append(bool((self.truth[(self.base==r.one)&(np.arange(len(self.ids))!=r.image)]!=q).all()
                                           and (self.truth[self.base==r.two]==q).all()))
        data.update(fully_known_moves=len(truth_by_query),completely_right_moves=sum(truth_by_query))
        if len(pairs):
            i,j=np.triu_indices(len(pred),1)
            old=self.base[i]==self.base[j]
            new=pred[i]==pred[j]
            assert ((~old)&new).sum()==data['add'] and (old&~new).sum()==data['remove']
        return data,pred,pairs


def calibrate(cases,model,mode):
    rows,choices=[],[]
    for q in Q:
        for k in K:
            pairs,gains=[],[]
            for name in frozen.CAL:
                for root in ROOTS:
                    p=cases[name,root]
                    c=select(p.bids,model.low[q],k,mode)
                    data,_,edits=p.evaluate(c)
                    pairs.append(edits)
                    gains.append(data['delta'])
            u=pd.concat(pairs,ignore_index=True).drop_duplicates(['a','b','action'])
            row=dict(method=mode,q=q,k=k,worst_delta=min(gains),animals=u.loc[u.action.eq('add')&u.right.eq(True),'animal'].nunique())
            for action in ('add','remove'):
                z=u[u.action.eq(action)]
                row[action]=len(z)
                row[action+'_right']=int(z.right.eq(True).sum())
            ok=row['animals']>=3 and row['add_right']>=.9*row['add'] and row['remove_right']>=.9*row['remove'] and min(gains)>=-EPS
            row['eligible']=ok
            rows.append(row)
            if ok:
                good=row['add_right']+row['remove_right']
                choices.append((good,good-row['add']-row['remove'],-q,-k))
    return ([-max(choices)[2],-max(choices)[3]] if choices else None),rows


def run():
    roots,locals_={},{}
    for name in (*frozen.TRAIN,*frozen.CAL,*HELD,'test'):
        roots[name],locals_[name]=load_inputs(name)
    true_names=lambda group:set().union(*[set(META.identity.loc[roots[name].index].dropna()) for name in group])
    assert true_names(frozen.TRAIN).isdisjoint(true_names(frozen.CAL))
    assert true_names((*frozen.TRAIN,*frozen.CAL)).isdisjoint(true_names(HELD))
    model=Coat()
    model.train(np.concatenate([roots[n].index for n in frozen.TRAIN]))
    everything=np.unique(np.concatenate([roots[n].index for n in (*frozen.CAL,*HELD,'test')]))
    model.make(everything)
    confirmed=frozen.competition()
    manifest=json.loads((FRESH/'manifest.json').read_text())
    path=FRESH/manifest['filename']
    assert hashlib.sha256(path.read_bytes()).hexdigest()==manifest['sha256']
    for root,arch in zip(ROOTS,[confirmed,frozen.read(path)],strict=True):
        assert adjusted_rand_score(roots['test'][root],arch.cluster.loc[roots['test'].index])==1
    geom=json.loads((patch.DEST/'lightglue_metrics.json').read_text())['lightglue_plus_hardnet_10']['threshold']
    cases={(n,r):Panel(n,roots[n],locals_[n],model,r,geom) for n in frozen.CAL for r in ROOTS}
    settings,grid={},[]
    for mode in MODES:
        settings[mode],rows=calibrate(cases,model,mode)
        grid.extend(rows)
    pd.DataFrame(grid).to_csv(DEST/'calibration.csv',index=False)
    (DEST/'cuts.json').write_text(json.dumps(settings,indent=2)+'\n')
    print('locked',settings,flush=True)
    for n in (*HELD,'test'):
        for r in ROOTS:
            cases[n,r]=Panel(n,roots[n],locals_[n],model,r,geom)
    all_scores,edits,stages,moves,leave=[],[],[],[],[]
    for (name,root),p in cases.items():
        stages.append(p.stages.assign(panel=name,base=root))
        ff=pd.DataFrame({'base':p.base},index=pd.Index(p.ids,name='image_id'))
        for mode in (*MODES,'two_sided_fixed','direct_fur_fixed'):
            base_mode=mode.replace('_fixed','')
            active=(20,16) if mode.endswith('_fixed') else settings[mode]
            selected=select(p.bids,model.low[active[0]],active[1],base_mode) if active else p.bids.iloc[:0]
            s,pred,pairs=p.evaluate(selected)
            ctx=dict(panel=name,base=root,method=mode)
            all_scores.append(s|ctx)
            edits.append(pairs.assign(**ctx))
            ff[mode]=pred
            if len(selected):
                v=selected.copy()
                for key in ('image','target_a','target_b','source_a','source_b'):
                    v[key]=p.ids[v[key].to_numpy(int)]
                moves.append(v.assign(**ctx))
            if p.known.any():
                for y in np.unique(p.truth[p.known]):
                    take=p.known & (p.truth!=y)
                    delta=adjusted_rand_score(p.truth[take],pred[take])-adjusted_rand_score(p.truth[take],p.base[take]) if len(selected) else 0.
                    leave.append(dict(**ctx,excluded=y,delta=delta))
        ff.to_csv(DEST/f'{name}_{root}_predictions.csv')
    scores=pd.DataFrame(all_scores)
    scores.to_csv(DEST/'evaluation.csv',index=False)
    all_edits=pd.concat(edits,ignore_index=True)
    all_edits.to_csv(DEST/'edits.csv.gz',index=False)
    pd.concat(stages,ignore_index=True).to_csv(DEST/'queries.csv.gz',index=False)
    bounds=[row for p in cases.values() for row in p.ceiling]
    pd.DataFrame(bounds,columns=['panel','base','image','source_size','target_size','source_flank','target_flank',
                                 'target_group','source_group','animal']).to_csv(DEST/'known_clean_opportunities.csv',index=False)
    table=pd.concat(moves,ignore_index=True) if moves else pd.DataFrame(columns=[*COLS,'panel','base','method'])
    table.to_csv(DEST/'moves.csv',index=False)
    pd.DataFrame(leave).to_csv(DEST/'leave_one_out.csv',index=False)
    out=[]
    for root in ROOTS:
        for mode in (*MODES,'two_sided_fixed','direct_fur_fixed'):
            data=scores[(scores.base==root)&(scores.method==mode)].set_index('panel')
            test=data.loc['test']
            e=all_edits[(all_edits.base==root)&(all_edits.method==mode)&all_edits.panel.isin(HELD)&all_edits.known.eq(True)].drop_duplicates(['a','b','action'])
            z={a:dict(pairs=len(v:=e[e.action.eq(a)]),correct=int(v.right.eq(True).sum())) for a in ('add','remove')}
            good=all(v['pairs']>0 and v['correct']>=.9*v['pairs'] for v in z.values())
            ok=(not mode.endswith('_fixed') and bool(test.moves>0) and good and data.loc[['mixed','full_capped'],'delta'].gt(EPS).all()
                and data.loc[[*NAMES,*frozen.MIXED],'delta'].ge(-EPS).all())
            out.append(dict(base=root,method=mode,qualified=bool(ok),test_moves=int(test.moves),**z))
    (DEST/'decision.json').write_text(json.dumps(out,indent=2)+'\n')
    wide,widemoves,widepairs,widefunnel=[],[],[],[]
    for (name,root),primary in cases.items():
        p=Panel(name,roots[name],locals_[name],model,root,geom,source_limit=len(primary.ids))
        widefunnel.append(p.stages.assign(panel=name,base=root))
        for mode in MODES:
            sel=select(p.bids,model.low[20],16,mode)
            report,_,es=p.evaluate(sel)
            wide.append(dict(panel=name,base=root,method=mode,**report))
            widepairs.append(es.assign(panel=name,base=root,method=mode))
            v=sel.copy()
            for key in ('image','target_a','target_b','source_a','source_b'):
                v[key]=p.ids[v[key].to_numpy(int)]
            widemoves.append(v.assign(panel=name,base=root,method=mode))
    pd.DataFrame(wide).to_csv(DEST/'wide_source_evaluation.csv',index=False)
    pd.concat(widemoves,ignore_index=True).to_csv(DEST/'wide_source_moves.csv',index=False)
    pd.concat(widepairs,ignore_index=True).to_csv(DEST/'wide_source_edits.csv.gz',index=False)
    pd.concat(widefunnel,ignore_index=True).to_csv(DEST/'wide_source_queries.csv.gz',index=False)


if __name__=='__main__':
    run()
