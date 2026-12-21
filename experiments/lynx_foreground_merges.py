"""Replay real lynx merges and measure which correspondences fall on the animal."""
import json

import cv2
import numpy as np
import pandas as pd
import torch
from lightglue import LightGlue
from PIL import Image
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits

from experiments.hsu_reproduction.data import LYNX, OUTPUT, square
from experiments.hsu_reproduction.local import LocalEvidence
from experiments.hsu_reproduction.refine import stage_b_proposals
from experiments.hsu_reproduction.stage_a import embeddings, join, representative_proposals
from experiments.lynx_patch_matching import run as patch
from experiments import graphs
from experiments.lynx_shadow_parent import DEST as SHADOW, Subset, disagreements
from experiments.pattern_clusters import audit
from salamander.local import PaddedLightGlue

DEST=graphs.OUT/'86_lynx_foreground_merges'
STAGES=('A','F','final')


class Foreground:
    def __init__(self,rows,local,records):
        self.n=len(rows)
        self.flip=local.flip
        arrays=local.arrays
        readings=np.zeros(arrays['keypoints'].shape[:2],dtype=np.int8)
        valid_mask=np.zeros(len(readings),dtype=bool)
        for i,key in enumerate(rows.image_id.astype(str)):
            rec=records[key]
            if rec['status']!='sam_mask':
                continue
            with Image.open(patch.SEG/rec['mask_path']) as image:
                assert image.size==(rec['width'],rec['height'])
                mask=(np.asarray(square(image.convert('L'),512))>127).astype(np.uint8)
            # 1 outside the margin, 2 in the margin, 3 securely on the animal.
            inner=cv2.erode(mask,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5)))
            outer=cv2.dilate(mask,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7)))
            raster=1+outer+inner
            for idx,texture in ([(i,raster),(i+self.n,raster[:,::-1])] if self.flip else [(i,raster)]):
                count=arrays['counts'][idx]
                x,y=np.rint(arrays['keypoints'][idx,:count]).astype(int).clip(0,511).T
                readings[idx,:count]=texture[y,x]
                valid_mask[idx]=True
        self.flag=readings
        self.inner=(readings==3).sum(axis=1)
        self.valid_mask=valid_mask
        self.engine=PaddedLightGlue(arrays,model=LightGlue(features='sift',depth_confidence=-1,
                                    width_confidence=-1,flash=True,mp=False))

    def measure(self,pairs):
        output=[]
        for start in range(0,len(pairs),48):
            batch=pairs[start:start+48]
            a,b=batch.T.copy()
            if self.flip:
                b+=self.n
            prob,mapping=self.engine.probabilities(a,b)
            matched=prob.cpu().numpy()>.50
            first=self.flag[a]
            second=np.take_along_axis(self.flag[b],mapping.cpu().numpy(),axis=1)
            output.append(np.column_stack([self.valid_mask[a]&self.valid_mask[b],self.inner[a],self.inner[b],
                                          matched.sum(axis=1),((first>=2)&(second>=2)&matched).sum(axis=1),
                                          ((first==1)&(second==1)&matched).sum(axis=1)]))
        return np.concatenate(output) if output else np.empty((0,6),int)


def sources(role):
    if role in ('test','holdout'):
        with np.load(OUTPUT/'combined_k80_p512/partitions'/f'{LYNX}_{role}.npz') as saved:
            ids=pd.Index(saved['image_ids'].astype(int),name='image_id')
            stages=pd.DataFrame({k:saved[k] for k in ('A_HDBSCAN','A','F')},index=ids)
        final=pd.read_csv(SHADOW/f'{role}_predictions.csv',dtype={'base':str}).set_index('image_id').base
        stages['final']=final.loc[ids]
        root=OUTPUT
    else:
        stages=pd.read_csv(SHADOW/f'{role}_parent.csv').set_index('image_id')
        root=SHADOW
    rows=graphs.META.loc[stages.index].reset_index()
    rows.image_id=rows.image_id.astype(str)
    rows.orientation=rows.orientation.fillna('')
    pairs_path=patch.DEST/'competition/pair_scores.csv' if role=='test' else SHADOW/f'{role}_local_pairs.csv'
    return stages,rows,root,pd.read_csv(pairs_path)


def collect(role,stages,rows,root,direct,mirror,patch_pairs):
    miew=embeddings(LYNX,role,'miew_ft',rows,destination=root)
    a=representative_proposals(LYNX,miew,stages.A_HDBSCAN.to_numpy(),direct)
    b=stage_b_proposals(rows,stages.A.to_numpy(),miew,direct,mirror,80)
    cut=json.loads((patch.DEST/'lightglue_metrics.json').read_text())['lightglue_plus_hardnet_10']['threshold']
    score=np.log1p(patch_pairs.lg.astype(float))+.25*np.log1p(patch_pairs.hardnet_10)
    hard=patch_pairs[score>=cut]
    fore=[]
    for stage,prev,edges in [('A','A_HDBSCAN',a),('F','A',b),('final','F',
                                     list(hard[['i','j','lg']].itertuples(index=False,name=None)))]:
        before,after=stages[prev].to_numpy(),stages[stage].to_numpy()
        for i,j,count in edges:
            if before[i]==before[j] or after[i]!=after[j]:
                continue
            flipped=stage=='F' and rows.orientation[i]!=rows.orientation[j]
            # Direct counts in LocalEvidence were computed with the lower index first.
            if not flipped and i>j:
                i,j=j,i
            fore.append((stage,i,j,flipped,count))
    result=pd.DataFrame(fore,columns=['stage','i','j','flip','archive'])
    hardnet=dict(zip(zip(hard.i,hard.j,strict=True),hard.hardnet_10,strict=True))
    result['hardnet']=[hardnet.get((min(i,j),max(i,j)),0) if stage=='final' else 0
                       for stage,i,j in result[['stage','i','j']].itertuples(index=False,name=None)]
    return result


def lookups():
    m=graphs.META[graphs.META.dataset.eq(LYNX)]
    matrices={}
    for name,p,col in [('miew',graphs.OUT/'62_reference_gallery/lynx/miew.npz','vectors'),
                       ('lora',graphs.OUT/'60_species_lora/lynx/vectors.npz','adapted')]:
        with np.load(p) as data:
            pos=pd.Index(data['image_id']).get_indexer(m.index)
            assert (pos>=0).all()
            x=data[col][pos]
            x=x/np.linalg.norm(x,axis=1,keepdims=True).clip(1e-10)
            matrices[name]=x@x.T
    return m,matrices


def view_type(v,w):
    flank=np.isin(v,['left','right'])&np.isin(w,['left','right'])
    return np.where(flank,np.where(v==w,'same','opposite'),'other')


def thresholds(meta,matrices):
    split=pd.read_csv(graphs.ROOT/'experiments/lynx_pair_verifier/split.csv')
    train=meta[meta.identity.isin(split.loc[split.partition.isin(['train','cal']),'identity'])]
    tables=[]
    for ident,group in train.groupby('identity'):
        a,b=np.triu_indices(len(group),1)
        ix=meta.index.get_indexer(group.index)
        views=group.orientation.to_numpy()
        tables.append(pd.DataFrame(dict(ident=ident,view=view_type(views[a],views[b]),
                                       **{name:mat[ix[a],ix[b]] for name,mat in matrices.items()})))
    output={}
    for view,group in pd.concat(tables).groupby('view'):
        weight=1/group.groupby('ident').ident.transform('size').to_numpy()
        for name in matrices:
            values=group[name].to_numpy()
            order=np.argsort(values)
            output[(view,name)]=float(np.interp(.25,np.cumsum(weight[order])/weight.sum(),values[order]))
    pd.Series(output).rename_axis(['view','model']).to_csv(DEST/'quartiles.csv',header=['cut'])
    return output


def replay(stages,rows,evidence,role,meta,matrices,limits):
    i,j=evidence.i.to_numpy(),evidence.j.to_numpy()
    ids=stages.index
    idx=meta.index.get_indexer(ids)
    views=rows.orientation.to_numpy()
    evidence['view']=view_type(views[i],views[j])
    weak=np.ones(len(evidence),dtype=bool)
    for name,mat in matrices.items():
        evidence[name]=mat[idx[i],idx[j]]
        weak=weak&(evidence[name]<[limits[v,name] for v in evidence.view])
    evidence['background']=(evidence.valid.eq(1)&evidence.archive.eq(evidence.total)&
                            evidence.min_left.ge(12)&evidence.min_right.ge(12)&
                            evidence.outside.ge(20)&evidence.outside.ge(.8*evidence.total)&
                            evidence.inside.le(1)&evidence.hardnet.eq(0))
    evidence['weak']=weak
    truth=None if role=='test' else meta.loc[ids].identity.to_numpy()
    if truth is not None:evidence['correct_pair']=truth[i]==truth[j]
    evidence['image_a']=ids[i]
    evidence['image_b']=ids[j]
    evidence.to_csv(DEST/f'{role}_evidence.csv',index=False)
    results=[];predictions=pd.DataFrame({'base':stages.final})
    bg=evidence.background
    methods={'baseline':bg&False,'background':bg,'background_weak':bg&weak,
             'final_background':bg&evidence.stage.eq('final'),
             'final_background_weak':bg&weak&evidence.stage.eq('final')}
    for name,veto in methods.items():
        labels=stages.A_HDBSCAN.to_numpy()
        for stage in STAGES:
            edges=evidence[evidence.stage.eq(stage)&~veto]
            labels=join(labels,list(edges[['i','j','archive']].itertuples(index=False,name=None)))
            if name=='baseline':
                assert disagreements(labels,stages[stage].to_numpy())==0,(role,stage)
        if name=='baseline':
            continue
        # Keep the original label on the largest surviving component in each group.
        pred=stages.final.astype(str).copy()
        for old,positions in stages.groupby('final').indices.items():
            parts=labels[positions]
            if len(set(parts))<2:continue
            largest=pd.Series(parts).value_counts().index[0]
            pred.iloc[positions]=[str(old) if part==largest else f'{old}_srst86_{part}' for part in parts]
        stats=audit(stages.final.to_numpy(),pred.to_numpy(),truth)
        assert not stats['added']
        if truth is not None:stats['delta']=stats['ari']-adjusted_rand_score(truth,stages.final)
        results.append(dict(role=role,method=name,rejected=int(veto.sum()),**stats))
        predictions[name]=pred
    predictions.to_csv(DEST/f'{role}_predictions.csv')
    return results


def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    meta,matrices=lookups()
    limits=thresholds(meta,matrices)
    records={r['image_id']:r for r in json.loads((patch.SEG/'records.json').read_text())}
    out=[]
    for pool_name,roles in [('holdout',['holdout']),('mixed',['mixed','familiar','unseen']),('test',['test'])]:
        _,pool_rows,root,_=sources(pool_name)
        pool_ids=pd.Index(pool_rows.image_id)
        pools=[LocalEvidence(LYNX,pool_name,pool_rows,512,flip=f,destination=root) for f in (False,True)]
        combined=[]
        folders={}
        for role in roles:
            stages,rows,feature_root,local_pairs=sources(role)
            pos=pool_ids.get_indexer(rows.image_id)
            assert min(pos)>=0 and np.all(np.diff(pos)>0)
            e=collect(role,stages,rows,feature_root,Subset(pools[0],pos),Subset(pools[1],pos),local_pairs)
            e['pool_a']=pos[e.i];e['pool_b']=pos[e.j]
            combined.append(e.assign(role=role))
            folders[role]=(stages,rows)
        all_edges=pd.concat(combined,ignore_index=True)
        props=['valid','min_left','min_right','total','inside','outside']
        evidence=[]
        for is_flip,edges in all_edges.groupby('flip'):
            unique=edges[['pool_a','pool_b']].drop_duplicates()
            matcher=Foreground(pool_rows,pools[int(is_flip)],records)
            unique[props]=matcher.measure(unique.to_numpy())
            evidence.append(edges.merge(unique,on=['pool_a','pool_b'],validate='many_to_one'))
            del matcher
        for role,e in pd.concat(evidence).groupby('role'):
            stages,rows=folders[role]
            out.extend(replay(stages,rows,e.copy(),role,meta,matrices,limits))
            print(role,'edges',len(e),'differences',int(e.archive.ne(e.total).sum()),flush=True)
        del pools
    pd.DataFrame(out).to_csv(DEST/'evaluation.csv',index=False)


if __name__=='__main__':
    with threadpool_limits(limits=4,user_api='blas'):
        main()
