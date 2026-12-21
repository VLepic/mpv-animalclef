"""Transfer fixed season-cluster additions to full reconstructed competition baselines."""
import argparse
import json

import numpy as np
import pandas as pd

from experiments import turtle_seasons as seasons
from experiments.turtle_parent import evaluate
from experiments.turtle_shadow_parent import DEST


def prepare(extra=None):
    rows,banks=seasons.load()
    test=rows.index[rows.split.eq('test')]
    profile=rows.loc[test].groupby('date').size().to_numpy()
    train=[seasons.sample(rows,2010,2016,profile,71_000+s) for s in range(4)]
    models=seasons.fit_models(rows,banks,train)
    rules=json.loads((seasons.DEST/'settings.json').read_text())['full']
    common=pd.read_csv(seasons.DEST.parent/'60_species_lora/turtle/common_clusters.csv')
    if extra is None:
        destination=DEST
        panels={'test':test,'common':pd.Index(common.image_id)}
        for role in ('2019_20','2021_22'):
            panels[role]=pd.Index(pd.read_csv(DEST/f'{role}_photos.csv').image_id)
    else:
        destination,panels=extra
    for role,ids in panels.items():
        _,image,calendar=seasons.features(rows,banks,ids)
        store={'image_id':ids.to_numpy()}
        for name,x,model in zip(('image','calendar'),(image,calendar),models,strict=True):
            sim=seasons.sim_matrix(model.predict_proba(x)[:,1],len(ids))
            store[name]=seasons.labels(seasons.tree(sim),rules[name])
            if name=='calendar':store['prob']=sim
            if role=='test':
                previous=pd.read_csv(seasons.DEST/f'test_{name}_full.csv').set_index('image_id')
                assert np.array_equal(store[name],previous.loc[ids].after)
        np.savez(destination/f'{role}_season.npz',**store)


def combine(base,visual,season,prob,independent):
    p=base.copy()
    groups=[(label,np.asarray(g)) for label,g in base.groupby(base,sort=True).indices.items()]
    choices=[]
    for i,(first,a) in enumerate(groups):
        for second,b in groups[i+1:]:
            n=len(a)*len(b)
            if n>36:continue
            matches=season[a,None]==season[b]
            count=int(matches.sum())
            if 3*count<2*n:continue
            confirmed=matches & (visual[a,None]==visual[b])
            ca,cb=np.where(confirmed)
            if not len(ca):continue
            if independent and min(len(a),len(b))>1:
                if not any(np.any((ca!=x)&(cb!=y)) for x,y in zip(ca,cb)):
                    continue
            strength=float(np.max(prob[a[ca],b[cb]]))
            choices.append((count/n,len(ca),strength,first,second,n))
    used=set()
    accepted=[]
    for share,confirm,score,one,two,edges in sorted(choices,reverse=True):
        if one in used or two in used:continue
        used.update((one,two))
        p.loc[base.eq(two)]=one
        accepted.append(dict(first=one,second=two,calendar_share=share,confirm=confirm,score=score,edges=edges))
    return p,pd.DataFrame(accepted,columns=['first','second','calendar_share','confirm','score','edges'])


def main():
    rows=seasons.graphs.META
    stats=[]
    for role in ('2019_20','2021_22','common','test'):
        previous={}
        with np.load(DEST/f'{role}_season.npz') as data:
            ids=pd.Index(data['image_id'],name='image_id')
            visual,season,prob=(data[k] for k in ('image','calendar','prob'))
        if role=='common':
            old=seasons.DEST.parent/'60_species_lora/turtle/common_clusters.csv'
            base=pd.read_csv(old).set_index('image_id').loc[ids].adapted_corrected.astype(str)
        elif role=='test':
            base=pd.read_csv(seasons.PARENT).set_index('image_id').loc[ids].cluster
        else:
            parent=pd.read_csv(DEST/f'{role}_parent.csv').set_index('image_id').loc[ids]
            base=parent.base.astype(str)
            previous={col:parent[col].astype(str) for col in ('F','hardnet1','hardnet2')}
        truth=None if role=='test' else rows.loc[ids].identity
        preds={**previous,'base':base,'image':pd.Series(visual,index=ids),'calendar':pd.Series(season,index=ids)}
        for name,strict in [('majority',False),('independent',True)]:
            preds[name],audit=combine(base,visual,season,prob,strict)
            audit.to_csv(DEST/f'{role}_{name}_merges.csv',index=False)
        frame=pd.DataFrame(preds)
        frame.to_csv(DEST/f'{role}_groups.csv',index_label='image_id')
        for name,p in preds.items():
            stats.append(dict(method=name,**evaluate(role,0,base,p,truth)))
    frame=pd.DataFrame(stats)
    frame.to_csv(DEST/'evaluation.csv',index=False)
    print(frame[frame.method.isin(['majority','independent','calendar'])][['era','method','delta','added','correct_added','removed','wrong_removed','min_leave_one_id']].to_string(index=False),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--prepare',action='store_true')
    if parser.parse_args().prepare:prepare()
    else:main()
