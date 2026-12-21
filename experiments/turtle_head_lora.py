"""Fit the turtle MegaDescriptor adapter on segmented heads, then validate cluster additions."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import normalize

from experiments import graphs, lora_data, lora_train
from experiments.shared_reference import union_once
from experiments.turtle_head_crops import DEST as HEADS, PANELS
from experiments.turtle_parent import evaluate

DEST=HEADS.parent/'74_turtle_head_lora'


def panels():
    rows=pd.concat([pd.read_csv(PANELS/k/'images.csv').assign(panel=k) for k in ('train','tune','holdout','test')],ignore_index=True)
    rows=rows.set_index('image_id')
    assert rows.index.is_unique and rows.dropna(subset='identity').groupby('identity').panel.nunique().max()==1
    masks=pd.concat([pd.read_csv(DEST/'train_masks.csv'),pd.read_csv(HEADS/'masks.csv')]).set_index('image_id')
    assert rows.index.difference(masks.index).empty
    rows['valid']=masks.valid
    rows['role']=rows.panel.replace({'train':'gallery','tune':'tuning'})
    rows['crop']=[HEADS/'heads'/f'{key}.npz' for key in rows.index]
    return rows.join(graphs.META[['orientation']])


def fit(rows):
    part=rows[rows.valid]
    cache=Path('/tmp/animalclef74-prefix')
    torch.set_num_threads(3)
    net=lora_data.backbone()
    lora_data.prepare('turtle',net,rows=part,target=DEST,folder=cache)
    del net
    torch.cuda.empty_cache()
    tune=part.index[part.panel.eq('tune')].to_numpy()
    lora_train.train('turtle',rows=part,folder=DEST,cache=cache,val_ids=tune)


def matrices(rows,ids,head,body):
    h=head.loc[ids].to_numpy()
    v=body.loc[ids].to_numpy()
    available=rows.loc[ids].valid.to_numpy()
    keep=available[:,None]&available
    score=h@h.T
    return {'head':np.where(keep,score,-2.),
            'head_and_body':np.where(keep,(score+v@v.T)/2,-2.)}


def selection(scores,labels):
    a,b=np.triu_indices(len(labels),1)
    truth=labels[a]==labels[b]
    results=[]
    for name,m in scores.items():
        s=m[a,b]
        ordered=pd.DataFrame({'score':s,'match':truth}).sort_values('score',ascending=False)
        total=ordered.match.cumsum()
        good=(total>=8)&(total/np.arange(1,len(s)+1)>=.99)&(ordered.score>-1.)&~ordered.score.duplicated(keep='last')
        cut=float(ordered.loc[good,'score'].min()) if good.any() else 1.01
        accepted=s>=cut
        results.append(dict(feature=name,ap=average_precision_score(truth,s),cut=cut,accepted=int(accepted.sum()),
                            true_accepted=int(truth[accepted].sum())))
    choice=max(results,key=lambda row:(row['true_accepted'],row['ap']))
    return results,choice


def evaluate_heads(rows):
    old=graphs.OUT/'60_species_lora/turtle'
    anchor=pd.read_csv(old/'common_clusters.csv').set_index('image_id').adapted_corrected.astype(str)
    common_calendar=pd.read_csv(HEADS/'holdout_calendar.csv').set_index('image_id').calendar
    groups=[('common',0,anchor,common_calendar)]
    for era in ('2019_20','2021_22','test'):
        for seed in range(1 if era=='test' else 4):
            part=pd.read_csv(graphs.OUT/'72_turtle_parent'/f'{era}_{seed}_groups.csv',dtype={'base':str}).set_index('image_id')
            groups.append((era,seed,part.base,part.calendar))
    with np.load(old/'vectors.npz') as data:
        body=pd.DataFrame(normalize(data['frozen']),index=data['image_id']).loc[rows.index]
    tune=rows.index[rows.panel.eq('tune')]
    trials,stats,pair_scores=[],[],[]
    selections={}
    with np.load(DEST/'vectors.npz') as data:
        for encoder in ('frozen','adapted'):
            head=pd.DataFrame(normalize(data[encoder]),index=data['image_id']).reindex(rows.index,fill_value=0)
            compare,rule=selection(matrices(rows,tune,head,body),rows.loc[tune].identity.to_numpy())
            trials.extend(dict(encoder=encoder,**d) for d in compare)
            selections[encoder]=rule
            for era,seed,base,calendar in groups:
                ids=base.index
                truth=None if era=='test' else rows.loc[ids].identity
                scores=matrices(rows,ids,head,body)
                sim=scores[rule['feature']]
                view=calendar.loc[ids].to_numpy()
                if truth is not None and seed==0:
                    a,b=np.triu_indices(len(ids),1)
                    same=truth.to_numpy()[a]==truth.to_numpy()[b]
                    for name,m in scores.items():
                        s=m[a,b]
                        cut=next(d['cut'] for d in compare if d['feature']==name)
                        chosen=s>=cut
                        pair_scores.append(dict(encoder=encoder,feature=name,era=era,ap=average_precision_score(same,s),
                                        cut=cut,accepted=int(chosen.sum()),tp=int(same[chosen].sum())))
                results=pd.DataFrame({'base':base})
                for method,score in [('direct',sim),('calendar',np.where(view[:,None]==view,sim,-2.))]:
                    p=pd.Series(union_once(base,score,rule['cut']),index=ids)
                    stats.append(dict(encoder=encoder,method=method,**evaluate(era,seed,base,p,truth)))
                    results[method]=p
                results.to_csv(DEST/f'{era}_{seed}_{encoder}.csv',index_label='image_id')
    pd.DataFrame(trials).to_csv(DEST/'tuning.csv',index=False)
    pd.DataFrame(pair_scores).to_csv(DEST/'pair_eval.csv',index=False)
    (DEST/'chosen.json').write_text(json.dumps(selections,indent=2)+'\n')
    result=pd.DataFrame(stats)
    result.to_csv(DEST/'evaluation.csv',index=False)
    print(result.groupby(['era','encoder','method'])[['delta','added','correct_added']].mean())


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--evaluate-only', action='store_true')
    args=parser.parse_args()
    rows=panels()
    if not args.evaluate_only: fit(rows)
    evaluate_heads(rows)
