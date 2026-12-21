"""Calibrate head correspondences on separate identities and audit changes to clusters."""
import argparse
import json

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from experiments import turtle_seasons as seasons
from experiments.shared_reference import union_once
from experiments.turtle_head_crops import DEST, PANELS
from experiments.turtle_parent import evaluate


def archive_calendar():
    rows,banks=seasons.load()
    test=rows.index[rows.split.eq('test')]
    profile=rows.loc[test].groupby('date').size().to_numpy()
    episodes=[seasons.sample(rows,2010,2016,profile,71_000+s) for s in range(4)]
    _,model=seasons.fit_models(rows,banks,episodes)
    rules=json.loads((seasons.DEST/'settings.json').read_text())
    ids=pd.Index(pd.read_csv(PANELS/'holdout/images.csv').image_id)
    _,_,x=seasons.features(rows,banks,ids)
    sim=seasons.sim_matrix(model.predict_proba(x)[:,1],len(ids))
    pred=seasons.labels(seasons.tree(sim),rules['full']['calendar'])
    pd.Series(pred,index=ids,name='calendar').to_csv(DEST/'holdout_calendar.csv')


def threshold(score,truth,target):
    results=[]
    for cut in range(1,int(score.max())+1):
        chosen=score>=cut
        tp=int(truth[chosen].sum())
        n=int(chosen.sum())
        results.append((cut,tp,n-tp))
        if tp>=5 and tp>=target*n:
            return cut,results
    return int(score.max()+1),results


def main():
    rows=seasons.graphs.META
    base_dir=DEST.parent/'72_turtle_parent'
    anchor=pd.read_csv(DEST.parent/'60_species_lora/turtle/common_clusters.csv').set_index('image_id').adapted_corrected.astype(str)
    common_calendar=pd.read_csv(DEST/'holdout_calendar.csv').set_index('image_id').calendar
    panels=[('common',0,anchor,common_calendar)]
    for era in ('2019_20','2021_22','test'):
        for seed in range(1 if era=='test' else 4):
            part=pd.read_csv(base_dir/f'{era}_{seed}_groups.csv',dtype={'base':str}).set_index('image_id')
            panels.append((era,seed,part.base,part.calendar))
    matrices={}
    cutoffs={}
    direct=[]
    for role in ('tune','holdout','test'):
        pairs=pd.read_csv(DEST/f'{role}_pairs.csv')
        ids=pd.Index(pd.read_csv(PANELS/role/'images.csv').image_id)
        a,b=ids.get_indexer(pairs.a),ids.get_indexer(pairs.b)
        assert np.array_equal(np.stack((a,b)),np.asarray(np.triu_indices(len(ids),1)))
        m=np.zeros((len(ids),len(ids)),dtype='int16')
        m[a,b]=m[b,a]=pairs.evidence
        matrices[role]=pd.DataFrame(m,index=ids,columns=ids)
        if role=='test':continue
        identity=rows.loc[ids].identity.to_numpy()
        truth=identity[a]==identity[b]
        if role=='tune':
            for name,target in [('head',1.),('season_head',.99)]:
                cut,trace=threshold(pairs.evidence.to_numpy(),truth,target)
                cutoffs[name]=cut
                pd.DataFrame(trace,columns=['cut','true_pairs','wrong_pairs']).to_csv(DEST/f'tune_{name}.csv',index=False)
        for name,cut in cutoffs.items():
            good=pairs.evidence>=cut
            direct.append(dict(role=role,method=name,domain='all',pairs=len(pairs),true_pairs=int(truth.sum()),
                ap=average_precision_score(truth,pairs.evidence),accepted=int(good.sum()),tp=int(truth[good].sum()),cut=cut))
        reference=pd.read_csv(PANELS/role/'scores.csv')
        l,r=ids.get_indexer(reference.image_a),ids.get_indexer(reference.image_b)
        assert np.all(l>=0) and np.all(r>=0)
        labels=identity[l]==identity[r]
        for name,score in [('body',np.minimum(reference.patch6,reference.patch10)),('head',m[l,r])]:
            direct.append(dict(role=role,method=name,domain='body_shortlist',pairs=len(reference),true_pairs=int(labels.sum()),
                               ap=average_precision_score(labels,score)))
    pd.DataFrame(direct).to_csv(DEST/'direct.csv',index=False)
    (DEST/'cuts.json').write_text(json.dumps(cutoffs,indent=2)+'\n')
    stats=[]
    for era,seed,base,calendar in panels:
        matrix=matrices['test' if era=='test' else 'holdout'].loc[base.index,base.index].to_numpy()
        season=calendar.loc[base.index].to_numpy()
        labs=None if era=='test' else rows.loc[base.index].identity
        store=pd.DataFrame({'before':base})
        for name,cut in cutoffs.items():
            support=matrix if name=='head' else np.where(season[:,None]==season,matrix,0)
            pred=pd.Series(union_once(base,support,cut),index=base.index)
            store[name]=pred
            stats.append(dict(method=name,**evaluate(era,seed,base,pred,labs)))
        store.to_csv(DEST/f'{era}_{seed}_changes.csv',index_label='image_id')
    frame=pd.DataFrame(stats)
    frame.to_csv(DEST/'evaluation.csv',index=False)
    print(frame.groupby(['era','method'])[['delta','added','correct_added','beneficiaries']].mean())


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--prepare-calendar',action='store_true')
    if parser.parse_args().prepare_calendar: archive_calendar()
    else: main()
