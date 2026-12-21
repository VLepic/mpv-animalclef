"""Insert verified gallery photographs as reference nodes into masked lynx clustering."""
import json

import joblib
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from sklearn.metrics import adjusted_rand_score

from experiments import lynx_markov_flow as flow
from experiments import lynx_masked_partition as masked
from experiments.graphs import META, OUT
from experiments.pattern_clusters import audit
from experiments.salamander_full_parent import disagreements

DEST=OUT/'167_lynx_gallery_anchors'
MIX=OUT/'164_lynx_mixed_neighbours'


def select(gallery, ids, vectors):
    pos=ids.get_indexer(gallery.index)
    assert pos.min()>=0 and gallery.identity.notna().all()
    v=np.where(vectors['valid'][pos,None],vectors['body'][pos],vectors['whole'][pos]).astype(float)
    ref=[]
    for animal,group in gallery.groupby('identity'):
        visible=group[group.orientation.isin(['left','right'])]
        sides=visible.groupby('orientation') if len(visible) else [('remaining',group)]
        for side,part in sides:
            ix=gallery.index.get_indexer(part.index)
            x=v[ix]
            center=x.mean(axis=0)
            first=int(np.argmax(x@center))
            ref.append(dict(image_id=part.index[first],identity=animal,side=side,number=1))
            if len(x)>1:
                sim=x@x[first]
                sim[first]=np.inf
                second=int(np.argmin(sim))
                ref.append(dict(image_id=part.index[second],identity=animal,side=side,number=2))
    refs=pd.DataFrame(ref).set_index('image_id')
    assert refs.index.is_unique and refs.groupby('identity').size().max()<=4
    return refs


def compute(base, refs, ids, vectors, models, label):
    assert base.index.intersection(refs.index).empty
    q='query_'+base.astype(str)
    r='ref_'+(refs.identity.astype(str) if label else refs.index.astype(str).to_series(index=refs.index))
    combined=pd.concat([q,r])
    p=flow.probability(combined,ids,vectors,models)
    all_labels=fcluster(linkage(1-p,method='average'),.7,criterion='distance')
    query=squareform(p)[:len(q),:len(q)]
    restricted=fcluster(linkage(1-squareform(query,checks=False),method='average'),.7,criterion='distance')
    return all_labels[:len(q)],restricted


def main():
    with np.load(masked.DEST/'vectors.npz') as data:
        vectors=dict(data)
    ids=pd.Index(vectors.pop('ids'))
    models=joblib.load(masked.DEST/'pair_models.joblib')
    gallery=META[META.dataset.eq('LynxID2025') & META.role.eq('gallery')]
    frames={k:v for k,v in flow.panels().items() if k=='cal' or not k.startswith('cal')}
    for g in ('a','b'):
        for i in range(2):
            k=f'panel_{g}_mix{i}'
            d=pd.read_csv(MIX/f'{k}_predictions.csv').set_index('image_id')
            frames[k]=(d.parent84,d.parent135)
    results,reference,drop,checks=[],[],[],[]
    for name,(base,prior) in frames.items():
        print(name,flush=True)
        old=prior.to_numpy()
        original=flow.probability(base,ids,vectors,models)
        diff=disagreements(fcluster(linkage(1-original,method='average'),.7,criterion='distance'),old)
        assert not diff
        checks.append(dict(panel=name,differences=diff))
        avail=gallery[~gallery.index.isin(base.index)]
        selected=select(avail,ids,vectors)
        reference.append(selected.assign(panel=name,simulation='available').reset_index())
        proposed={}
        proposed['two_side'],proposed['density_only']=compute(base,selected,ids,vectors,models,True)
        proposed['one_side'],_=compute(base,selected[selected.number.eq(1)],ids,vectors,models,True)
        proposed['anonymous'],_=compute(base,selected,ids,vectors,models,False)
        truth=META.identity.loc[base.index]
        if truth.notna().all():
            hidden=avail[~avail.identity.isin(truth)]
            anchors=select(hidden,ids,vectors)
            assert set(anchors.identity).isdisjoint(truth)
            reference.append(anchors.assign(panel=name,simulation='hidden').reset_index())
            proposed['hidden'],_=compute(base,anchors,ids,vectors,models,True)
        frame=base.to_frame('parent84')
        frame['parent135']=old
        for method,pred in proposed.items():
            frame[method]=pred
            total=audit(old,pred,None)
            for cohort,mask in [('known',truth.notna()),('outside_gallery',truth.notna() & ~truth.isin(gallery.identity))]:
                mask=mask.to_numpy()
                row=dict(panel=name,method=method,cohort=cohort,known=int(mask.sum()),
                         full_added=total['added'],full_removed=total['removed'])
                if mask.any():
                    y=truth.to_numpy()[mask]
                    before,after=old[mask],pred[mask]
                    info=audit(before,after,y)
                    delta=info['ari']-adjusted_rand_score(y,before)
                    row.update(**info,delta=delta,macro_delta=delta/4)
                    if method=='two_side' and cohort=='known':
                        for animal in np.unique(y):
                            z=y!=animal
                            d=adjusted_rand_score(y[z],after[z])-adjusted_rand_score(y[z],before[z])
                            drop.append(dict(panel=name,omitted=animal,delta=d))
                results.append(row)
        frame.to_csv(DEST/f'{name}_predictions.csv')
    pd.concat(reference).to_csv(DEST/'references.csv.gz',index=False)
    pd.DataFrame(checks).to_csv(DEST/'reproduction.csv',index=False)
    pd.DataFrame(drop).to_csv(DEST/'leave_one_out.csv',index=False)
    stats=pd.DataFrame(results)
    stats.to_csv(DEST/'evaluation.csv',index=False)
    prim=stats[(stats.method=='two_side') & (stats.cohort=='known')].set_index('panel')
    mixed=prim[prim.index.str.contains('_mix')]
    group=mixed.groupby(mixed.index.str[:7]).delta.mean()
    assert len(group)==2
    passes=(prim.loc[['mixed','full_capped','unseen'],'delta'].gt(0).all() and
            prim.loc[['panel_a','panel_b'],'delta'].mean()>0 and group.gt(0).all() and
            prim.at['test','full_added']+prim.at['test','full_removed']>0)
    (DEST/'decision.json').write_text(json.dumps({'qualified_for_anchor_sensitivity_check':bool(passes)},indent=2)+'\n')
    print(prim[['delta','full_added','full_removed']].to_string(),flush=True)


if __name__=='__main__':
    main()
