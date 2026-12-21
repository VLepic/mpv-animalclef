"""Use high-confidence gallery conflicts to separate anchored salamanders in mixed groups."""
import json

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from sklearn.metrics import adjusted_rand_score

from experiments import graphs
from experiments.local_reference import load
from experiments.salamander_density_panels import DEST as DENSITY

DEST=graphs.OUT/'78_salamander_anchors'


def gallery_votes(rows,raw,query,refs):
    a,b=rows.index.get_indexer(query),rows.index.get_indexer(refs)
    assert min(a.min(),b.min())>=0 and query.intersection(refs).empty
    labels=rows.loc[refs].identity.to_numpy()
    order=np.argsort(labels,kind='stable')
    names,start=np.unique(labels[order],return_index=True)
    scores=np.maximum.reduceat(raw[np.ix_(a,b[order])],start,axis=1)
    best=scores.argmax(axis=1)
    strongest=scores[np.arange(len(query)),best]
    margin=strongest-np.partition(scores,-2,axis=1)[:,-2]
    return pd.DataFrame(dict(anchor=names[best],spots=strongest,margin=margin),index=query)


def split_query(rows,raw,block,decoys,seed):
    rng=np.random.default_rng(seed)
    refs=[]
    for _,g in rows.loc[block].groupby('identity',sort=True):
        if len(g)>=2 and rng.random()<.65:
            refs.append(rng.choice(g.index))
    own=pd.Index(refs)
    query=block.difference(own)
    return gallery_votes(rows,raw,query,decoys.union(own))


def calibrate(votes,rows):
    all_votes=pd.concat(votes)
    target=rows.loc[all_votes.index].identity.to_numpy()==all_votes.anchor.to_numpy()
    configs=[]
    for spots in (24,32,40,48,64,80):
        for margin in (0,8,16,24):
            keep=(all_votes.spots>=spots)&(all_votes.margin>=max(1,margin))
            right=target & keep
            n,good=int(keep.sum()),int(right.sum())
            identities=len(all_votes.index[right].unique())
            configs.append(dict(spots=spots,margin=margin,n=n,correct=good,unique_photos=identities))
    valid=[r for r in configs if r['unique_photos']>=8 and r['correct']>=.995*r['n']]
    chosen=max(valid,key=lambda r:(r['correct'],r['spots'],r['margin'])) if valid else {'spots':9999,'margin':9999}
    return (chosen['spots'],chosen['margin']),configs


def anchors(votes,rule):
    s,m=rule
    return votes.anchor.where((votes.spots>=s)&(votes.margin>=max(1,m)),'')


def pieces(keys,labels,raw,rows,minimum):
    n=len(keys)
    marks=labels.loc[keys].to_numpy()
    names=np.unique(marks[marks!=''])
    old=np.zeros(n,dtype=int)
    if len(names)<minimum:return old
    pos=rows.index.get_indexer(keys)
    _,component=connected_components(raw[np.ix_(pos,pos)]>=24,directed=False)
    groups=np.zeros(n,dtype=int)
    for c in np.unique(component):
        loc=component==c
        supported=np.unique(marks[loc & (marks!='')])
        if len(supported)>1:return old
        if len(supported):groups[loc]=1+np.searchsorted(names,supported[0])
    return groups


def tests(rows,bank,query,prior,seed):
    rng=np.random.default_rng(seed)
    outputs=[]
    grouped=prior.loc[query]
    for group,idx in grouped.groupby(grouped).groups.items():
        if len(idx)>=5:
            outputs.append(('density',str(group),pd.Index(idx)))
    raw_pos=rows.index.get_indexer(query)
    similarity=bank[np.ix_(raw_pos,raw_pos)]
    truth=rows.loc[query].identity
    for i in rng.choice(len(query),min(len(query),32),replace=False):
        nearest=np.argsort(-similarity[i],kind='stable')[:52]
        outputs.append(('nearest52',str(query[i]),query[nearest]))
    for name,ids in truth.groupby(truth).groups.items():
        if len(ids)>=5:outputs.append(('pure',str(name),pd.Index(ids)))
        if len(ids)>=3:
            ix=query.get_indexer(ids)
            maximum=similarity[ix].max(axis=0)
            maximum[ix]=-np.inf
            extra=query[np.argsort(-maximum,kind='stable')[:2]]
            outputs.append(('mostly_one',str(name),pd.Index(ids).append(extra)))
    return outputs


def main():
    rows,raw,banks=load()
    average=(banks[0]+banks[1])/2
    panels={};base={}
    for name in ('panel0','panel1'):
        with np.load(DENSITY/f'{name}_density.npz') as data:
            ids=pd.Index(data['image_id'],name='image_id')
            series=pd.Series(data['base'],index=ids)
        views=rows.loc[ids].orientation.eq('top')
        # Keep the query population for stress tests. Only originally all-dorsal groups
        # enter the natural-group audit, even after extracting reference photos.
        original_pure=views.groupby(series).all()
        mixed=~series.isin(original_pure.index[original_pure])
        different=pd.Series([f'individual_{key}' for key in ids],index=ids)
        base[name]=series.astype(str).where(~mixed,different)
        panels[name]=ids[views]
    votes={};settings={};cal_data=[];vlist=[]
    for i,name in enumerate(panels):
        other=panels[f'panel{1-i}']
        votes[name]=[split_query(rows,raw,panels[name],other,78_000+s) for s in range(6)]
    for name,items in [('panel0',votes['panel1']),('panel1',votes['panel0']),('test',votes['panel0']+votes['panel1'])]:
        settings[name],trace=calibrate(items,rows)
        cal_data.extend(dict(transfer_to=name,**r) for r in trace)
    (DEST/'rules.json').write_text(json.dumps(settings,indent=2)+'\n')
    pd.DataFrame(cal_data).to_csv(DEST/'calibration.csv',index=False)
    reports=[];dropped=[]
    for name,items in votes.items():
        for seed,v in enumerate(items):
            query=v.index
            marks=anchors(v,settings[name])
            truth=rows.loc[query].identity
            keep=marks.ne('')
            copy=v.assign(panel=name,seed=seed,accepted=keep,correct=v.anchor.eq(truth))
            vlist.append(copy)
            for kind,g,keys in tests(rows,average,query,base[name],78_100+seed):
                inds=np.triu_indices(len(keys),1)
                t=truth.loc[keys].to_numpy()
                for minimum in (2,3):
                    pred=pieces(keys,marks,raw,rows,minimum)
                    edited=pred[inds[0]]!=pred[inds[1]]
                    a,b=keys.to_numpy()[inds[0][edited]],keys.to_numpy()[inds[1][edited]]
                    correct=t[inds[0][edited]]!=t[inds[1][edited]]
                    reports.append(dict(panel=name,seed=seed,kind=kind,group=g,minimum=minimum,images=len(keys),
                                        distinct=truth.loc[keys].nunique(),seeds=marks.loc[keys][marks.loc[keys].ne('')].nunique(),
                                        removed=len(a),wrong_removed=int(correct.sum())))
                    if len(a):
                        dropped.append(pd.DataFrame(dict(panel=name,seed=seed,kind=kind,minimum=minimum,group=g,
                                             a=np.minimum(a,b),b=np.maximum(a,b),correct=correct)))
    pd.concat(vlist).to_csv(DEST/'gallery_votes.csv',index_label='image_id')
    pd.DataFrame(reports).to_csv(DEST/'control_groups.csv',index=False)
    if dropped:pd.concat(dropped).to_csv(DEST/'removed_pairs.csv',index=False)
    prior=pd.read_csv(graphs.OUT/'63_salamander_pattern/autonomous.csv').set_index('image_id').cluster
    dorsal=rows.orientation.eq('top')
    query=rows.index[rows.split.eq('test')&dorsal]
    v=gallery_votes(rows,raw,query,rows.index[rows.split.eq('train')&dorsal])
    marks=anchors(v,settings['test'])
    v.assign(accepted=marks.ne('')).to_csv(DEST/'test_votes.csv',index_label='image_id')
    test=prior.loc[rows.index[rows.split.eq('test')]]
    out=pd.DataFrame({'base':test})
    for minimum in (2,3):
        pred=test.copy()
        for g,keys in test.groupby(test).groups.items():
            if len(keys)<5 or not dorsal.loc[keys].all():continue
            c=pieces(pd.Index(keys),marks,raw,rows,minimum)
            biggest=np.bincount(c).argmax()
            pred.loc[keys]=[g if k==biggest else f'{g}_galerie78_{k}' for k in c]
        out[f'anchors{minimum}']=pred
    out.to_csv(DEST/'test_groups.csv',index_label='image_id')
    print(pd.DataFrame(reports).groupby(['panel','kind','minimum'])[['removed','wrong_removed']].sum(),flush=True)


if __name__=='__main__':main()
