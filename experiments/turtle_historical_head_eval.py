"""Compare frozen and independently trained turtle head encoders across years."""
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, normalize
from threadpoolctl import threadpool_limits

from experiments.graphs import OUT
from experiments.turtle_historical_head_lora import DEST
from experiments.turtle_scute_data import DEST as SCUTES, sources
from experiments.turtle_scute_eval import run, truth

HEADS = ('frozen','previous','historical')


def representations(keys):
    matrices = {}
    with np.load(DEST/'vectors.npz') as data:
        ids = pd.Index(data['image_id'])
        loc = ids.get_indexer(keys)
        valid = loc>=0
        for field,name in [('frozen','frozen'),('adapted','historical')]:
            bank = np.zeros((len(keys),data[field].shape[1]),np.float32)
            bank[valid] = normalize(data[field][loc[valid]])
            matrices[name] = bank@bank.T
    with np.load(DEST/'previous_vectors.npz') as data:
        assert np.array_equal(data['image_id'],ids)
        bank[valid] = normalize(data['adapted'][loc[valid]])
        matrices['previous'] = bank@bank.T
    for name,path,field in [('miew',OUT/'62_reference_gallery/turtle/miew.npz','vectors'),
                            ('lora',OUT/'60_species_lora/turtle/vectors.npz','adapted')]:
        with np.load(path) as data:
            pos = pd.Index(data['image_id']).get_indexer(keys)
            assert pos.min()>=0
            features = normalize(data[field][pos])
            matrices[name] = features@features.T
    return matrices,valid


def main():
    meta,panels = sources()
    panels['cal'] = pd.read_csv(SCUTES/'calibration_parent/groups.csv',dtype={'independent':str}).set_index('image_id').independent
    keys = pd.Index(sorted(set().union(*(set(base.index) for base in panels.values()))))
    matrices,valid = representations(keys)
    old_fit = pd.read_csv(OUT/'74_turtle_head_lora/split.csv')
    old_names = set(meta.identity.loc[old_fit.loc[old_fit.used_for_fit,'image_id']])
    layout = pd.read_csv(DEST/'photo_roles.csv')
    current_fit = set(layout.loc[layout.valid & layout.role.eq('gallery'),'identity'])
    epoch = set(layout.loc[layout.valid & layout.role.eq('epoch'),'identity'])
    fields = {'body':['miew','lora'],**{name:['miew','lora',name] for name in HEADS}}
    frames,measures,inventory = {},[],[]
    for role,base in panels.items():
        ids = base.index
        ix = keys.get_indexer(ids)
        available = ix[valid[ix]]
        old = pd.read_csv(SCUTES/f'{role}_pairs.csv.gz',usecols=['a','b'])
        existing = set(old.itertuples(index=False,name=None))
        proposals = set(existing)
        for name in HEADS:
            sim = matrices[name][np.ix_(available,available)].copy()
            np.fill_diagonal(sim,-np.inf)
            near = np.argsort(-sim,axis=1,kind='stable')[:,:min(12,len(available)-1)]
            a,b = np.repeat(keys[available],near.shape[1]),keys[available[near.ravel()]]
            proposals.update(zip(np.minimum(a,b),np.maximum(a,b)))
        pairs = np.array(sorted(proposals))
        a,b = keys.get_indexer(pairs[:,0]),keys.get_indexer(pairs[:,1])
        frame = pd.DataFrame({'a':pairs[:,0],'b':pairs[:,1],'head_valid':valid[a]&valid[b],
                              'earlier':[(x,y) in existing for x,y in pairs]})
        for name,m in matrices.items():
            frame[name] = m[a,b]
        frame.to_csv(DEST/f'{role}_shortlist.csv.gz',index=False)
        frames[role] = frame
        yi = meta.identity.loc[ids]
        overlap = set(yi.dropna())&current_fit
        if role!='fit':
            assert not overlap and set(yi.dropna()).isdisjoint(epoch)
        inventory.append(dict(role=role,photos=len(ids),heads=len(available),shortlist=len(frame),extra=len(frame)-len(old),
                              new_fit_animals=len(overlap),old_fit_animals=len(set(yi.dropna())&old_names),animals=yi.nunique()))
        if role=='test':
            continue
        pos = keys[available]
        first,second = np.triu_indices(len(pos),1)
        y = meta.identity.loc[pos].to_numpy()
        dates = pd.to_datetime(meta.date.loc[pos])
        day = dates.to_numpy()
        years = dates.dt.year.to_numpy()
        known_old = np.isin(y,list(old_names))
        groups = {'all':np.ones(len(first),bool),'different_date':day[first]!=day[second],
                  'different_year':years[first]!=years[second],'both_outside_74_fit':~known_old[first]&~known_old[second]}
        for name in HEADS:
            score = matrices[name][available[first],available[second]]
            for selection,mask in groups.items():
                target = y[first[mask]]==y[second[mask]]
                ap = average_precision_score(target,score[mask]) if target.any() else None
                measures.append(dict(role=role,selection=selection,encoder=name,pairs=int(mask.sum()),positive=int(target.sum()),ap=ap))
    pd.DataFrame(inventory).to_csv(DEST/'coverage.csv',index=False)
    pd.DataFrame(measures).to_csv(DEST/'all_pairs.csv',index=False)
    def eligible(frame,method):
        return frame.head_valid if method!='body' else pd.Series(True,index=frame.index)
    models = {}
    for method,columns in fields.items():
        d = frames['fit'][eligible(frames['fit'],method)]
        models[method] = make_pipeline(StandardScaler(),LogisticRegression(C=.3,max_iter=500)).fit(d[columns],truth(meta,d))
    run(meta,panels,models,frames,DEST,eligible,fields,'historical','zelvy_slouceni_podle_lora_hlavy_z_drivejsich_let.csv')
    accepted = pd.read_csv(DEST/'added_pairs.csv')
    def edges(method,test):
        use = accepted.role.eq('test') if test else ~accepted.role.isin(['cal','test']) & accepted.correct.eq(True)
        return set(accepted.loc[accepted.method.eq(method)&use,['a','b']].itertuples(index=False,name=None))
    diff = {context:{'extra_over_frozen':len(edges('historical',test)-edges('frozen',test)),
                     'lost_from_frozen':len(edges('frozen',test)-edges('historical',test))}
            for context,test in [('held_correct',False),('competition',True)]}
    (DEST/'comparison_with_frozen.json').write_text(json.dumps(diff,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(limits=3,user_api='blas'):
        main()
