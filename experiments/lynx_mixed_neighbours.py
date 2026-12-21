"""Recluster two disjoint labelled lynx populations among actual competition neighbours."""
from itertools import combinations
import hashlib
import json

import cv2
import joblib
import numpy as np
import pandas as pd
import torch
from scipy.cluster.hierarchy import linkage, fcluster
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits

from experiments.hsu_reproduction.data import atomic_npz, LYNX, OUTPUT, splits
from experiments.hsu_reproduction.local import LocalEvidence, calibration_rows
from experiments.hsu_reproduction.stage_a import fit_calibrations
from experiments.graphs import META, OUT
from experiments.lynx_flank_gallery import Banks
from experiments.lynx_flank_tokens import DEST as VOTES
from experiments.lynx_geometry_transfer import planned
from experiments.lynx_markov_flow import probability
from experiments.lynx_masked_partition import DEST as MODEL
from experiments.lynx_shadow_parent import hardnet_bank, partitions, final_stage, Subset
from experiments.pattern_clusters import audit
from experiments.salamander_full_parent import disagreements

DEST = OUT/'164_lynx_mixed_neighbours'
LABELLED = OUT/'116_lynx_geometry_transfer'


def samples(test):
    known = pd.read_csv(LABELLED/'panels.csv', dtype={'image_id':str})
    parts = {k:g.drop(columns='panel').reset_index(drop=True) for k,g in known.groupby('panel')}
    assert set(parts['panel_a'].identity).isdisjoint(parts['panel_b'].identity)
    assert set(known.image_id).isdisjoint(test.image_id) and test.identity.isna().all()
    rng = np.random.default_rng(164)
    order = rng.permutation(len(test))
    sets = [test.iloc[order[:486]], test.iloc[order[-486:]]]
    assert len(set(sets[0].image_id) & set(sets[1].image_id))==26
    sort = lambda f: f.sort_values('image_id',key=lambda col:col.astype(int)).reset_index(drop=True)
    full = sort(pd.concat([known.drop(columns='panel'),test]))
    panels = {k:sort(v) for k,v in parts.items()}
    for k,v in parts.items():
        for i, t in enumerate(sets):
            panel = sort(pd.concat([v,t]))
            assert len(panel)==946 and panel.identity.notna().sum()==460 and panel.image_id.is_unique
            panels[f'{k}_mix{i}'] = panel
    return full,panels


def gather(sources, ids, key):
    segments = [s[key] for s in sources]
    names = pd.Index(np.concatenate([s['image_ids'] for s in sources]))
    assert names.is_unique
    pos = names.get_indexer(ids)
    assert pos.min() >= 0
    return np.concatenate(segments)[pos]


def setup(full, panels, test):
    ids = pd.Index(full.image_id)
    for model in ('dino','miew_ft'):
        with (np.load(LABELLED/'embeddings'/LYNX/f'mixed_{model}.npz') as lab,
              np.load(OUTPUT/'embeddings'/LYNX/f'test_{model}.npz') as unknown):
            vectors = gather([lab,unknown],ids,'vectors')
        for panel, rows in panels.items():
            dest = DEST/'embeddings'/LYNX/f'{panel}_{model}.npz'
            if not dest.exists():
                atomic_npz(dest,image_ids=rows.image_id.to_numpy(dtype=str),vectors=vectors[ids.get_indexer(rows.image_id)])
    pools = []
    for flip in (False,True):
        tail = '_mirror' if flip else ''
        sources = [LABELLED/'sift'/LYNX/f'mixed_512{tail}.npz', OUTPUT/'sift'/LYNX/f'test_512{tail}.npz']
        sift_path = DEST/'sift'/LYNX/f'mixed_512{tail}.npz'
        with np.load(sources[0]) as lab, np.load(sources[1]) as unknown:
            if not sift_path.exists():
                combined = {k:gather([lab,unknown],ids,k) for k in lab.files if k!='image_ids'}
                atomic_npz(sift_path,image_ids=ids.to_numpy(dtype=str),**combined)
                del combined
            assert np.array_equal(unknown['image_ids'],test.image_id)
            labelled_ids = lab['image_ids']
        print('evidence',flip,flush=True)
        pool = LocalEvidence(LYNX,'mixed',full,512,flip=flip,destination=DEST)
        for root,role,source in [(LABELLED,'mixed',labelled_ids),(OUTPUT,'test',test.image_id.to_numpy())]:
            tag = hashlib.sha256(','.join(source).encode()).hexdigest()[:12]
            path = root/'counts'/LYNX/f'{role}_512_{tag}{tail}.npz'
            with np.load(path) as old:
                counts = old['counts']
                u,v = np.where(counts>=0)
                pos = ids.get_indexer(source)
                assert pos.min()>=0 and counts.shape==(len(pos),)*2
                a,b = pos[u],pos[v]
                if not flip:
                    a,b = np.minimum(a,b),np.maximum(a,b)
                pool.cache[a,b] = counts[u,v]
        pools.append(pool)
    return pools


def similarity(first, second, base, with_first=None, with_second=None):
    a,b = np.triu_indices(len(first),1)
    same1, same2 = first[a]==first[b], second[a]==second[b]
    if with_first is not None:
        same1 ^= with_first[a]==with_first[b]
        same2 ^= with_second[a]==with_second[b]
    union = int((same1|same2).sum())
    return dict(shared=len(first), first_pairs=int(same1.sum()), second_pairs=int(same2.sum()), disagreements=int((same1!=same2).sum()),
                jaccard=float((same1&same2).sum()/union) if union else 1., comparison=base)


def measure(panels, predictions):
    evals, drops, contexts = [], [], []
    for panel,frame in predictions.items():
        for cohort, selected in [('known',META.identity.loc[frame.index].notna()),
                                 ('outside_gallery',META.identity.loc[frame.index].notna() & ~META.known_in_gallery.loc[frame.index].fillna(False).astype(bool))]:
            held = frame[selected]
            y = META.identity.loc[held.index].to_numpy()
            for before,model in [('parent63','parent84'),('parent84','parent135')]:
                base = held[before].to_numpy()
                pred = held[model].to_numpy()
                row = audit(base,pred,y)
                delta = row['ari']-adjusted_rand_score(y,base)
                evals.append(dict(panel=panel,cohort=cohort,model=model,photos=len(y),animals=len(np.unique(y)),delta=delta,macro_delta=delta/4,**row))
                for name in np.unique(y):
                    keep = y!=name
                    d = adjusted_rand_score(y[keep],pred[keep])-adjusted_rand_score(y[keep],base[keep])
                    drops.append(dict(panel=panel,cohort=cohort,model=model,omitted=name,delta=d))
    actual = pd.read_csv(MODEL/'test_predictions.csv').set_index('image_id')
    preds = {**{k:v for k,v in predictions.items() if '_mix' in k},
             'competition':actual[['before','adapted']].rename(columns={'before':'parent84','adapted':'parent135'})}
    for a,b in combinations(preds,2):
        ix = preds[a].index.intersection(preds[b].index)
        for cohort, subset in [('known',ix[META.identity.loc[ix].notna()]),('test',ix[META.identity.loc[ix].isna()])]:
            if len(subset)<2:
                continue
            x,y = preds[a].loc[subset],preds[b].loc[subset]
            for comp in ('parent84','parent135','edits135'):
                if comp == 'edits135':
                    row = similarity(x.parent135.to_numpy(),y.parent135.to_numpy(),comp,x.parent84.to_numpy(),y.parent84.to_numpy())
                else:
                    row = similarity(x[comp].to_numpy(),y[comp].to_numpy(),comp)
                contexts.append(dict(first=a,second=b,cohort=cohort,**row))
    result = pd.DataFrame(evals)
    result.to_csv(DEST/'evaluation.csv',index=False)
    pd.DataFrame(drops).to_csv(DEST/'leave_one_out.csv',index=False)
    pd.DataFrame(contexts).to_csv(DEST/'stability.csv',index=False)
    focus=result[(result.cohort=='known')&(result.model=='parent135')&result.panel.str.contains('_mix')]
    (DEST/'decision.json').write_text(json.dumps({'positive_mixed_panels':int(focus.delta.gt(0).sum()),
                                                'evaluated_mixed_panels':len(focus)},indent=2)+'\n')
    print(focus[['panel','photos','animals','delta','added','removed']].to_string(index=False),flush=True)


def main():
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    cv2.setRNGSeed(37)
    _,_,views=splits()
    test = views[LYNX]['test'].copy()
    assert META.identity.loc[test.image_id.astype(int)].isna().all()
    test['identity'] = pd.NA
    full,panels = samples(test)
    pd.concat([r.assign(panel=k) for k,r in panels.items()]).to_csv(DEST/'panels.csv.gz',index=False)
    names = set(pd.read_csv(OUT/'87_lynx_merge_compatibility/dev_photos.csv').identity)
    assert names.isdisjoint(full.identity.dropna())
    pools = setup(full,panels,test)
    gallery = views[LYNX]['gallery']
    cal = fit_calibrations(LYNX,gallery,LocalEvidence(LYNX,'gallery',calibration_rows(gallery),512))
    banks = Banks()
    voters = joblib.load(VOTES/'calibrated_models.joblib')
    models = joblib.load(MODEL/'pair_models.joblib')
    with np.load(MODEL/'vectors.npz') as data:
        vectors=dict(data)
    vector_ids = pd.Index(vectors.pop('ids'))
    full_ids = pd.Index(full.image_id)
    checks,predictions = [],{}
    with hardnet_bank(full,DEST) as patch:
        for panel,rows in panels.items():
            path = DEST/f'{panel}_predictions.csv'
            if not path.exists():
                print('recluster',panel,flush=True)
                pos = full_ids.get_indexer(rows.image_id)
                assert pos.min()>=0
                local,mirror = [Subset(pool,pos) for pool in pools]
                stage = partitions(panel,rows,local,mirror,cal,DEST)
                stage['parent63'] = final_stage(panel,rows,stage['F'],local,patch,DEST)
                frame = pd.DataFrame(stage,index=pd.Index(rows.image_id.astype(int),name='image_id'))
                frame['parent84'] = planned(frame.parent63.astype(str),banks,voters)
                p = probability(frame.parent84,vector_ids,vectors,models)
                frame['parent135'] = fcluster(linkage(1-p,method='average'),.7,criterion='distance')
                frame.to_csv(path)
            frame = pd.read_csv(path).set_index('image_id')
            assert np.array_equal(frame.index,rows.image_id.astype(int))
            if '_mix' not in panel:
                known = pd.read_csv(MODEL/f'{panel}_predictions.csv').set_index('image_id').loc[frame.index]
                for method,col in [('parent84','before'),('parent135','adapted')]:
                    n = disagreements(known[col].to_numpy(),frame[method].to_numpy())
                    checks.append(dict(panel=panel,method=method,disagreements=n))
                    assert n==0, checks[-1]
            predictions[panel] = frame
    pd.DataFrame(checks).to_csv(DEST/'reproduction.csv',index=False)
    measure(panels,predictions)


if __name__ == '__main__':
    with threadpool_limits(limits=4,user_api='blas'):
        main()
