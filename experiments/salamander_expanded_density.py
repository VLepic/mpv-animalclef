"""Recompute dorsal clusters after adding identity-disjoint distractor photographs."""
import argparse
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import pandas as pd
import torch
from scipy.sparse.csgraph import connected_components
from threadpoolctl import threadpool_limits

from experiments.hsu_reproduction.data import OUTPUT, SALAMANDER, atomic_npz, splits
from experiments.hsu_reproduction.local import LocalEvidence, calibration_rows
from experiments.hsu_reproduction.stage_a import fit_calibrations
from experiments import salamander_gallery_panels as panels
from experiments.graphs import META, OUT
from experiments.local_reference import load
from experiments.turtle_parent import evaluate

DEST = OUT/'105_salamander_expanded_density'


def partitions():
    bases = {}
    archived = {}
    for c in ('panel0','panel1','holdout','test'):
        with np.load(panels.DENSITY/f'{c}_density.npz') as data:
            archived[c] = pd.Series(data['base'].astype(str),index=pd.Index(data['image_id'],name='image_id'))
        if c in ('holdout','test'):
            frame = pd.read_csv(panels.DENSITY/f'{c}_groups.csv',dtype={'base':str}).set_index('image_id')
            bases[c] = frame.base.loc[archived[c].index]
        else:
            bases[c] = archived[c]
    full = pd.read_csv(OUT/'99_salamander_cross_view_groups/full_bases.csv',dtype={'density':str}).set_index('image_id').density
    bases['full'] = archived['full'] = full
    return bases,archived


def bank(rows):
    test_sift = OUTPUT/'sift'/SALAMANDER/'test_512.npz'
    train_sift = panels.DEST/'sift'/SALAMANDER/'all_labeled_512.npz'
    path = DEST/'sift'/SALAMANDER/'combined_512.npz'
    if not path.exists():
        with np.load(train_sift) as a,np.load(test_sift) as b:
            ids = np.r_[a['image_ids'],b['image_ids']]
            ix = pd.Index(ids.astype(int)).get_indexer(rows.index)
            assert ix.min()>=0 and len(ix)==len(ids)
            atomic_npz(path,**{k:np.concatenate([a[k],b[k]])[ix] for k in a.files})
    frame = rows.reset_index()
    frame.image_id = frame.image_id.astype(str)
    evidence = LocalEvidence(SALAMANDER,'combined',frame,512,destination=DEST)
    for folder,sift,role in ((panels.DEST,train_sift,'all_labeled'),(OUTPUT,test_sift,'test')):
        cache, = (folder/'counts'/SALAMANDER).glob(f'{role}_512_????????????.npz')
        with np.load(sift) as data:
            pos = rows.index.get_indexer(data['image_ids'].astype(int))
        with np.load(cache) as data:
            a,b = np.where(data['counts']>=0)
            i,j = np.minimum(pos[a],pos[b]),np.maximum(pos[a],pos[b])
            empty = evidence.cache[i,j]<0
            evidence.cache[i[empty],j[empty]] = data['counts'][a[empty],b[empty]]
    models = {}
    for name in ('miew_ft','dino'):
        train = panels.pooled(name,panels.DENSITY/'embeddings')
        with np.load(OUTPUT/'embeddings'/SALAMANDER/f'test_{name}.npz') as test:
            ix = pd.Index(np.r_[train['image_ids'],test['image_ids']].astype(int)).get_indexer(rows.index)
            assert ix.min()>=0
            models[name] = {k:np.concatenate([train[k],test[k]])[ix] for k in train}
    return models,evidence


def distractors(pool, seed=105):
    rng = np.random.default_rng(seed)
    names = np.asarray(pool.identity.unique(),dtype=str).copy()
    rng.shuffle(names)
    parts = []
    sizes = [0,0]
    by_name = pool.groupby('identity').groups
    buckets = [[],[]]
    for name in names:
        side = int(np.argmin(sizes))
        buckets[side].extend(by_name[name])
        sizes[side] += len(by_name[name])
    for bucket in buckets:
        assert len(bucket)>=300
        parts.append(pd.Index(np.sort(rng.choice(bucket,300,replace=False))))
    assert set(pool.loc[parts[0]].identity).isdisjoint(pool.loc[parts[1]].identity)
    return dict(first=parts[0],second=parts[1],all=pool.index)


class AnchoredCounts:
    """Preserve the exact archived within-panel matcher results across enlargements."""
    def __init__(self,evidence,rows,role):
        self.shared = evidence
        self.pos = np.full(len(rows),-1,int)
        self.counts_matrix = None
        if role in ('panel0','panel1','holdout','test'):
            root = panels.DENSITY if role.startswith('panel') else OUTPUT
            with np.load(root/'sift'/SALAMANDER/f'{role}_512.npz') as data:
                indices = rows.index.get_indexer(data['image_ids'].astype(int))
            self.pos[indices] = np.arange(len(indices))
            cache, = (root/'counts'/SALAMANDER).glob(f'{role}_512_????????????.npz')
            with np.load(cache) as data:
                self.counts_matrix = data['counts']

    def counts(self,pairs):
        values = self.shared.counts(pairs).copy()
        if self.counts_matrix is not None:
            a,b = self.pos[pairs].T
            k = np.flatnonzero((a>=0)&(b>=0))
            old = self.counts_matrix[np.minimum(a[k],b[k]),np.maximum(a[k],b[k])]
            known = old>=0
            values[k[known]] = old[known]
        return values


def create():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    rows = META[META.dataset.eq(SALAMANDER)].sort_index()
    bases,archive = partitions()
    train = rows[rows.split.eq('train')]
    unseen = train[~train.known_in_gallery].index
    model,evidence = bank(rows)
    _,_,views = splits()
    gallery = views[SALAMANDER]['gallery']
    cal = fit_calibrations(SALAMANDER,gallery,LocalEvidence(SALAMANDER,'gallery',calibration_rows(gallery),512))
    inputs,checks = [],[]
    with TemporaryDirectory() as work:
        def partition(keys):
            tag = tuple(keys)
            if tag not in memo:
                memo[tag] = panels.density('selection',keys,rows,model,anchored,cal,Path(work))
            return memo[tag]
        for role in [*bases,'unseen']:
            anchored = AnchoredCounts(evidence,rows,role)
            memo = {}
            keys = unseen if role=='unseen' else bases[role].index
            keys = keys.sort_values()
            path = DEST/f'{role}_expanded.csv'
            pred = pd.DataFrame({'density':partition(keys)},index=keys)
            if role in archive:
                a = archive[role].loc[keys].to_numpy()
                b = pred.density.to_numpy()
                disagreements = np.sum((a[:,None]==a)!=(b[:,None]==b))//2
                checks.append(dict(role=role,photos=len(keys),disagreements=disagreements))
                assert disagreements==0,(role,disagreements)
                base = bases[role].loc[keys]
            else:
                base = pred.density
            pred['before'] = base
            pool = train if role=='test' else train[~train.identity.isin(rows.loc[keys].identity)]
            for label,extra in distractors(pool).items():
                assert not len(extra.intersection(keys))
                ids = keys.union(extra).sort_values()
                inputs.append(pd.DataFrame({'role':role,'enlargement':label,'extra_image_id':extra}))
                groups = partition(ids)
                pred[label] = groups.loc[keys]
                pred[label+'_supported'] = pred[label].isin(groups.loc[extra])
            pred.to_csv(path)
    pd.concat(inputs,ignore_index=True).to_csv(DEST/'distractors.csv.gz',index=False)
    pd.DataFrame(checks).to_csv(DEST/'reproduction.csv',index=False)
    atomic_npz(evidence.path,counts=evidence.cache)


def repair(frame,spots,rows):
    result = {k:frame.before.copy() for k in ('spots','expanded','supported')}
    record = []
    for group,ids in frame.groupby('before').groups.items():
        obs = frame.loc[ids]
        initial = obs.density.iloc[0]
        if len(ids)<5 or not rows.loc[ids].orientation.eq('top').all() or obs.density.nunique()!=1 or frame.density.eq(initial).sum()!=len(ids):
            continue
        pos = rows.index.get_indexer(ids)
        edges = spots[np.ix_(pos,pos)]>=24
        shared = edges.copy()
        uncertain = edges.copy()
        truth = rows.loc[ids].identity
        for label in ('first','second','all'):
            names = obs[label].to_numpy()
            same = names[:,None]==names
            supported = obs[label+'_supported'].to_numpy()
            shared |= same
            uncertain |= same | ~(supported[:,None]&supported)
        for method,matrix in [('spots',edges),('expanded',shared),('supported',uncertain)]:
            count,pieces = connected_components(matrix,directed=False)
            largest = np.bincount(pieces).argmax()
            result[method].loc[ids] = [group if c==largest else f'{group}_rozpad105_{c}' for c in pieces]
            a,b = np.triu_indices(len(ids),1)
            cut = pieces[a]!=pieces[b]
            record.append(dict(group=group,images=len(ids),method=method,components=count,removed=int(cut.sum()),
                               wrong_removed=None if truth.isna().all() else int((truth.to_numpy()[a[cut]]!=truth.to_numpy()[b[cut]]).sum())))
    return result,record


def removed_pairs(role, before, after, rows):
    a,b = np.triu_indices(len(before),1)
    old,new = before.to_numpy(),after.to_numpy()
    cut = (old[a]==old[b]) & (new[a]!=new[b])
    left = before.index.to_numpy()[a[cut]]
    right = before.index.to_numpy()[b[cut]]
    truth = None
    if role!='test':
        truth = rows.loc[left].identity.to_numpy()!=rows.loc[right].identity.to_numpy()
    return pd.DataFrame(dict(role=role,image_a=np.minimum(left,right),
                             image_b=np.maximum(left,right),wrong_before=truth))


def assess():
    rows,spots,_ = load()
    reports,audits,changed = [],[],[]
    for role in ('panel0','panel1','holdout','test','full','unseen'):
        f = pd.read_csv(DEST/f'{role}_expanded.csv',dtype={c:str for c in ('density','before','first','second','all')}).set_index('image_id')
        pred,groups = repair(f,spots,rows)
        audits.extend(dict(role=role,**g) for g in groups)
        predictions = pd.DataFrame({'before':f.before})
        for method,v in pred.items():
            for scale in ('medium','all'):
                p = v if scale=='all' else v.where(f.before.map(f.before.value_counts()).le(12),f.before)
                predictions[method+'_'+scale] = p
                for domain in (['all'] if role=='test' else ['all','unseen']):
                    ids = f.index if domain=='all' else f.index[~rows.loc[f.index].known_in_gallery]
                    truth = None if role=='test' else rows.loc[ids].identity
                    stats = evaluate(role,0,f.before.loc[ids],p.loc[ids],truth)
                    reports.append(dict(method=method,scale=scale,domain=domain,**stats))
        predictions.to_csv(DEST/f'{role}_predictions.csv')
        changed.append(removed_pairs(role, predictions.before, predictions.expanded_medium, rows))
    pd.DataFrame(audits).to_csv(DEST/'groups.csv',index=False)
    pd.DataFrame(reports).to_csv(DEST/'evaluation.csv',index=False)
    pd.concat(changed,ignore_index=True).to_csv(DEST/'removed_pairs.csv',index=False)


def export_reserve():
    from experiments.competition_graph import export

    scores = pd.read_csv(DEST/'evaluation.csv')
    selected = scores.query("method == 'expanded' and scale == 'medium'").set_index(['era','domain'])
    for role,domain in [('panel0','all'),('panel1','all'),('holdout','unseen')]:
        one = selected.loc[(role,domain)]
        assert one.delta > 0 and one.wrong_removed >= .9 * one.removed
    assert selected.loc[('test','all'),'removed'] > 0
    source = OUT/'63_salamander_pattern/autonomous.csv'
    assert hashlib.sha256(source.read_bytes()).hexdigest() == 'b7114c074e006dfb6d3bbf7f3817b5cf821fa78f7cd4953d5b48bbd6f4f8c78c'
    pred = pd.read_csv(DEST/'test_predictions.csv').set_index('image_id')
    labels = pd.read_csv(source).set_index('image_id').loc[pred.index,'cluster']
    assert labels.equals(pred.before)
    export(source,{SALAMANDER:pred.expanded_medium},DEST,filename='mloci_deleni_skupin_po_pridani_referencnich_fotek.csv')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--export', action='store_true', help='Export the validated reserve from saved predictions')
    args = parser.parse_args()
    with threadpool_limits(limits=4,user_api='blas'):
        if args.export:
            export_reserve()
        else:
            create()
            assess()
