"""Generate large natural HDBSCAN clusters on labelled-only, appearance-selected panels."""
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import pandas as pd
import torch

from experiments.hsu_reproduction.data import SALAMANDER,atomic_npz,splits
from experiments.hsu_reproduction.local import LocalEvidence,calibration_rows
from experiments.hsu_reproduction.stage_a import fit_calibrations
from experiments.graphs import META,OUT
from experiments.salamander_expanded_density import bank
from experiments.salamander_full_parent import DEST as FULL,disagreements
from experiments.salamander_gallery_panels import density
from experiments.salamander_mixed_parents import DEST as MIXED
from experiments.local_reference import load

DEST = OUT/'150_salamander_density_stress'


def top_five(x,ref):
    sim = x@x[ref].T
    return np.partition(sim,-5,axis=1)[:,-5:].mean(axis=1)


def panels(rows,models):
    current = pd.read_csv(FULL/'test_stages.csv').set_index('image_id').density107
    giant = current.index[current.eq(current.value_counts().idxmax())]
    assert len(giant)==52
    bodyfile = OUT/'138_salamander_masked_miew/vectors.npz'
    with np.load(bodyfile) as data:
        loc = pd.Index(data['ids']).get_indexer(rows.index)
        assert loc.min()>=0
        body = data['body'][loc]
    q = rows.index.get_indexer(giant)
    hsu_sim = (models['dino']['vectors']@models['dino']['vectors'][q].T+
               models['miew_ft']['vectors']@models['miew_ft']['vectors'][q].T)/2
    train = rows[rows.split.eq('train')]
    top = train.index[train.orientation.eq('top')]
    pos = rows.index.get_indexer(top)
    r = pd.DataFrame(dict(body=top_five(body,q)[pos],hsu=np.partition(hsu_sim,-5,axis=1)[pos,-5:].mean(axis=1)),index=top).rank(pct=True)
    r['joint'] = r.mean(axis=1)
    r['uniform'] = 0.
    results = {}
    for i in range(6):
        rng = np.random.default_rng(15000+i)
        other = rng.choice(train.index.difference(top),298,replace=False)
        noise = rng.gumbel(size=len(top))
        for mode,rank in r.items():
            priority = 4*rank.to_numpy()+noise
            choice = np.argpartition(priority,-391)[-391:]
            results[f'{mode}_{i}'] = pd.Index(np.sort(np.r_[top[choice],other]),name='image_id')
    return results,giant


def groups(pred):
    for name,q in pred.groupby(pred).groups.items():
        if len(q)>=12 and META.orientation.loc[q].eq('top').all():
            yield str(name),q


def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    rows = META[META.dataset.eq(SALAMANDER)].sort_index()
    models,evidence = bank(rows)
    evidence.path = DEST/'counts.npz'
    with np.load(evidence.path if evidence.path.exists() else MIXED/'counts.npz') as data:
        evidence.cache = data['counts']
    gallery = splits()[2][SALAMANDER]['gallery']
    cal = fit_calibrations(SALAMANDER,gallery,LocalEvidence(SALAMANDER,'gallery',calibration_rows(gallery),512))
    cases,giant = panels(rows,models)
    all_rows = []
    with TemporaryDirectory() as work:
        for panel in ('new0','new1'):
            reference = pd.read_csv(FULL/f'{panel}_stages.csv').set_index('image_id').A_HDBSCAN
            rebuilt = density('uniform',reference.index,rows,models,evidence,cal,Path(work))
            assert disagreements(reference,rebuilt)==0
        for name,index in cases.items():
            path = DEST/f'{name}.csv'
            if path.exists():
                pred = pd.read_csv(path,dtype={'cluster':str}).set_index('image_id').cluster
                assert pred.index.equals(index)
            else:
                pred = density('draw',index,rows,models,evidence,cal,Path(work))
                pred.rename('cluster').to_csv(path)
                atomic_npz(evidence.path,counts=evidence.cache)
            for cluster,q in groups(pred):
                all_rows.append(dict(panel=name,mode=name.split('_')[0],cluster=cluster,photos=len(q),
                                     members=','.join(map(str,sorted(q)))))
            print(name,pred.value_counts().max(),flush=True)
    table = pd.DataFrame(all_rows)
    selected = table.sort_values(['photos','panel','cluster'],ascending=[False,True,True]).drop_duplicates('mode').copy()
    selected.to_csv(DEST/'selected_groups.csv',index=False)
    rd,counts,_ = load()
    report = []
    for sample in [*all_rows,dict(panel='test',mode='test',cluster='target',photos=len(giant),members=','.join(map(str,sorted(giant))))]:
        q = pd.Index([int(i) for i in sample['members'].split(',')])
        a,b = np.triu_indices(len(q),1)
        p = rd.index.get_indexer(q)
        d = counts[p[a],p[b]]
        out = dict(**sample,days=META.date.loc[q].nunique(),pairs=len(a),geometry8=int((d>=8).sum()),geometry24=int((d>=24).sum()))
        if sample['panel']!='test':
            y = META.identity.loc[q]
            assert y.notna().all()
            out.update(identities=y.nunique(),same_pairs=int((y.to_numpy()[a]==y.to_numpy()[b]).sum()))
        report.append(out)
    pd.DataFrame(report).to_csv(DEST/'group_inventory.csv',index=False)
    overlap = []
    for name,frame in [('all',table),('selected',selected)]:
        photos,pairs,true_pairs = set(),set(),set()
        for members in frame.members:
            q = np.fromstring(members,sep=',',dtype=int)
            y = META.identity.loc[q].to_numpy()
            a,b = np.triu_indices(len(q),1)
            match = y[a]==y[b]
            photos.update(q)
            pairs.update(zip(q[a],q[b]))
            true_pairs.update(zip(q[a[match]],q[b[match]]))
        overlap.append(dict(collection=name,groups=len(frame),unique_photos=len(photos),
                            identities=META.identity.loc[list(photos)].nunique(),unique_pairs=len(pairs),same_pairs=len(true_pairs)))
    pd.DataFrame(overlap).to_csv(DEST/'overlap.csv',index=False)


if __name__=='__main__':
    main()
