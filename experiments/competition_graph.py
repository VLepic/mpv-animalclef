"""Export the calibrated neighbourhood graphs to the AnimalCLEF competition CSV."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster
from sklearn.metrics import adjusted_rand_score

from experiments import graphs

OUT = graphs.OUT / '59_competition_graph'
BASELINE = graphs.ROOT / 'experiments/salamander_unordered/submission_unordered_spots.csv'
DATA = Path('/data/animal-clef-26-zcu-fav')


def predict(kind):
    species = graphs.NAMES[kind]
    ev, cal, gallery, banks = graphs.read(kind)
    image_ids = graphs.META.query("dataset == @species and split == 'test'").index.to_numpy()
    config = json.loads((graphs.OUT / f'{kind}_image/metrics.json').read_text())
    assert len(banks) == config['encoders'] == 3
    table = pd.read_csv(graphs.BASE / 'rows.csv').set_index('image_id')
    pos = table.index.get_indexer(image_ids)
    assert (pos >= 0).all() and len(set(pos)) == len(pos)
    vectors = np.load(graphs.BASE / 'embeddings.npy', mmap_mode='r')
    banks[0].update(zip(image_ids,vectors[pos],strict=True))
    for bank, name in zip(banks[1:], ['miew_ft','dino'],strict=True):
        with np.load(graphs.EMB/species/f'test_{name}.npz') as data:
            keys = data['image_ids'].astype(int)
            assert set(keys)==set(image_ids) and len(keys)==len(image_ids)
            bank.update(zip(keys,data['vectors'],strict=True))
    samples, targets = [], []
    for _, ids in graphs.episodes(cal,kind):
        values,a,b = graphs.features(ids,gallery,banks,False)
        labels = graphs.META.loc[ids,'identity'].to_numpy()
        samples.append(values)
        targets.append(labels[a]==labels[b])
    model = graphs.fit(np.concatenate(samples),np.concatenate(targets))
    def clusters(ids):
        x,a,b = graphs.features(ids,gallery,banks,False)
        tree = graphs.tree_scores(model.predict_proba(x)[:,1],len(ids),a,b,config['method'])
        return fcluster(tree,1-config['cut'],criterion='distance')
    control = pd.read_csv(graphs.OUT / f'{kind}_image/holdout.csv').set_index('image_id').loc[ev]
    assert np.array_equal(control.cluster,clusters(ev))
    pred = clusters(image_ids)
    return pd.Series([f'cluster_{species}_autonomous_{i}' for i in pred],index=image_ids)


def export(baseline, changes, directory, *, filename):
    if Path(filename).name != filename or not filename.endswith('.csv'):
        raise ValueError('Expected a local CSV filename')
    base = pd.read_csv(baseline,dtype=str)
    template = pd.read_csv(DATA/'sample_submission.csv',dtype=str)
    assert list(base.columns)==list(template.columns)==['image_id','cluster']
    assert base.image_id.equals(template.image_id) and base.image_id.is_unique
    ids=base.image_id.astype(int)
    meta=graphs.META.loc[ids]
    assert len(meta)==2409 and meta.split.eq('test').all() and meta.identity.isna().all()
    result=base.copy()
    statistics={}
    for species, pred in changes.items():
        subset=meta.index[meta.dataset.eq(species)]
        assert set(subset)==set(pred.index) and pred.index.is_unique
        mask=ids.isin(subset)
        old=base.loc[mask,'cluster']
        new=pred.loc[ids[mask]].reset_index(drop=True)
        result.loc[mask,'cluster']=new.to_numpy()
        statistics[species]={'images':len(subset),'previous_groups':old.nunique(),'groups':new.nunique(),'largest':int(new.value_counts().max()),'agreement_with_base':adjusted_rand_score(old,new)}
    for label, dataset in zip(result.cluster,meta.dataset,strict=True):
        assert label.startswith('cluster_'+dataset+'_')
    directory.mkdir(exist_ok=True,parents=True)
    path=directory/filename
    result.to_csv(path,index=False)
    audit={'filename':filename,'base':str(baseline.relative_to(graphs.ROOT)),'base_sha256':hashlib.sha256(baseline.read_bytes()).hexdigest(),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'changed_species':statistics}
    (directory/'manifest.json').write_text(json.dumps(audit,indent=2)+'\n')
    print(json.dumps(audit,indent=2),flush=True)


if __name__=='__main__':
    assert hashlib.sha256(BASELINE.read_bytes()).hexdigest()=='15b3e495e52763add6862659060993a384b13e193a248d4396f57907075589b9'
    changes={graphs.NAMES[k]:predict(k) for k in ('lynx','turtle')}
    export(BASELINE,changes,OUT/'combined_diagnostic',filename='rys_zelva_graf_podobnosti.csv')
    receipt=OUT/'kaggle_result.json'
    filename=json.loads(receipt.read_text())['fileName'] if receipt.exists() else 'zelvy_graf_podobnosti.csv'
    export(BASELINE,{graphs.NAMES['turtle']:changes[graphs.NAMES['turtle']]},OUT,filename=filename)
