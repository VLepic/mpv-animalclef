"""Check the incremental lizard partition against every scored submission in the account."""
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

from experiments.confirm_submission import kaggle
from experiments.lizard_belly_eval import archive_partition
from experiments.lizard_new_recapture_eval import DEST,ENSEMBLE,RARE
from experiments.lizard_dense_belly import sources


def check():
    base = sources('test').hsu
    raw = pd.read_csv(ENSEMBLE/'test_predictions.csv',dtype={'image_id':str}).set_index('image_id').loc[base.index,'combined']
    rare = pd.read_csv(RARE/'test_predictions.csv',dtype={'image_id':str}).set_index('image_id').loc[base.index,'rare_points']
    pred = base.copy()
    for _,g in raw.groupby(raw):
        labels = base.loc[g.index]
        if labels.nunique()==1:
            continue
        ii,jj = np.triu_indices(len(g),1)
        orig = labels.to_numpy()
        alt = rare.loc[g.index].to_numpy()
        if not ((orig[ii]!=orig[jj])&(alt[ii]==alt[jj])).any():
            pred.loc[g.index] = g.iloc[0]
    pd.DataFrame({'before':base,'candidate':pred}).to_csv(DEST/'history_candidate.csv')
    known = archive_partition(base.index,base.to_numpy(),pred).set_index('ref')
    entries = json.loads(kaggle('submissions','animal-clef-26-zcu-fav','--page-size','200','--format','json'))
    assert len(entries)<200 and len({v['ref'] for v in entries})==len(entries)
    a,b = np.triu_indices(len(pred),1)
    target = pred.to_numpy()[a]==pred.to_numpy()[b]
    records = []
    for entry in entries:
        ref = int(entry['ref'])
        status = entry['status'].split('.')[-1]
        item = dict(ref=ref,filename=entry['fileName'],date=entry['date'],status=status)
        if status=='COMPLETE':
            if ref in known.index:
                row = known.loc[ref]
                item.update(sha256=row.sha256,different=int(row.different_from_candidate),source='verified_local_csv')
            else:
                with tempfile.TemporaryDirectory() as tmp:
                    kaggle('submission-download',ref,'-p',tmp,'-q')
                    files = [p for p in Path(tmp).rglob('*') if p.is_file()]
                    assert len(files)==1
                    file = files[0]
                    source = pd.read_csv(file,dtype=str).set_index('image_id')
                    assert source.index.is_unique and len(source)==2409
                    labels = source.loc[pred.index,'cluster'].to_numpy()
                    item.update(sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
                                different=int(((labels[a]==labels[b])!=target).sum()),source='downloaded_by_ref')
        records.append(item)
    result = pd.DataFrame(records)
    result.to_csv(DEST/'kaggle_history.csv',index=False)
    print(result.groupby(['status','source'],dropna=False).size().to_string(),flush=True)
    print('closest difference',result.different.min(),flush=True)


if __name__=='__main__':
    check()
