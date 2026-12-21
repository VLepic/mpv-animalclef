"""Replay the reachable parents of the small-merge submission after the four scored runs."""
from contextlib import redirect_stdout
from decimal import Decimal
import hashlib
import io
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from experiments import conditional_submission as queue
from experiments.graphs import META, OUT

DEST=OUT/'189_lynx_merge_ari_transfer'
FOLDER=DEST/'odevzdani'


def main():
    window=queue.read(FOLDER/'window.json')
    root=queue.verified(OUT/window['origin'])
    assert root[0]['ref']==59720272
    change=queue.read(DEST/'manifest.json')
    source=pd.read_csv(DEST/change['filename'],dtype=str).set_index('image_id').cluster
    source.index=source.index.astype(int)
    original=pd.read_csv(root[1],dtype=str).set_index('image_id').cluster
    original.index=original.index.astype(int)
    ids=META.loc[source.index].index[META.dataset.loc[source.index].eq(window['species'])]
    others=source.index.difference(ids)
    assert original.index.equals(source.index) and original.loc[others].equals(source.loc[others])
    ia,ib=np.triu_indices(len(ids),1)
    before=original.loc[ids].to_numpy()
    after=source.loc[ids].to_numpy()
    old,new=(array[ia]==array[ib] for array in (before,after))
    assert np.sum(new & ~old)==59 and not np.any(old & ~new)
    results=[]
    # export records relative paths under the project root for provenance.
    with TemporaryDirectory(dir=FOLDER) as tmp, redirect_stdout(io.StringIO()):
        workspace=Path(tmp)
        for scenario,outcomes in enumerate(product((-1,0,1),repeat=2)):
            parent=root
            for step,(source_folder,outcome) in enumerate(zip(window['previous'],outcomes,strict=True)):
                stage=workspace/f'{scenario}_{step}'
                stage.mkdir()
                configuration=queue.read(OUT/source_folder/'window.json')
                plan=queue.prepare(stage,configuration,parent)
                previous=parent[0]
                score=Decimal(previous['publicScore'])+Decimal(outcome)*Decimal('.001')
                hypothetical=dict(ref=999000+10*scenario+step,publicScore=str(score))
                parent=queue.better(parent,(hypothetical,stage/plan['filename']))
            stage=workspace/f'{scenario}_final'
            stage.mkdir()
            plan=queue.prepare(stage,window,parent)
            path=stage/plan['filename']
            data=pd.read_csv(path,dtype=str).set_index('image_id').cluster
            base=pd.read_csv(parent[1],dtype=str).set_index('image_id').cluster
            base.index=base.index.astype(int)
            data.index=data.index.astype(int)
            assert len(data)==2409 and data.index.equals(source.index)
            assert data.loc[ids].equals(source.loc[ids]) and data.loc[others].equals(base.loc[others])
            assert hashlib.sha256(path.read_bytes()).hexdigest()==plan['sha256']
            results.append(dict(outcome_146=outcomes[0],outcome_172=outcomes[1],parent=parent[1].name,
                                filename=plan['filename'],sha256=plan['sha256'],added=59,removed=0))
    checks=pd.DataFrame(results)
    assert checks.parent.nunique()==4 and checks.sha256.nunique()==4 and checks.filename.nunique()==4
    checks.to_csv(FOLDER/'offline_checks.csv',index=False)
    print('Verified 9 scenarios, 4 distinct exports, 59 added lynx pairs in each.')


if __name__=='__main__':
    main()
