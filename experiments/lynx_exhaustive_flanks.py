"""Register every admissible pair between and within small flank groups."""
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations, product
import multiprocessing as mp

import cv2
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments import lynx_registered_fur as fur
from experiments.graphs import META, OUT

DEST=OUT/'115_lynx_all_small_flanks'


def eligible(base):
    result={side:{} for side in fur.FLANKS}
    view=META.orientation.loc[base.index]
    for group,keys in base.groupby(base).groups.items():
        side=view.at[keys[0]]
        if side in result and len(keys)<=5 and view.loc[keys].eq(side).all():
            result[side][group]=keys
    return result


def requested(base):
    edges=set()
    for groups in eligible(base).values():
        for keys in groups.values():
            edges.update((min(a,b),max(a,b)) for a,b in combinations(keys,2))
        for left,right in combinations(groups.values(),2):
            if len(left)*len(right)<=12:
                edges.update((min(a,b),max(a,b)) for a,b in product(left,right))
    return edges


def frames():
    for role,base in fur.parents().items():
        yield role,'planned' if role not in ('cal','train') else 'development',base
        if role not in ('cal','train'):
            old=pd.read_csv(fur.PANEL/f'{role}_predictions.csv',dtype={'base':str}).set_index('image_id').base
            yield role,'parent',old


def main():
    cv2.setNumThreads(1)
    ids,fur.START,fur.XY,fur.DESC,pixels,fur.SEEN=fur.prepare()
    fur.GRAY=pixels.astype('f')
    tasks={(role,label):requested(base) for role,label,base in frames()}
    needed=set().union(*tasks.values())
    prev={}
    for role in fur.parents():
        p=pd.read_csv(fur.DEST/f'{role}_pairs.csv.gz')
        for r in p[['a','b',*fur.FKEYS]].itertuples(index=False,name=None):
            a,b,*values=r
            tag=(min(a,b),max(a,b))
            if tag in needed:
                prev[tag]=values
    missing=sorted(needed-prev.keys())
    positions=ids.get_indexer(np.array(missing).ravel()).reshape(-1,2)
    assert positions.min()>=0
    positions.sort(axis=1)
    print('required',len(needed),'already measured',len(prev),'new',len(missing),flush=True)
    with ProcessPoolExecutor(5,mp_context=mp.get_context('fork')) as workers:
        for edge,values in zip(missing,workers.map(fur.verify,positions,chunksize=48),strict=True):
            prev[edge]=values
    for (role,label),keys in tasks.items():
        original=pd.read_csv(fur.DEST/f'{role}_pairs.csv.gz',usecols=['a','b'])
        known={(min(a,b),max(a,b)) for a,b in original.itertuples(index=False,name=None)}
        records=[(a,b,(a,b) in known,*prev[a,b]) for a,b in sorted(keys)]
        pd.DataFrame(records,columns=['a','b','in_shortlist',*fur.FKEYS]).to_csv(
            DEST/f'{role}_{label}_pairs.csv.gz',index=False)


if __name__=='__main__':
    with threadpool_limits(limits=2,user_api='blas'):
        main()
