"""Rebuild turtle groups on two prospective panels for the within-day rule."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments import turtle_reciprocal_panels as previous
from experiments import turtle_seasons as seasons
from experiments.turtle_scute_data import DEST as SCUTES

DEST = previous.OUT/'125_turtle_same_day_body'


def plan(meta):
    older = pd.read_csv(SCUTES/'photos.csv')
    last = pd.read_csv(previous.DEST/'photos.csv')
    known = pd.concat([older,last])
    development = older.loc[older.role.isin(['cal','fit']),'identity']
    available = meta[meta.split.eq('train') & meta.role.ne('gallery') & ~meta.index.isin(known.image_id)
                     & ~meta.identity.isin(development)]
    fresh = available[~available.date.isin(known.date)]
    other = available[~available.date.isin(fresh.date) & ~available.identity.isin(fresh.identity)]
    quotas = meta[meta.split.eq('test')].groupby('date').size()
    ids = previous.year_sample(other,quotas,np.random.default_rng(125))
    result = {'fresh_days':fresh.index.sort_values(),'other_animals':pd.Index(sorted(ids),name='image_id')}
    parts = [meta.loc[ix,['identity','date','year','role']].assign(panel=role) for role,ix in result.items()]
    assert not set(parts[0].identity).intersection(parts[1].identity)
    assert not set(parts[0].date).intersection(parts[1].date)
    both = pd.concat(parts)
    assert both.index.is_unique and not both.index.isin(known.image_id).any() and not both.identity.isin(development).any()
    both.to_csv(DEST/'photos.csv')
    both.groupby(['panel','date']).size().rename('photos').to_csv(DEST/'daily_profile.csv')
    return result


if __name__=='__main__':
    with threadpool_limits(limits=4,user_api='blas'):
        meta,banks = seasons.load()
        previous.rebuild(meta,banks,plan(meta),DEST)
