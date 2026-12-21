"""Measure repeatability of cross-view gland matches across held-out individuals."""
import cv2
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiments import salamander_cross_view_groups as groups
from experiments import salamander_gland_registration as reg
from experiments import salamander_same_day_glands as calendar
from experiments.graphs import META, OUT
from experiments.local_reference import load
from experiments.salamander_gland_evaluate import merge, reciprocal, threshold
from experiments.turtle_parent import evaluate

DEST = OUT/'101_salamander_gland_crossfit'


def partition(ids,rng):
    # Shuffle before balancing by size, to randomize ties as well as fold assignment.
    sizes = META.loc[ids].identity.value_counts()
    names = rng.permutation(sizes.index).tolist()
    # Very large identities always landing together would make the repetitions correlated.
    first,second = [],[]
    totals = [0,0]
    for name in names:
        side = int(rng.integers(2)) if totals[0]==totals[1] else int(totals[1]<totals[0])
        (first,second)[side].append(name)
        totals[side] += int(sizes[name])
    return [ids[META.loc[ids].identity.isin(x)] for x in (first,second)]


def sources():
    keys,bases = calendar.panels()
    outer = {}
    for k in range(2):
        role = f'panel{k}'
        with np.load(OUT/'77_salamander_density'/f'{role}_density.npz') as data:
            ids = pd.Index(data['image_id'],name='image_id')
            base = pd.Series(data['base'].astype(str),index=ids)
        outer[role] = ids
        bases[role] = {'density':base}
    assert set(META.loc[outer['panel0']].identity).isdisjoint(META.loc[outer['panel1']].identity)
    pools = {**outer,'original':keys['fit'].union(keys['cal'])}
    runs,roles,log = {},{},[]
    for name,ids in pools.items():
        rng = np.random.default_rng(101)
        roles[name] = ['panel1' if name=='panel0' else 'panel0','test'] if name!='original' else [k for k in bases if not k.startswith('panel')]
        for role in roles[name]:
            if role!='test':
                indices = next(iter(bases[role].values())).index
                assert set(META.loc[ids].identity).isdisjoint(META.loc[indices].identity)
        for rep in range(3):
            cuts = partition(ids,rng)
            assert not set(META.loc[cuts[0]].identity).intersection(META.loc[cuts[1]].identity)
            for k,selected in enumerate(cuts):
                key = f'{name}_r{rep}_{k}'
                runs[key] = selected
                log.append(pd.DataFrame({'pool':name,'repeat':rep,'side':k,'image_id':selected}))
    pd.concat(log,ignore_index=True).to_csv(DEST/'splits.csv',index=False)
    return runs,outer,roles,bases


def scored(model,frame,cols):
    return frame.assign(score=model.predict_proba(frame[cols])[:,1])


def train_runs(runs,roles,targets):
    configs,ballots = [],[]
    tables = {k:pd.read_csv(DEST/f'{k}_pairs.csv.gz') for k in runs}
    for pool,roleset in roles.items():
        for rep in range(3):
            for side in range(2):
                run = 2*rep+side
                fit = tables[f'{pool}_r{rep}_{side}']
                cal = tables[f'{pool}_r{rep}_{1-side}']
                accepted = {}
                for method,columns in [('combined',reg.GEOMETRY+['global_score']),('dots',reg.GEOMETRY)]:
                    learn = fit[fit.valid.eq(1)] if method=='dots' else fit
                    val = cal[cal.valid.eq(1)] if method=='dots' else cal
                    model = make_pipeline(StandardScaler(),LogisticRegression(C=.3,max_iter=500))
                    model.fit(learn[columns],learn.same)
                    measured = scored(model,val,columns)
                    cut = threshold(measured)
                    v = reciprocal(measured)
                    good = v.iloc[:0] if cut is None else v[v.score.ge(cut)]
                    configs.append(dict(pool=pool,run=run,method=method,fit=len(learn),fit_true=int(learn.same.sum()),
                                        cal=len(val),cal_true=int(val.same.sum()),cut=cut,accepted=len(good),right=int(good.same.sum())))
                    for role in roleset:
                        t = targets[role]
                        if method=='dots':
                            t = t[t.valid.eq(1)]
                        frame = reciprocal(scored(model,t,columns))
                        accepted[method,role] = frame.iloc[:0] if cut is None else frame[frame.score.ge(cut)]
                for role in roleset:
                    combined = accepted['combined',role][['top','right','score','same']].copy()
                    both = combined.merge(accepted['dots',role][['top','right']],on=['top','right'])
                    for method,g in [('combined',combined),('both',both)]:
                        ballots.append(g.assign(pool=pool,run=run,role=role,method=method))
    pd.DataFrame(configs).to_csv(DEST/'calibration.csv',index=False)
    return pd.concat(ballots,ignore_index=True)


def aggregate(votes):
    g = votes.groupby(['top','right']).agg(count=('run','nunique'),mean=('score','mean')).reset_index()
    return g.assign(score=g['count']+g['mean'])


def assess(bases,votes,roles,rows,spots):
    results,links,edits,levels = [],[],[],[]
    for role,parents in bases.items():
        sources = [pool for pool,v in roles.items() if role in v]
        options = {}
        for method in ('combined','both'):
            for minimum in (4,6):
                per_pool = {}
                for pool in sources:
                    sub = votes[votes.pool.eq(pool)&votes.role.eq(role)&votes.method.eq(method)]
                    counts = aggregate(sub)
                    selected = counts[counts['count'].ge(minimum)]
                    per_pool[pool] = selected
                    options[pool,method,minimum] = selected
                    levels.append(counts.assign(role=role,pool=pool,method=method,minimum=minimum))
                if role=='test':
                    both = per_pool['panel0'].merge(per_pool['panel1'],on=['top','right'],suffixes=('_0','_1'))
                    options['two_panels',method,minimum] = both.assign(score=np.minimum(both.score_0,both.score_1))
        for parent,base in parents.items():
            covered = groups.coverage(base,rows,spots)[48]
            preds = pd.DataFrame({'before':base})
            for (pool,method,minimum),selected in options.items():
                usable = selected[selected.top.map(base).isin(covered)&selected.right.map(base).isin(covered)]
                pred = merge(base,usable,0.,'groups')
                preds[f'{pool}_{method}_{minimum}'] = pred
                done = usable[usable.top.map(base).ne(usable.right.map(base)) & usable.top.map(pred).eq(usable.right.map(pred))]
                tag = dict(role=role,parent=parent,pool=pool,method=method,minimum=minimum)
                links.append(done[['top','right','score']].assign(**tag))
                a,b = np.triu_indices(len(base),1)
                new = (base.values[a]!=base.values[b])&(pred.values[a]==pred.values[b])
                pairs = pd.DataFrame({'a':base.index[a[new]],'b':base.index[b[new]]})
                pairs['correct'] = np.nan if role=='test' else pairs.a.map(META.identity).eq(pairs.b.map(META.identity))
                edits.append(pairs.assign(**tag))
                for label in (['all'] if role=='test' else ['all','unseen']):
                    subset = base.index if label=='all' else base.index[~META.loc[base.index].known_in_gallery]
                    truth = None if role=='test' else META.loc[subset].identity
                    if not len(subset):
                        continue
                    stats = evaluate(role,0,base.loc[subset],pred.loc[subset],truth)
                    results.append(dict(selection=label,votes=len(selected),**tag,**stats))
            preds.to_csv(DEST/f'{role}_{parent}_predictions.csv')
    pd.concat(levels,ignore_index=True).drop(columns='minimum').drop_duplicates().to_csv(DEST/'vote_counts.csv.gz',index=False)
    pd.DataFrame(results).to_csv(DEST/'evaluation.csv',index=False)
    pd.concat(links,ignore_index=True).to_csv(DEST/'direct_links.csv',index=False)
    pd.concat(edits,ignore_index=True).to_csv(DEST/'added_pairs.csv.gz',index=False)


def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    runs,outer,roles,bases = sources()
    reg.build({**outer,**runs},DEST)
    targets = {}
    for role in bases:
        root = DEST if role in outer else reg.DEST if role in ('common','extra','test') else groups.DEST
        targets[role] = pd.read_csv(root/f'{role}_pairs.csv.gz')
    votes = train_runs(runs,roles,targets)
    votes.to_csv(DEST/'individual_votes.csv.gz',index=False)
    rows,spots,_ = load()
    assess(bases,votes,roles,rows,spots)


if __name__ == '__main__':
    main()
