"""Use earlier labelled sightings to verify turtle identities across calendar years."""
from collections import defaultdict
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, normalize
from torch import from_numpy, inference_mode

from experiments import graphs
from experiments.turtle_parent import evaluate

DEST = graphs.OUT/'93_turtle_historical_identity'
SEASONS = graphs.OUT/'75_turtle_unseen_seasons'
SPARSE = graphs.OUT/'76_turtle_sparse'
METHODS = [(model, visits) for model in ('frozen','adapted') for visits in (1,2)]
SCENARIOS = ('full','half0','half1')
FEATURES = ['miew_score','miew_margin','miew_votes','body_score','body_margin','body_votes','photos']


def sources():
    meta = graphs.META[graphs.META.dataset.eq(graphs.NAMES['turtle'])].copy()
    meta['year'] = pd.to_datetime(meta.date).dt.year
    files = {'miew':(graphs.OUT/'71_turtle_seasons/embeddings/SeaTurtleID2022/all_miew.npz','image_ids','vectors')}
    for model in ('frozen','adapted'):
        files[model] = (graphs.OUT/'60_species_lora/turtle/vectors.npz','image_id',model)
    banks = {}
    for model, (path,key,value) in files.items():
        with np.load(path) as data:
            pos = pd.Index(data[key].astype(int)).get_indexer(meta.index)
            assert (pos >= 0).all()
            banks[model] = from_numpy(normalize(data[value][pos]).astype('float32')).cuda()
    panels = {}
    for role in ('2019_20','2021_22','sparse','common','test'):
        folder = SPARSE if role == 'sparse' else SEASONS
        panels[role] = pd.read_csv(folder/(role+'_groups.csv'),dtype={'independent':str}).set_index('image_id').independent
    return meta, banks, panels


def unit(group,year,cutoff,ids):
    return dict(group=group,year=int(year),cutoff=int(cutoff),ids=list(ids))


def samples(meta,panels):
    heldout = set()
    for role,base in panels.items():
        if role != 'test':
            heldout.update(meta.loc[base.index].identity)
    pool = meta[meta.split.eq('train') & meta.role.ne('gallery') & ~meta.identity.isin(heldout)]
    cal = pool[pool.year.between(2017,2018)]
    fit = pool[pool.year.between(2012,2016) & ~pool.identity.isin(cal.identity)]
    assert set(fit.identity).isdisjoint(cal.identity)
    rng = np.random.default_rng(93)
    units = {}
    for role,frame in [('fit',fit),('cal',cal)]:
        groups = []
        for (_, year), batch in frame.groupby(['identity','year']):
            for size in (1,2,4,8):
                order = rng.permutation(batch.index)
                for block in range(min(4,len(batch)//size)):
                    ids = order[block*size:(block+1)*size]
                    groups.append(unit(str(len(groups)),year,year,ids))
        units[role] = groups
    for role,base in panels.items():
        rows = meta.loc[base.index].assign(group=base)
        groups = []
        for group,part in rows.groupby('group'):
            cutoff = part.year.min() if role=='common' else rows.year.min()
            for year,block in part.groupby('year'):
                groups.append(unit(group,year,cutoff,block.index))
        units[role] = groups
    return units


@inference_mode()
def visit_scores(meta, banks, ids, history):
    # Ordered by individual and date so that reduceat pools photographs of
    # each encounter before selecting two distinct reference dates.
    history = history.sort_values(['identity','date'])
    labels = history.identity.to_numpy()
    dates = history.date.to_numpy()
    first_day = np.flatnonzero(np.r_[True, (labels[1:]!=labels[:-1]) | (dates[1:]!=dates[:-1])])
    day_names = labels[first_day]
    first_id = np.flatnonzero(np.r_[True,day_names[1:]!=day_names[:-1]])
    counts = np.diff(np.r_[first_id,len(first_day)])
    names = day_names[first_id]
    output = {}
    q,r = meta.index.get_indexer(ids),meta.index.get_indexer(history.index)
    for model, bank in banks.items():
        sims = (bank[q] @ bank[r].T).cpu().numpy()
        daily = np.maximum.reduceat(sims,first_day,axis=1)
        best = np.maximum.reduceat(daily,first_id,axis=1)
        two = best.copy()
        for i in np.flatnonzero(counts>=2):
            part = daily[:,first_id[i]:first_id[i]+counts[i]]
            two[:,i] = np.partition(part,-2,axis=1)[:,-2:].mean(axis=1)
        output[model,1] = best
        output[model,2] = two
    return names, counts, output


def winner(values,positions,weights,enabled):
    by_photo = values[positions][:,enabled]
    scores = weights @ by_photo
    rank = np.argsort(-scores,kind='stable')[:2]
    first, second = rank
    votes = weights @ (np.argmax(by_photo,axis=1)==first)
    return int(enabled[first]), (float(scores[first]),float(scores[first]-scores[second]),float(votes))


def features(role, units, meta, banks, panel, halves):
    records = []
    for cutoff in sorted({item['cutoff'] for item in units}):
        batch = [u for u in units if u['cutoff']==cutoff]
        ids = pd.Index(sorted({key for u in batch for key in u['ids']}))
        history = meta[meta.split.eq('train') & meta.year.lt(cutoff)]
        if panel is not None:
            history = history[~history.index.isin(panel.index)]
        if history.identity.nunique() >= 2:
            names,counts,values = visit_scores(meta,banks,ids,history)
        else:
            names,counts,values = np.array([]),np.array([]),{}
        for u in batch:
            rows = meta.loc[u['ids']]
            pos = ids.get_indexer(rows.index)
            weights = 1/rows.groupby('date').date.transform('size').to_numpy()
            weights /= weights.sum()
            identities = rows.identity.dropna().unique()
            true = identities[0] if len(identities)==1 else None
            for scenario in SCENARIOS if panel is None else ('full',):
                enabled = np.arange(len(names))
                if scenario != 'full':
                    enabled = enabled[np.isin(names,list(halves[scenario]))]
                for visits in (1,2):
                    winners = {k:winner(values[k,visits],pos,weights,enabled) for k in banks} if len(enabled)>=2 else {}
                    for model in ('frozen','adapted'):
                        row = dict(role=role,group=u['group'],year=u['year'],cutoff=cutoff,photos=len(pos),
                                   method=model+str(visits),scenario=scenario,true_identity=true,
                                   identities=len(identities),known=true in names[enabled],
                                   eligible=False,candidate=None,correct=False)
                        if winners:
                            i,left = winners['miew']
                            j,right = winners[model]
                            row.update(zip(FEATURES[:6],left+right,strict=True))
                            if i==j and counts[i]>=visits:
                                row.update(eligible=True,candidate=names[i],correct=true==names[i])
                        records.append(row)
    return pd.DataFrame(records)


def probability(frame,model):
    values = np.zeros(len(frame))
    use = frame.eligible.to_numpy()
    if model is not None and use.any():
        values[use] = model.predict_proba(frame.loc[use,FEATURES])[:,1]
    return values


def calibrate(rows):
    rules,checks = {}, []
    for method,group in rows.groupby('method'):
        fit = group[group.role.eq('fit') & group.eligible]
        model = None
        if fit.correct.nunique()==2:
            model = make_pipeline(StandardScaler(),LogisticRegression(C=.5,max_iter=500))
            weights = 1/fit.groupby('true_identity').true_identity.transform('size').to_numpy()
            model.fit(fit[FEATURES],fit.correct,logisticregression__sample_weight=weights/weights.mean())
        rows.loc[group.index,'confidence'] = probability(group,model)
        cal = rows.loc[group.index]
        cal = cal[cal.role.eq('cal') & cal.eligible]
        rules[method] = None
        for cut in np.sort(cal.confidence.unique()):
            select = cal[cal.confidence>=cut]
            valid = []
            for label,block in [('full',select[select.scenario.eq('full')]),('half',select[select.scenario.ne('full')])]:
                correct = block[block.correct]
                valid.append(len(block)>0 and len(correct)>=.99*len(block) and correct.true_identity.nunique()>=5)
                checks.append(dict(method=method,cut=cut,scenario=label,accepted=len(block),right=len(correct),
                                   correct_animals=correct.true_identity.nunique()))
            if all(valid) and rules[method] is None:
                rules[method] = float(cut)
        threshold = rules[method]
        rows.loc[group.index,'accepted'] = False if threshold is None else group.eligible & rows.loc[group.index,'confidence'].ge(threshold)
    pd.DataFrame(checks).to_csv(DEST/'calibration.csv',index=False)
    (DEST/'rules.json').write_text(json.dumps(rules,indent=2)+'\n')
    return rows


def repair(base,units,choices):
    cut,merge = base.copy(),base.copy()
    by_group = defaultdict(list)
    claimed = defaultdict(set)
    for item in units:
        group,year = item['group'],item['year']
        candidate = choices.get((group,year))
        by_group[group].append((candidate,item['ids']))
        if candidate is not None:
            claimed[candidate].add(group)
    for group,parts in by_group.items():
        names = {name for name,_ in parts}
        if None not in names and len(names)>1:
            for name in sorted(names)[1:]:
                for candidate,ids in parts:
                    if candidate==name:
                        cut.loc[ids] = f'{group}_historie93_{name}'
    years = {item['group']:item['year'] for item in units}
    for groups in claimed.values():
        if len(groups)==2:
            one,two = sorted(groups)
            if len(by_group[one])==len(by_group[two])==1 and years[one]!=years[two]:
                merge.loc[base.eq(two)] = one
    return {'split':cut,'merge':merge}


def main():
    meta,banks,panels = sources()
    units = samples(meta,panels)
    names = np.random.default_rng(93).permutation(sorted(meta.identity.dropna().unique()))
    halves = dict(zip(('half0','half1'),np.array_split(names,2),strict=True))
    observations = []
    membership = []
    for role,items in units.items():
        observations.append(features(role,items,meta,banks,panels.get(role),halves))
        for item in items:
            membership.extend((role,item['group'],item['year'],key) for key in item['ids'])
    pd.DataFrame(membership,columns=['role','group','year','image_id']).to_csv(DEST/'members.csv',index=False)
    scores = calibrate(pd.concat(observations,ignore_index=True))
    for column in ('correct','known'):
        scores[column] = scores[column].astype('boolean').mask(scores.role.eq('test'))
    scores.to_csv(DEST/'observations.csv.gz',index=False)
    results = []
    for role,base in panels.items():
        actual = scores[scores.role.eq(role) & scores.accepted.eq(True)]
        methods = {}
        for model,visits in METHODS:
            key = model+str(visits)
            group = actual[actual.method.eq(key)]
            methods[key] = dict(zip(zip(group.group,group.year),group.candidate))
        methods['agreement'] = {key:v for key,v in methods['adapted2'].items() if methods['frozen2'].get(key)==v}
        truth = None if role=='test' else meta.loc[base.index].identity
        predictions = pd.DataFrame({'before':base})
        for key,assignments in methods.items():
            for action,pred in repair(base,units[role],assignments).items():
                predictions[key+'_'+action] = pred
                report = evaluate(role,0,base,pred,truth)
                assert report['added' if action=='split' else 'removed']==0
                results.append(dict(method=key,action=action,accepted_units=len(assignments),**report))
        predictions.to_csv(DEST/(role+'_predictions.csv'))
    pd.DataFrame(results).to_csv(DEST/'evaluation.csv',index=False)


if __name__ == '__main__':
    main()
