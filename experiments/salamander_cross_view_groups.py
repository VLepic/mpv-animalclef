"""Require same-view support within groups joined through a gland match."""
import argparse
import hashlib
import json

import cv2
import numpy as np
import pandas as pd
import torch
from scipy.sparse.csgraph import connected_components
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from experiments.hsu_reproduction.data import SALAMANDER, splits as hsu_splits
from experiments.hsu_reproduction.local import LocalEvidence, calibration_rows
from experiments.hsu_reproduction.stage_a import fit_calibrations
from experiments import salamander_gallery_panels as panels
from experiments import salamander_gland_registration as reg
from experiments.graphs import META, OUT
from experiments.local_reference import load, spot_baseline
from experiments.salamander_gland_evaluate import merge, reciprocal
from experiments.turtle_parent import evaluate

DEST = OUT/'99_salamander_cross_view_groups'


def prepare():
    keys,bases = reg.splits()
    all_rows,spots,_ = load()
    rows = all_rows[all_rows.split.eq('train')].sort_index()
    add = rows.index.difference(keys['fit'].union(keys['cal']).union(keys['common']))
    other = add.difference(keys['extra'])
    full = add.union(keys['common']).sort_values()
    assert len(other)==167 and len(add)==334 and len(full)==718
    assert set(rows.loc[full].identity).isdisjoint(rows.loc[keys['fit'].union(keys['cal'])].identity)
    new = {'other':other,'additional':add,'full':full}
    reg.build(new,DEST)
    data = {}
    need = [role for role in new if not (DEST/f'{role}_bases.csv').exists()]
    if need:
        _,_,views = hsu_splits()
        gallery = views[SALAMANDER]['gallery']
        cal = fit_calibrations(SALAMANDER,gallery,LocalEvidence(SALAMANDER,'gallery',calibration_rows(gallery),512))
        frame = rows.reset_index()
        frame.image_id = frame.image_id.astype(str)
        evidence = panels.shared_evidence(frame)
        models = {n:panels.pooled(n,panels.DENSITY/'embeddings') for n in ('miew_ft','dino')}
        for role in need:
            ids = new[role]
            base = panels.density(role,ids,rows,models,evidence,cal,DEST)
            values = pd.DataFrame({'density':base},index=ids)
            if role!='other':
                values['gallery'] = spot_baseline(all_rows,spots,ids,rows.index.difference(ids))
            values.to_csv(DEST/f'{role}_bases.csv')
    for role,ids in new.items():
        frame = pd.read_csv(DEST/f'{role}_bases.csv',dtype=str).set_index('image_id')
        frame.index = frame.index.astype(int)
        assert np.array_equal(frame.index,ids)
        data[role] = dict(frame.items())
    data.update({role:{'parent':base} for role,base in bases.items()})
    return data,all_rows,spots


def trained_votes(roles):
    train = pd.read_csv(reg.DEST/'fit_pairs.csv.gz')
    rules = json.loads((reg.DEST/'rules.json').read_text())
    models = {}
    for method,columns in [('combined',reg.GEOMETRY+['global_score']),('dots',reg.GEOMETRY)]:
        fit = train[train.valid.eq(1)] if method=='dots' else train
        model = make_pipeline(StandardScaler(),LogisticRegression(C=.3,max_iter=500))
        models[method] = (columns,model.fit(fit[columns],fit.same))
    ballots = {}
    for role in roles:
        root = reg.DEST if role in ('common','extra','test') else DEST
        frame = pd.read_csv(root/f'{role}_pairs.csv.gz')
        accepted = {}
        for method,(columns,model) in models.items():
            f = frame[frame.valid.eq(1)].copy() if method=='dots' else frame.copy()
            f['score'] = model.predict_proba(f[columns])[:,1]
            v = reciprocal(f)
            accepted[method] = v[v.score.ge(rules[method])]
        both = accepted['combined'].merge(accepted['dots'][['top','right']],on=['top','right'],validate='one_to_one')
        ballots[role] = {'combined':accepted['combined'],'both':both}
    return ballots


def coverage(base,rows,spots):
    group_sets = {}
    for group,ids in base.groupby(base,sort=False).groups.items():
        pos = rows.index.get_indexer(ids)
        assert min(pos)>=0
        view = rows.loc[ids].orientation.unique()
        if len(view)!=1 or view[0] not in ('top','right'):
            continue
        scores = spots[np.ix_(pos,pos)]
        group_sets[group] = {limit:connected_components(scores>=limit,directed=False,return_labels=False)==1
                             for limit in (24,48)}
    return {limit:set(g for g,b in group_sets.items() if not limit or b[limit]) for limit in (0,24,48)}


def run():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    panels_by_role,rows,spots = prepare()
    ballots = trained_votes(panels_by_role)
    results,changes,edges = [],[],[]
    for role,bases in panels_by_role.items():
        for parent,base in bases.items():
            verified = coverage(base,rows,spots)
            truth = None if role=='test' else META.loc[base.index].identity
            predictions = pd.DataFrame({'before':base})
            for method,table in ballots[role].items():
                for limit,groups in verified.items():
                    eligible = table[table.top.map(base).isin(groups)&table.right.map(base).isin(groups)]
                    pred = merge(base,eligible,0.,'groups')
                    key = f'{method}_{limit}'
                    predictions[key] = pred
                    stats = evaluate(role,0,base,pred,truth)
                    results.append(dict(parent=parent,method=method,limit=limit,**stats))
                    a,b = np.triu_indices(len(base),1)
                    mask = (base.values[a]!=base.values[b]) & (pred.values[a]==pred.values[b])
                    ids = base.index.to_numpy()
                    delta = pd.DataFrame({'a':ids[a[mask]],'b':ids[b[mask]]})
                    delta['correct'] = np.nan if truth is None else truth.values[a[mask]]==truth.values[b[mask]]
                    changes.append(delta.assign(role=role,parent=parent,method=method,limit=limit))
                    made = eligible[eligible.top.map(base).ne(eligible.right.map(base)) &
                                    eligible.top.map(pred).eq(eligible.right.map(pred))]
                    edges.append(made[['top','right','score','same']].assign(role=role,parent=parent,method=method,limit=limit))
            predictions.to_csv(DEST/f'{role}_{parent}_predictions.csv')
    pd.DataFrame(results).to_csv(DEST/'evaluation.csv',index=False)
    pd.concat(changes,ignore_index=True).to_csv(DEST/'added_pairs.csv.gz',index=False)
    pd.concat(edges,ignore_index=True).to_csv(DEST/'direct_links.csv',index=False)


def export_reserve():
    from experiments.competition_graph import export

    parent = OUT/'63_salamander_pattern/autonomous.csv'
    assert hashlib.sha256(parent.read_bytes()).hexdigest() == 'b7114c074e006dfb6d3bbf7f3817b5cf821fa78f7cd4953d5b48bbd6f4f8c78c'
    result = pd.read_csv(DEST/'test_parent_predictions.csv').set_index('image_id')
    labels = pd.read_csv(parent).set_index('image_id').loc[result.index,'cluster']
    assert labels.equals(result.before)
    stats = pd.read_csv(DEST/'evaluation.csv')
    selected = stats[stats.method.eq('both') & stats.limit.eq(48)]
    common = selected[selected.era.eq('common')].iloc[0]
    assert common.beneficiaries>=2 and common.correct_added>=.9*common.added and common.delta>0
    assert selected.loc[selected.era.ne('test'),'delta'].ge(0).all()
    assert selected.loc[selected.era.eq('test'),'added'].item()==1
    export(parent,{SALAMANDER:result.both_48},DEST,filename='mloci_spojeni_podle_tecek_za_okem.csv')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--export',action='store_true',help='Write the selected local reserve using the saved evaluation')
    args = parser.parse_args()
    with threadpool_limits(limits=4,user_api='blas'):
        if args.export:
            export_reserve()
        else:
            run()
