"""Reconstruct the archived vetoes, pattern split and repeated density split."""
import json

import cv2
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import adjusted_rand_score

from experiments.spot_segmentation import hsu_spot_evidence as spot
from experiments import salamander_density_repeats as repeated
from experiments import salamander_density_transfer as transfer
from experiments import salamander_parent_verifier as registration
from experiments.graphs import META, OUT
from experiments.local_reference import load
from experiments.salamander_full_parent import DEST, REFERENCE, SOURCE, disagreements
from salamander.evaluation import Thresholds, cluster_labels, query_scores, unknown_tree


def density_banks(role):
    if role.startswith('new'):
        return pd.read_csv(SOURCE/f'{role}_densities.csv', dtype=str).set_index('image_id').rename_axis('image_id')
    source, runs = repeated.read_groups(role)
    combined = source[['density','all']].rename(columns={'density':'before'})
    for seed, banks in runs.items():
        for side in repeated.SIDES:
            combined[f'{seed}_{side}'] = banks[side]
    return combined


def repeat_split(frame, before, rows, counts):
    pred = before.copy()
    for name, members in repeated.eligible_groups(pd.DataFrame({'before':before,'density':frame.before}),5,12):
        pos = rows.index.get_indexer(members)
        protected = (counts[np.ix_(pos,pos)]>=24) | repeated.together(frame.loc[members,'all'])
        keep = protected.copy()
        for seed in repeated.SEEDS:
            links = protected.copy()
            for side in repeated.SIDES:
                links |= repeated.together(frame.loc[members,f'{seed}_{side}'])
            keep |= repeated.together(repeated.components(links))
        repeated.assign(pred,members,name,repeated.components(keep),'split107')
    return pred


def archive_series(path, column):
    return pd.read_csv(path, dtype={column:str}).set_index('image_id')[column]


def control(controls, role, stage, prediction, reference):
    gap = disagreements(prediction, reference.loc[prediction.index])
    controls.append(dict(role=role,stage=stage,different=gap))
    pd.DataFrame(controls).to_csv(DEST/'post_controls.csv',index=False)
    assert gap == 0, (role,stage,gap)


def d_partition(data, counts, keys, role):
    frame = data.copy()
    mask = frame.image_id.astype(int).isin(keys)
    if role == 'holdout':
        mask = frame.role.eq('holdout')
        frame.loc[~frame.role.eq('gallery'),'role'] = 'unused'
    else:
        frame['role'] = np.where(frame.split.eq('train') & ~mask,'gallery','unused')
    frame.loc[mask,'role'] = 'query'
    params = Thresholds(**json.loads((spot.ABLATION/'selected_parameters.json').read_text())['D_spots_local'])
    _, query, _, _, predicted, confidence = query_scores(frame,counts.astype(np.float32),'query')
    accepted = confidence >= params.known
    rejected, tree = unknown_tree(counts,query,accepted,params.scale)
    return pd.Series(cluster_labels(predicted,accepted,rejected,tree,params),index=query.image_id.astype(int))


def spot_pairs(data, rows, counts):
    a,b = np.triu_indices(len(rows),1)
    labels = rows.F.to_numpy()
    view = rows.orientation.to_numpy()
    take = (labels[a]==labels[b]) & (view[a]==view[b]) & np.isin(view[a],spot.VIEWS)
    i,j = rows.index.to_numpy()[a[take]],rows.index.to_numpy()[b[take]]
    return pd.DataFrame(dict(query=i,candidate=j,view=view[a[take]],method_d=counts[i,j]))


def veto(data,counts,hsu,role,controls):
    keys = hsu.index
    d = d_partition(data,counts,keys,role)
    if role in ('test','holdout'):
        dfile = (spot.ABLATION/'competition_inference/salamander_predictions.csv' if role=='test'
                 else spot.ABLATION/'D_spots_local_holdout.csv')
        control(controls,role,'D_spots',d,archive_series(dfile,'cluster'))
    rows = data[data.image_id.astype(int).isin(keys)].copy()
    rows['F'] = rows.image_id.astype(int).map(hsu)
    rows['d_cluster'] = rows.image_id.astype(int).map(d)
    pairs = spot_pairs(data,rows,counts)
    # Pairs with strong D already survive the veto independently of learned spots.
    pairs = pairs[pairs.method_d.lt(spot.WEAK_D_LIMIT)].copy()
    pairfile = DEST/f'{role}_spot_pairs.csv'
    if role in ('holdout','test'):
        path = (spot.OUT/'competition/pair_evidence.csv' if role=='test' else spot.OUT/'pairs.csv')
        old = pd.read_csv(path)
        pairs = pairs.merge(old[['query','candidate','spot','spots_comparable']],how='left',validate='one_to_one')
        assert pairs.spot.notna().all()
    elif pairfile.exists():
        saved = pd.read_csv(pairfile)
        pd.testing.assert_frame_equal(saved[pairs.columns].reset_index(drop=True),pairs.reset_index(drop=True),check_dtype=False)
        pairs = saved
    else:
        spot.add_spot_evidence(data,pairs)
        pairs.to_csv(pairfile,index=False)
    thresholds = json.loads((spot.OUT/'metrics.json').read_text())['split_ablation']['spot']['thresholds_from_tuning']
    updated, _, _ = spot.split_at_thresholds(rows,pairs,'spot',thresholds)
    return pd.Series(updated.to_numpy(dtype=str), index=rows.image_id.astype(int)).loc[keys]


def main():
    cv2.setNumThreads(1)
    cv2.setRNGSeed(49)
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision('high')
    rows, counts, _ = load()
    data = pd.read_csv(spot.ABLATION/'input_rows.csv',dtype=str).fillna('')
    assert list(rows.index) == list(data.image_id.astype(int))
    pattern_ids, features = transfer.dorsal_features()
    reg_rows, sim = registration.inputs()
    design = registration.folds()
    scores, controls = [], []
    for role in ('holdout','test','new0','new1'):
        stored = role in ('holdout','test')
        eval_role = 'eval' if role=='holdout' else role
        fold = design['original' if stored else role]
        if stored:
            with np.load(REFERENCE/f'SalamanderID2025_{role}.npz') as raw:
                hsu = pd.DataFrame({k:raw[k].astype(str) for k in ('A_HDBSCAN','A','C','F')},
                                   index=pd.Index(raw['image_ids'].astype(int),name='image_id'))
        else:
            hsu = pd.read_csv(DEST/f'{role}_hsu.csv',dtype=str).set_index('image_id')
            hsu.index = hsu.index.astype(int)
            assert set(rows.identity.loc[hsu.index]).isdisjoint(rows.identity.loc[fold['fit'].union(fold['cal'])])
        hsu['spots'] = veto(data,counts,hsu.F,role,controls)
        if stored:
            path,col = ((spot.OUT/'holdout_partitions.csv','split_spot') if role=='holdout' else
                        (spot.OUT/'competition/salamander_partitions.csv','cluster'))
            control(controls,role,'spot_veto',hsu.spots,archive_series(path,col))
        model, floor = registration.verifier(reg_rows,sim,role,fold)
        hsu['visual49'] = registration.apply(reg_rows,sim,hsu.spots,model,floor)
        if stored:
            path = transfer.pattern.DEST/f'{eval_role}_selected.csv'
            control(controls,role,'visual49',hsu.visual49,archive_series(path,'before'))
        pattern, cut = transfer.verifier(fold['fit'],fold['cal'],pattern_ids,features)
        hsu['pattern63'] = transfer.pattern_parent(hsu.visual49,pattern_ids,features,pattern,cut)
        if stored:
            control(controls,role,'pattern63',hsu.pattern63,archive_series(path,'after'))
        banks = density_banks(role)
        banks.index = banks.index.astype(int)
        hsu['density107'] = repeat_split(banks,hsu.pattern63,rows,counts)
        if stored:
            control(controls,role,'density107',hsu.density107,archive_series(repeated.DEST/f'{role}_predictions.csv','five'))
        else:
            hsu['density107_disjoint'] = hsu.density107
            mixed = pd.read_csv(DEST/f'{role}_mixed_densities.csv',dtype=str).set_index('image_id')
            mixed.index = mixed.index.astype(int)
            assert not disagreements(mixed.before.loc[hsu.index],hsu.A_HDBSCAN)
            hsu['density107'] = repeat_split(mixed,hsu.pattern63,rows,counts)
        hsu.to_csv(DEST/f'{role}_stages.csv')
        if role!='test':
            for stage, pred in hsu.items():
                for population, sub in [('all',pred),('outside_gallery',pred[~META.known_in_gallery.loc[pred.index]])]:
                    scores.append(dict(role=role,population=population,stage=stage,photos=len(sub),
                                       groups=sub.nunique(),ari=adjusted_rand_score(META.identity.loc[sub.index],sub)))
            pd.DataFrame(scores).to_csv(DEST/'evaluation.csv',index=False)
        print(role, hsu.nunique().to_dict(), flush=True)


if __name__ == '__main__':
    main()
