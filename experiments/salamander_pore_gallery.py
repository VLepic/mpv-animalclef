"""Verify one named salamander reference using independent gland and body appearances."""
import json

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import adjusted_rand_score

from experiments import salamander_bilateral_evaluation as bilateral
from experiments import salamander_dorsal_linkage as linked
from experiments.graphs import META, OUT
from experiments.local_reference import load
from experiments.salamander_anchored_cut import separate
from experiments.salamander_connected_training import designs
from experiments.salamander_reciprocal_gallery import verify

DEST = OUT / '159_salamander_pore_gallery'
CHANNELS = ('body', 'pores', 'bilateral')


def scores():
    ids, base, extra, adapted, raw = bilateral.inputs()
    regs = joblib.load(bilateral.DEST / 'models.joblib')
    a, b = np.triu_indices(len(ids), 1)
    frame = pd.DataFrame({k:v[a,b] for k,v in (base | extra).items()})
    can = (frame.right_valid >= .999).to_numpy() & (frame.left_valid >= .999).to_numpy()
    models = {}
    for fold, data in adapted.items():
        frame['adapted'] = data[a, b]
        for kind in CHANNELS:
            reg = regs[fold, kind]
            if kind == 'body':
                bank = np.zeros((len(ids), len(ids)))
                use = np.ones_like(can)
            else:
                bank = models[fold, 'body'].copy() if kind == 'bilateral' else np.full((len(ids), len(ids)), -40.)
                use = can
            v = np.clip(reg.decision_function(frame.loc[use, reg.feature_names_in_]), -40, 40)
            bank[a[use], b[use]] = bank[b[use], a[use]] = v
            models[fold, kind] = bank
    return ids, models, raw


def votes(ids, models, fold, queries, refs, hidden):
    qi = ids.get_indexer(queries)
    ri = ids.get_indexer(refs)
    assert min(qi.min(), ri.min()) >= 0
    names = META.identity.loc[refs].to_numpy(dtype=str)
    assert META.identity.loc[refs].notna().all()
    truth = META.identity.loc[queries].to_numpy()
    info = []
    for pos, index, known in zip(qi, queries, truth, strict=True):
        active = ri != pos
        if hidden:
            active &= names != known
        refpos, animal = ri[active], names[active]
        margins, top_names = [], []
        for source in CHANNELS:
            matrix = models[fold, source]
            similarities = matrix[pos, refpos]
            best = similarities.argmax()
            candidate = animal[best]
            other = animal != candidate
            forward = similarities[best] - similarities[other].max()
            backward = similarities[best] - matrix[refpos[best], refpos[other]].max()
            margins.append(min(forward, backward))
            top_names.append(candidate)
        present = known in animal if pd.notna(known) else None
        info.append(dict(query=index, fold=fold, hidden=hidden, truth=known, present=present,
                         body_name=top_names[0], body_score=margins[0], both_name=top_names[2],
                         both_score=min(margins) if len(set(top_names)) == 1 else -np.inf))
    return pd.DataFrame(info)


def choose(df, method):
    name, confidence = method + '_name', method + '_score'
    ranked = df[df[confidence] >= 0].sort_values(confidence, ascending=False, kind='stable')
    correct = ranked[name] == ranked.truth
    wrong_unknown = (~ranked.present.astype(bool)).cumsum()
    identities = (~ranked.truth.where(correct).duplicated() & correct).cumsum()
    photos = (~ranked['query'].where(correct).duplicated() & correct).cumsum()
    eligible = (correct.cumsum().to_numpy() / np.arange(1, len(ranked)+1) >= .98) & (
        wrong_unknown <= .01*(~df.present.astype(bool)).sum()) & (photos >= 12) & (identities >= 6)
    accepted = ranked.loc[eligible & ~ranked[confidence].duplicated(keep='last'), confidence]
    return float(accepted.min()) if len(accepted) else None


def consensus(data, cuts, method):
    rows = []
    for query, records in data.groupby('query'):
        ballots = []
        for record in records.to_dict('records'):
            threshold = cuts[record['fold'], method]
            if threshold is not None and record[method+'_score'] >= threshold:
                ballots.append(record[method+'_name'])
        count = pd.Series(ballots, dtype=str).value_counts()
        name = count.index[0] if len(count) and count.iloc[0] >= 2 else None
        ex = records.iloc[0]
        rows.append(dict(query=query, anchor=name, truth=ex.truth, present=ex.present, votes=len(ballots)))
    result = pd.DataFrame(rows).set_index('query')
    result['pass'] = result.anchor.notna()
    return result


def edit(base, votes, scores, raw, ids, mode):
    updated = base.astype(str).copy()
    accepted = votes.loc[votes['pass'], 'anchor']
    groups = []
    for name, group in base.groupby(base, sort=False).groups.items():
        if not META.orientation.loc[group].eq('top').all():
            continue
        supplied = accepted.reindex(group)
        if mode == 'merge':
            if supplied.notna().all() and supplied.nunique() == 1:
                updated.loc[group] = 'gallery159_' + supplied.iloc[0]
        elif len(group) >= 12:
            loc = ids.get_indexer(group)
            assert loc.min() >= 0
            labels, state = separate(group, votes.reindex(group), scores[np.ix_(loc,loc)], raw[np.ix_(loc,loc)], 'model')
            if state == 'cut':
                updated.loc[group] = [f'gland159_{name}_{part}' for part in labels]
            groups.append(dict(group=name, photos=len(group), named=supplied.notna().sum(),
                               names=supplied.nunique(), state=state))
    return updated, groups


def differences(before, after, clean):
    y = META.identity.loc[before.index]
    a, b = np.triu_indices(len(y), 1)
    orig = before.to_numpy()[a] == before.to_numpy()[b]
    changed = after.to_numpy()[a] == after.to_numpy()[b]
    take = orig != changed
    a, b = a[take], b[take]
    keys = before.index.to_numpy()
    known = y.notna().to_numpy()[a] & y.notna().to_numpy()[b]
    held = y.isin(clean).to_numpy()
    same = y.to_numpy()[a] == y.to_numpy()[b]
    return pd.DataFrame(dict(a=np.minimum(keys[a],keys[b]), b=np.maximum(keys[a],keys[b]), added=changed[take],
                             known=known, held=held[a]&held[b], correct=known & (same==changed[take])))


def quality(v, panel, kind, scenario):
    accept = v[v['pass'] & v.truth.notna()]
    return dict(panel=panel, method=kind, scenario=scenario, queries=len(v), assigned=v['pass'].sum(),
                known_assigned=len(accept), correct=int(accept.anchor.eq(accept.truth).sum()),
                unknown_accepted=int(accept.present.eq(False).sum()), identities=accept.loc[accept.anchor.eq(accept.truth),'truth'].nunique())


def main():
    ids, models, raw = scores()
    labelled = ids[META.identity.loc[ids].notna()]
    design, control, target = designs()
    clean = set(META.identity.loc[np.r_[control, target]])
    held = labelled[META.identity.loc[labelled].isin(clean)]
    limits, events = {}, []
    for fold, parts in design.items():
        query = ids[ids.isin(parts['cal'])]
        refs = ids[ids.isin(parts['fit'].union(parts['cal']))]
        assert not clean.intersection(META.identity.loc[refs])
        calibration = pd.concat([votes(ids, models, fold, query, refs, hide) for hide in (False, True)])
        for kind in ('body', 'both'):
            limits[fold, kind] = choose(calibration, kind)
        events.append(calibration)
    pd.concat(events).to_csv(DEST / 'calibration.csv.gz', index=False)
    (DEST / 'thresholds.json').write_text(json.dumps({f:{k:limits[f,k] for k in ('body','both')} for f in design}, indent=2)+'\n')
    parents = linked.evaluation_sets()[4]
    for name in ('new0_uniform', 'new1_uniform', 'holdout_uniform'):
        parents[name] = pd.read_csv(OUT / f'147_salamander_mixed_panels/{name}_predictions.csv').set_index('image_id').majority
    for name in ('new0', 'new1', 'holdout'):
        parents[name] = pd.read_csv(OUT / f'146_salamander_majority/{name}_predictions.csv').set_index('image_id').majority
    scenes = [('reserved', held, labelled, hide) for hide in (False, True)]
    for name, base in parents.items():
        q = base.index[META.orientation.loc[base.index].eq('top')]
        scenes.append((name, q, labelled.difference(base.index), False))
    prior_rows, prior_raw, _ = load()
    probs = np.median(np.stack([expit(models[f, 'bilateral']) for f in design]), axis=0)
    rankings, checked, audit, edits, decisions = [], [], [], [], []
    for name, query, refs, hide in scenes:
        score = pd.concat([votes(ids, models, f, query, refs, hide) for f in design])
        scenario = 'hidden' if hide else 'available'
        controls = verify(prior_rows, prior_raw, query, refs, hidden=hide)
        controls = controls[controls['mode'] == 'reciprocal'].copy()
        controls['present'] = score.drop_duplicates('query').set_index('query').present.reindex(controls.index)
        options = {'rule81':controls, **{k:consensus(score, limits, k) for k in ('body','both')}}
        for method, v in options.items():
            rankings.append(quality(v,name,method,scenario))
            checked.append(v[['anchor','pass','truth','present']].assign(panel=name,method=method,scenario=scenario))
            if name == 'reserved':
                continue
            base = parents[name]
            for operation in ('merge','split'):
                pred, groups = edit(base, v, probs, raw, ids, operation)
                pairs = differences(base, pred, clean)
                groups = [dict(panel=name,method=method,**g) for g in groups]
                decisions.extend(groups)
                delta = None
                clean_only = META.identity.loc[base.index].isin(clean)
                if clean_only.sum() >= 2:
                    y = META.identity.loc[base.index[clean_only]]
                    delta = adjusted_rand_score(y,pred[clean_only]) - adjusted_rand_score(y,base[clean_only])
                audit.append(dict(panel=name,method=method,operation=operation,changed=len(pairs),known=pairs.known.sum(),
                                  held=pairs.held.sum(),held_correct=pairs.loc[pairs.held,'correct'].sum(),
                                  held_images=clean_only.sum(),held_ari_delta=delta))
                edits.append(pairs.assign(panel=name,method=method,operation=operation))
                if method=='both':
                    pred.rename('prediction').to_csv(DEST / f'{name}_{operation}.csv')
        print(name, scenario, flush=True)
    pd.DataFrame(rankings).to_csv(DEST / 'quality.csv', index=False)
    pd.concat(checked).to_csv(DEST / 'votes.csv.gz')
    pd.DataFrame(decisions).to_csv(DEST / 'large_groups.csv', index=False)
    pd.DataFrame(audit).to_csv(DEST / 'evaluation.csv', index=False)
    edges = pd.concat(edits, ignore_index=True)
    edges.to_csv(DEST / 'changes.csv.gz', index=False)
    summary = []
    for op in ('merge','split'):
        df = edges[(edges.method=='both') & (edges.operation==op)]
        known = df[df.held].drop_duplicates(['a','b'])
        summary.append(dict(operation=op,test_changed=int((df.panel=='test').sum()),
                            unique_held=len(known),held_correct=int(known.correct.sum())))
    pd.DataFrame(summary).to_csv(DEST / 'summary.csv', index=False)
    print(summary,flush=True)


if __name__ == '__main__':
    main()
