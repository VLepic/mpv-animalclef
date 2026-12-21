"""Measure the same-day head rule on re-sampled two- and three-image turtle groups."""
from itertools import product

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from experiments import turtle_cross_side_evaluation as head
from experiments import turtle_transfer_evaluation as transfer
from experiments.graphs import META, OUT
from experiments.turtle_cross_side_transfer import DEST as FRESH, FULL
from experiments.turtle_same_day_body import STAGES, panels
from experiments.turtle_scute_eval import BIG

DEST = OUT/'173_turtle_two_three_heads'
PRIOR = OUT/'170_turtle_same_day_consensus'
STABLE = OUT/'172_turtle_stable_head_merges'
METHODS = ('body', 'directed')
REPEATS = 32


def sample(parent, test, rng):
    selected = []
    for _, group in parent.groupby(parent, sort=True):
        limit = int(rng.integers(2, 4))
        selected.extend(rng.choice(group.index, min(len(group), limit), replace=False))
    given = parent.loc[selected]
    remaining = 500 - len(given)
    add = []
    groups = test.groupby(test).groups
    for name in rng.permutation(list(groups)):
        members = groups[name]
        if len(members) <= remaining:
            add.extend(members)
            remaining -= len(members)
        if remaining == 0:
            break
    assert remaining == 0 and not set(selected).intersection(add)
    return pd.concat(['k:' + given, 't:' + test.loc[add]]).sort_index()


def fit(bank):
    meta, pop = head.sources()
    ids, features = head.data_for(pop['fit'].index, *bank)
    i, j = np.triu_indices(len(ids), 1)
    y = meta.identity.loc[ids].to_numpy()
    return {m: make_pipeline(StandardScaler(), LogisticRegression(C=.3, max_iter=500)).fit(
        features[head.FIELDS[m]], y[i] == y[j]) for m in METHODS}


def candidates(parent, bank, models):
    ids, features = head.data_for(parent.index, *bank)
    dates = META.date.loc[parent.index].groupby(parent).agg(['nunique', 'first'])
    day = dates['first'].where(dates['nunique'] == 1)
    output = {}
    for method, model in models.items():
        scores = model.decision_function(features[head.FIELDS[method]])
        links = head.proposals(ids, parent, scores)
        output[method] = [(a, b) for a, b, strength in links if strength > 0 and pd.notna(day.at[a]) and day.at[a] == day.at[b]]
    return output


def archive_ablation():
    prior = pd.read_csv(FRESH/'changed_pairs.csv.gz').query("timing == 'one_day'")
    summary, extras = [], []
    for (stage, panel), group in prior.groupby(['stage', 'panel']):
        directed = group[group.method == 'directed'].set_index(['a','b'])
        for method in ('body', 'historical', 'both'):
            control = group[group.method == method].set_index(['a','b'])
            new = directed.loc[directed.index.difference(control.index)]
            old = control.loc[control.index.difference(directed.index)]
            summary.append(dict(stage=stage, panel=panel, control=method,
                                control_pairs=len(control), control_correct=int(control.correct.sum()),
                                directed_pairs=len(directed), directed_correct=int(directed.correct.sum()),
                                only_directed=len(new), only_directed_correct=int(new.correct.sum()),
                                only_control=len(old), only_control_correct=int(old.correct.sum())))
            for label, change in [('only_directed',new), ('only_control',old)]:
                extras.append(change.reset_index().assign(direction=label, control=method))
    pd.DataFrame(summary).to_csv(DEST/'full_ablation.csv', index=False)
    pd.concat(extras).to_csv(DEST/'full_ablation_changes.csv', index=False)


def assess(parent, predictions, context, competition):
    groups = parent.groupby(parent).groups
    truth = META.identity.loc[parent.index].dropna()
    base_ari = adjusted_rand_score(truth, parent.loc[truth.index])
    results, examples, repeats = [], [], []
    for method, pairs in predictions.items():
        target = [(a, b) for a, b in pairs if sorted([len(groups[a]), len(groups[b])]) == [2, 3]]
        for kind, choices in [('2+3', target), ('all', pairs)]:
            pred = parent.replace({b: a for a, b in choices})
            assert pred.nunique() == parent.nunique() - len(choices)
            ari = adjusted_rand_score(truth, pred.loc[truth.index])
            correct = known = total = 0
            for a, b in choices:
                xs, ys = groups[a], groups[b]
                snapshot = '/'.join(sorted([','.join(map(str, sorted(xs))), ','.join(map(str, sorted(ys)))]))
                for i, j in product(xs, ys):
                    total += 1
                    if i not in truth.index or j not in truth.index:
                        continue
                    good = bool(truth.at[i] == truth.at[j])
                    correct += good
                    known += 1
                    if kind == '2+3':
                        u, v = sorted([i, j])
                        examples.append(dict(**context, method=method, pair_a=u, pair_b=v, snapshot=snapshot,
                                             correct=good, left_animal=truth.at[u], right_animal=truth.at[v]))
            results.append(dict(**context, method=method, shape=kind, known_images=len(truth), merges=len(choices),
                                pairs=total, known=known, correct=correct, base_ari=base_ari, delta=ari-base_ari))
        selected = {tuple(sorted(pair)) for pair in target}
        for a, b in competition:
            key = tuple(sorted(('t:' + a, 't:' + b)))
            if key[0] in groups and key[1] in groups:
                repeats.append(dict(**context, method=method, one=a, two=b, repeated=key in selected))
    return results, examples, repeats


def report(results, links):
    previous = pd.concat([pd.read_csv(PRIOR/f'{k}_pairs.csv.gz') for k in ('historic','extra')])
    all_prior = previous.query("stage=='after_season' and method=='directed_one_day' and known and correct==True")
    all_pairs = set(all_prior[['a','b']].itertuples(index=False,name=None))
    all_animals = set(all_prior.true_match.dropna())
    previous = all_prior.query("small==2 and large==3")
    old_pairs = set(previous[['a','b']].itertuples(index=False,name=None))
    old_animals = set(previous.true_match.dropna())
    assert len(old_pairs) == 12 and len(old_animals) == 2
    joined, splits = [], []
    for (stage, method), frame in links.groupby(['stage','method']):
        unique = frame.drop_duplicates(['pair_a','pair_b']).copy()
        unique['seen_pair_170'] = [(a,b) in old_pairs for a,b in unique[['pair_a','pair_b']].itertuples(index=False,name=None)]
        unique['seen_animal_170'] = unique.correct & unique.left_animal.isin(old_animals)
        unique['seen_correct_pair_any_shape_170'] = [(a,b) in all_pairs for a,b in unique[['pair_a','pair_b']].itertuples(index=False,name=None)]
        animals = set(unique.loc[unique.correct,'left_animal'])
        events = frame.groupby('snapshot').agg(pairs=('correct','size'), clean=('correct','all'))
        known = len(unique)
        correct = int(unique.correct.sum())
        joined.append(unique)
        splits.append(dict(stage=stage, method=method, distinct_pairs=known, correct=correct,
                           seen_pairs_170=int(unique.seen_pair_170.sum()), new_correct_pairs=int((unique.correct & ~unique.seen_pair_170).sum()),
                           animals=len(animals), new_animals=len(animals - old_animals),
                           new_correct_pairs_vs_any_shape_170=int((unique.correct & ~unique.seen_correct_pair_any_shape_170).sum()),
                           new_animals_vs_any_shape_170=len(animals-all_animals),
                           distinct_five_photo_merges=len(events), entirely_correct_merges=int(events.clean.sum()),
                           wrong_pairs=known-correct, supports_shape=correct/known >= .95 and len(animals-old_animals) >= 3))
    pd.concat(joined).to_csv(DEST/'unique_known_pairs.csv',index=False)
    pd.DataFrame(splits).to_csv(DEST/'shape_summary.csv',index=False)
    by_panel = results.groupby(['stage','panel','shape','method']).agg(repeats=('rep','size'), minimum_known=('known_images','min'),
                maximum_known=('known_images','max'), positive=('delta', lambda d: int((d>0).sum())),
                negative=('delta', lambda d: int((d<0).sum())), mean_ari_delta=('delta','mean'), min_ari_delta=('delta','min'), max_ari_delta=('delta','max'))
    by_panel.to_csv(DEST/'by_panel.csv')
    print(pd.DataFrame(splits).to_string(index=False),flush=True)


def reproduce(base, test, models, historical, fresh):
    checked = []
    for panel, source in dict(base, test=test).items():
        bank = fresh if panel in FULL else historical
        for stage in STAGES:
            parent = source[stage].astype(str)
            voted = candidates(parent, bank, models)['directed']
            prediction = parent.replace({b:a for a,b in voted})
            frozen = pd.read_csv(STABLE/f'{panel}_{stage}_predictions.csv', dtype=str).set_index('image_id')
            frozen.index = frozen.index.astype(int)
            assert adjusted_rand_score(prediction, frozen.fixed_one_day.loc[parent.index]) == 1
            checked.append(dict(panel=panel, stage=stage, images=len(parent), merges=len(voted), partition_ari=1))
    pd.DataFrame(checked).to_csv(DEST/'reproduction.csv', index=False)


def main():
    archive_ablation()
    old = panels()
    historical = head.inputs()
    models = fit(historical)
    fresh = transfer.banks()
    for _, features, _ in [historical,fresh]:
        del features['frozen']
    base = {n:old[n] for n in BIG}
    for name in FULL:
        d = pd.read_csv(FRESH/name/'groups.csv',dtype=str).set_index('image_id')
        d.index = d.index.astype(int)
        base[name] = d
    target = pd.read_csv(STABLE/'archive_pairs.csv.gz', dtype={'one':str,'two':str}).query(
        "panel=='test' and method=='fixed_one_day' and small==2 and large==3")
    reproduce(base, old['test'], models, historical, fresh)
    results, changes, contexts = [], [], []
    for num, (panel, data) in enumerate(base.items()):
        bank = fresh if panel in FULL else historical
        for seq, stage in enumerate(STAGES):
            comparison = target[target.stage==stage][['one','two']].drop_duplicates()
            assert len(comparison) == 2
            comparison = list(comparison.itertuples(index=False, name=None))
            for rep in range(REPEATS):
                seed = np.random.SeedSequence([173,num,seq,rep])
                sampled = sample(data[stage], old['test'][stage], np.random.default_rng(seed))
                detail = dict(panel=panel,stage=stage,rep=rep)
                scores, pairs, test = assess(sampled, candidates(sampled,bank,models), detail, comparison)
                results.extend(scores)
                changes.extend(pairs)
                contexts.extend(test)
            print(panel,stage,flush=True)
    stats = pd.DataFrame(results)
    links = pd.DataFrame(changes)
    stats.to_csv(DEST/'replicates.csv',index=False)
    links.to_csv(DEST/'shape_pairs.csv.gz',index=False)
    pd.DataFrame(contexts).to_csv(DEST/'competition_contexts.csv',index=False)
    report(stats, links)


if __name__ == '__main__':
    with threadpool_limits(limits=2):
        main()
