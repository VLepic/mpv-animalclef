"""Evaluate unanimously unstable small dorsal groups with independent visual safeguards."""
import hashlib

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments import salamander_density_repeats as resample
from experiments import salamander_dorsal_landmark_evaluate as landmarks
from experiments import salamander_expanded_density as original
from experiments.competition_graph import export
from experiments.graphs import META, OUT
from experiments.salamander_gland_texture import roles

DEST = OUT/'108_salamander_small_density'
METHODS = ('spots24','spots12','visual12')


def models(ids, features, columns):
    keys = roles()
    protocols = {'original':(keys['fit'],keys['cal']), 'first':(keys['panel0_s0'],keys['panel0_s1']),
                 'second':(keys['panel1_s0'],keys['panel1_s1'])}
    protocols['known'] = tuple(v[META.known_in_gallery.loc[v]] for v in protocols['original'])
    result, calibration = {}, []
    for name, (fit, cal) in protocols.items():
        fit_animals = set(META.identity.loc[fit])
        cal_animals = set(META.identity.loc[cal])
        assert fit_animals.isdisjoint(cal_animals)
        model, stats = landmarks.learned(landmarks.pairs(fit,ids,features),
                                        landmarks.pairs(cal,ids,features),columns)
        result[name] = (model,stats['q05'],fit_animals | cal_animals)
        calibration.append(dict(pool=name,**stats))
    pd.DataFrame(calibration).to_csv(DEST/'calibration.csv',index=False)
    return result


def group_visual(idx, features, cols, model, threshold):
    a,b = np.triu_indices(len(idx),1)
    first,second = idx[a],idx[b]
    values = pd.DataFrame({key:features[key][first,second] for key in cols})
    score = model.decision_function(values)
    veto = (score<threshold) & values.bands.ge(2)
    result = np.zeros((len(idx),len(idx)),bool)
    result[a,b] = result[b,a] = veto
    return result, score


def select(scores):
    by_key = scores.set_index(['method','role','domain','size'])
    for method in reversed(METHODS):
        checks = [by_key.loc[(method,role,domain,'2-4')] for role,domain in
                  [('panel0','all'),('panel1','all'),('holdout','unseen')]]
        if all(r.delta>0 and r.wrong_removed>=.95*r.removed for r in checks):
            if by_key.loc[(method,'test','all','2-4'),'removed']>0:
                return method
    return None


def combined_export(small_method):
    role = 'test'
    candidate = pd.read_csv(DEST/f'{role}_predictions.csv').set_index('image_id')
    if small_method is None:
        return
    medium = pd.read_csv(resample.DEST/f'{role}_predictions.csv').set_index('image_id')
    mid_rule = resample.select(pd.read_csv(resample.DEST/'evaluation.csv')) or '105'
    assert medium.before.equals(candidate.before)
    cluster = medium[mid_rule].where(candidate.before.eq(candidate[small_method]),candidate[small_method])
    source = OUT/'63_salamander_pattern/autonomous.csv'
    assert hashlib.sha256(source.read_bytes()).hexdigest()=='b7114c074e006dfb6d3bbf7f3817b5cf821fa78f7cd4953d5b48bbd6f4f8c78c'
    assert pd.read_csv(source).set_index('image_id').loc[candidate.index,'cluster'].equals(candidate.before)
    export(source, {original.SALAMANDER:cluster}, DEST, filename='mloci_deleni_malych_a_strednich_skupin_podle_referenci.csv')


def main():
    ids, spots, features, fields = landmarks.sources()
    cols = fields['combined']
    models_by_role = models(ids,features,cols)
    configs = {'panel0':'second','panel1':'first','holdout':'original','test':'original',
               'full':'original','unseen':'known'}
    evaluations, groups, pairs = [], [], []
    for role, config in configs.items():
        source, runs = resample.read_groups(role)
        model, threshold, trained = models_by_role[config]
        assert trained.isdisjoint(META.identity.loc[source.index].dropna())
        before = source.before
        pred = {method:before.copy() for method in METHODS}
        for name, members in resample.eligible_groups(source,2,4):
            idx = ids.get_indexer(members)
            assert idx.min()>=0
            raw = spots[np.ix_(idx,idx)]
            shared = resample.together(source.loc[members,'all'])
            for partition in runs.values():
                for side in resample.SIDES:
                    shared |= resample.together(partition.loc[members,side])
            veto, score = group_visual(idx,features,cols,model,threshold)
            a,b = np.triu_indices(len(idx),1)
            truth = None if role=='test' else META.identity.loc[members].to_numpy(dtype=str)
            audit_pairs = []
            for n,(i,j) in enumerate(zip(a,b,strict=True)):
                audit_pairs.append(dict(role=role,group=name,size=len(idx),a=members[i],b=members[j],
                                        any_shared=bool(shared[i,j]),spots=int(raw[i,j]),
                                        bands=int(features['bands'][idx[i],idx[j]]),score=score[n],
                                        visual_veto=bool(veto[i,j]),
                                        same=None if truth is None else truth[i]==truth[j]))
            for method,keep in [('spots24',shared|(raw>=24)),('spots12',shared|(raw>=12)),
                                ('visual12',shared|(raw>=12)|~veto)]:
                pieces = resample.components(keep)
                cut = pieces[a]!=pieces[b]
                resample.assign(pred[method],members,name,pieces,'small108')
                groups.append(dict(role=role,method=method,group=name,size=len(idx),removed=int(cut.sum()),
                                   wrong_removed=None if truth is None else int((cut & (truth[a]!=truth[b])).sum())))
                for row, is_cut in zip(audit_pairs,cut,strict=True):
                    row[method] = bool(is_cut)
            pairs.extend(audit_pairs)
        for method, edited in pred.items():
            sizes = before.map(before.value_counts())
            for size in ('2-4',2,3,4):
                keep = edited if size=='2-4' else edited.where(sizes.eq(size),before)
                evaluations.extend(dict(method=method,size=size,**r) for r in resample.measure(role,before,keep))
        pd.DataFrame({'before':before,**pred}).to_csv(DEST/f'{role}_predictions.csv')
    evaluations = pd.DataFrame(evaluations)
    evaluations.to_csv(DEST/'evaluation.csv',index=False)
    pd.DataFrame(groups).to_csv(DEST/'groups.csv',index=False)
    pd.DataFrame(pairs).to_csv(DEST/'pairs.csv',index=False)
    combined_export(select(evaluations))


if __name__=='__main__':
    with threadpool_limits(limits=3,user_api='blas'):
        main()
