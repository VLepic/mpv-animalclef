"""Evaluate the frozen recapture rules against new identity-labelled lizards and competition neighbours."""
import argparse
import hashlib
import json

import cv2
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiments.lizard_alignment_eval import variants
from experiments.lizard_belly_eval import options
from experiments.lizard_dense_belly import OUT, sources
from experiments.lizard_new_recapture_eval import ENSEMBLE, new_groups
from experiments.lizard_recapture_evaluate import leave_one_out, measure
from experiments.lizard_registered_texture import DEST as TEXTURE, FIELDS
from experiments.lizard_unused_recaptures import DEST, RESERVE, ROLES

REF = OUT/'130_lizard_new_recaptures'
ARCHIVE = ('cal','holdout','fresh130a','fresh130b','test')
METHODS = ('combined129','extra129','control132','rank132')


def frame_for(path, method):
    d = pd.read_csv(path, dtype={'a':str,'b':str})
    columns = next(c for name,c,_ in variants(d) if name == 'combined')
    if method in ('control132','rank132'):
        d = d[d.usable_texture].reset_index(drop=True)
    predictors = np.log1p(d[columns].to_numpy())
    if method == 'rank132':
        texture = d[FIELDS].to_numpy().copy()
        texture[:,:2] = np.log1p(texture[:,:2])
        predictors = np.column_stack([predictors,texture])
    return d, predictors


def models(*,record=False):
    y = sources('fit').identity
    oldcut = json.loads((ENSEMBLE/'rules.json').read_text())
    cuts = json.loads((TEXTURE/'rules.json').read_text())
    setup = {}
    manifest = {}
    for method, directory, cut in [('combined129',ENSEMBLE,oldcut['combined']), ('control132',TEXTURE,cuts['control']),
                                   ('rank132',TEXTURE,cuts['rank_texture'])]:
        file = directory/'fit_pairs.csv.gz'
        d, x = frame_for(file,method)
        target = y.loc[d.a].to_numpy() == y.loc[d.b].to_numpy()
        model = make_pipeline(StandardScaler(),LogisticRegression(C=.3,max_iter=500)).fit(x,target)
        setup[method] = model,cut
        manifest[method] = dict(fit_pairs=len(target),positive_pairs=int(target.sum()),cut=cut,
                                training_sha256=hashlib.sha256(file.read_bytes()).hexdigest())
    saved = DEST/'frozen_models.json'
    if record:
        saved.write_text(json.dumps(manifest, indent=2)+'\n')
    else:
        assert manifest == json.loads(saved.read_text())
    return setup


def predictions(role, base, rare, files, setup):
    result = pd.DataFrame({'before':base,'rare92':rare},index=base.index)
    paths = {}
    for method,(model,cut) in setup.items():
        d,x = frame_for(files[method],method)
        opts = options(d[['a','b']].assign(score=model.predict_proba(x)[:,1]),base,None)
        selected = opts[opts.score >= cut]
        candidate = base.copy()
        inc = base.copy()
        for row in selected.itertuples():
            first = base.to_numpy() == row.one
            second = base.to_numpy() == row.two
            candidate.iloc[second] = row.one
            if method == 'combined129' and set(rare[first]).isdisjoint(rare[second]):
                inc.iloc[second] = row.one
        result[method] = candidate
        if method == 'combined129':
            result['extra129'] = inc
        diagnostic = d.set_index(['a','b'])[['sift_inliers','aliked_inliers']].sort_index()
        paths[method] = diagnostic
        if method == 'combined129':
            paths['extra129'] = diagnostic
    return result,paths


def feature_files(folder, role, rank_folder):
    return {'combined129':folder/f'{role}_pairs.csv.gz', 'control132':rank_folder/f'{role}_pairs.csv.gz',
            'rank132':rank_folder/f'{role}_pairs.csv.gz'}


def audit(setup):
    rows = []
    for role in ARCHIVE:
        old = pd.read_csv(REF/f'{role}_predictions.csv',dtype={'image_id':str}).set_index('image_id')
        rank = pd.read_csv(TEXTURE/f'{role}_predictions.csv',dtype={'image_id':str}).set_index('image_id').loc[old.index]
        base = old.before
        pred,_ = predictions(role,base,old.rare92.to_numpy(),feature_files(REF if role.startswith('fresh') else ENSEMBLE,role,TEXTURE),setup)
        ix,jx = np.triu_indices(len(old),k=1)
        for method,check in [('combined129',old.combined),('extra129',old.extra),('control132',rank.control),('rank132',rank.rank_texture)]:
            x,y = pred[method].to_numpy(),check.to_numpy()
            delta = int(((x[ix]==x[jx]) != (y[ix]==y[jx])).sum())
            rows.append(dict(role=role,method=method,all_pairs=len(ix),pairwise_differences=delta))
            assert not delta,rows[-1]
    pd.DataFrame(rows).to_csv(DEST/'reproduction.csv',index=False)


def evaluate(role,setup):
    all_photos = pd.read_csv(DEST/'photos.csv',dtype={'image_id':str})
    rows = all_photos[all_photos.role == role].set_index('image_id')
    ids = rows.index
    base,rare = new_groups(role,ids,source=DEST)
    pred,paths = predictions(role,base,rare,feature_files(DEST,role,DEST/'rank132'),setup)
    pairs129,variables = frame_for(DEST/f'{role}_pairs.csv.gz','combined129')
    model,cut = setup['combined129']
    pairs129['probability'] = model.predict_proba(variables)[:,1]
    same_hsu = base.loc[pairs129.a].to_numpy() == base.loc[pairs129.b].to_numpy()
    truth_a,truth_b = [rows.identity.loc[pairs129[col]].reset_index(drop=True) for col in ('a','b')]
    core_pair = np.logical_and.reduce([rows.origin.loc[pairs129[col]].eq('new_identity').to_numpy() for col in ('a','b')])
    tested = pairs129.sift_inliers.ge(4) & pairs129.aliked_inliers.eq(0)
    diagnostics = []
    scopes = [('labelled',(truth_a.notna() & truth_b.notna()).to_numpy())]
    if role != RESERVE:
        scopes.extend([('new_identities',core_pair),('cross_species',(truth_a.notna() ^ truth_b.notna()).to_numpy())])
    for label, valid in scopes:
        correct = (truth_a.notna() & truth_b.notna() & truth_a.eq(truth_b)).to_numpy()
        for key, select in [('shortlisted',valid),('different_hsu_groups',valid & ~same_hsu),
                            ('different_hsu_groups_over_pair_cut',valid & ~same_hsu & pairs129.probability.ge(cut))]:
            mask = select & tested
            diagnostics.append(dict(role=role,cohort=label,scope=key,all_pairs=int(select.sum()),
                                    true_pairs=int((select & correct).sum()),sift_only=int(mask.sum()),
                                    true_sift_only=int((mask & correct).sum()),
                                    max_true_sift_only_score=pairs129.loc[mask & correct,'probability'].max(),
                                    max_different_sift_only_score=pairs129.loc[mask & ~correct,'probability'].max()))
    pd.DataFrame(diagnostics).to_csv(DEST/f'{role}_sift_evidence.csv',index=False)
    pred.index.name = 'image_id'
    pred.to_csv(DEST/f'{role}_predictions.csv')
    ix,jx = np.triu_indices(len(ids),k=1)
    src = base.to_numpy()
    a0 = src[ix] == src[jx]
    known = rows.identity.notna().to_numpy()
    metrics,edges = [],[]
    for method in ('before','rare92',*METHODS):
        target = pred[method].to_numpy()
        a1 = target[ix] == target[jx]
        added = a1 & ~a0
        assert not (a0 & ~a1).any()
        both = known[ix] & known[jx]
        cross = known[ix] != known[jx]
        same = rows.identity.fillna('').to_numpy()
        for k in np.flatnonzero(added):
            i,j = ix[k],jx[k]
            sift = aliked = np.nan
            if method in paths:
                feature = paths[method].loc[(ids[i],ids[j])]
                sift,aliked = feature.sift_inliers,feature.aliked_inliers
            left,right = sorted((ids[i],ids[j]))
            edges.append(dict(role=role,method=method,a=left,b=right,known_both=both[k],cross_species=cross[k],
                              correct=bool(both[k] and same[i] == same[j]) if both[k] or cross[k] else None,
                              animal=same[i] if both[k] and same[i] == same[j] else None,sift=sift,aliked=aliked))
        cohorts = [('labelled',known)]
        if role == RESERVE:
            cohorts.extend([('other_codes',rows.origin.eq('other_code').to_numpy()),
                            ('lowercase_numeric',rows.identity.isin(['c865','c993']).to_numpy()),
                            ('unknown_codes',rows.origin.eq('unknown_code').to_numpy())])
        else:
            cohorts.append(('new_identities',rows.origin.eq('new_identity').to_numpy()))
        for cohort,keep in cohorts:
            t = rows.identity.to_numpy()[keep]
            p0,p1 = src[keep],target[keep]
            pairs = np.column_stack(np.triu_indices(keep.sum(),k=1))
            stat = measure(p0,p1,pairs,t)
            expected = {'labelled':245,'other_codes':67,'lowercase_numeric':22,'unknown_codes':178}
            assert stat['true_pairs'] == (expected[cohort] if role == RESERVE else 96)
            stat.update(leave_one_out(p0,p1,t))
            metrics.append(dict(role=role,cohort=cohort,method=method,photos=int(keep.sum()),**stat,delta_over_four=stat['delta']/4,
                                all_added=int(added.sum()),added_cross_species=int((added&cross).sum()),
                                unlabelled_added=int((added & ~both & ~cross).sum()),all_cross_species=int((a1&cross).sum())))
    pd.DataFrame(metrics).to_csv(DEST/f'{role}_results.csv',index=False)
    pd.DataFrame(edges,columns=['role','method','a','b','known_both','cross_species','correct','animal','sift','aliked']).to_csv(
        DEST/f'{role}_added_pairs.csv',index=False)


def summary():
    stats = pd.concat([pd.read_csv(DEST/f'{role}_results.csv') for role in (*ROLES,RESERVE)],ignore_index=True)
    links = pd.concat([pd.read_csv(DEST/f'{role}_added_pairs.csv') for role in (*ROLES,RESERVE)],ignore_index=True)
    stats.to_csv(DEST/'evaluation.csv',index=False)
    links.to_csv(DEST/'added_pairs.csv',index=False)
    results = []
    truth = pd.read_csv(DEST/'photos.csv').set_index('image_id')
    core = truth[truth.origin == 'new_identity'].index.unique().sort_values()
    assert len(core) == 142
    p,q = [pd.read_csv(DEST/f'{r}_predictions.csv').set_index('image_id').loc[core] for r in ROLES]
    a,b = np.triu_indices(len(core),k=1)
    for method in ('before','rare92',*METHODS):
        left,right = p[method].to_numpy(),q[method].to_numpy()
        m,n = left[a]==left[b],right[a]==right[b]
        local,texas = [x.before.to_numpy() for x in (p,q)]
        u,v = m & (local[a]!=local[b]),n & (texas[a]!=texas[b])
        results.append(dict(method=method,known_core_pairs=len(a),natural=int(m.sum()),mixed=int(n.sum()),both=int((m&n).sum()),
                            changes_natural=int(u.sum()),changes_mixed=int(v.sum()),changes_in_both=int((u&v).sum())))
    pd.DataFrame(results).to_csv(DEST/'context_agreement.csv',index=False)
    primary = links[(links.method=='extra129') & links.role.isin(ROLES) & (links.correct==True)]
    analog = primary[(primary.sift>=4) & (primary.aliked==0)]
    original = primary[primary.role==ROLES[0]]
    natural = stats[(stats.role==ROLES[0]) & (stats.cohort=='labelled') & (stats.method=='extra129')].iloc[0]
    decisions = dict(natural_added=int(natural.added),natural_correct=int(natural.good),natural_animals=original.animal.nunique(),
                     new_analogue_animals=analog.animal.nunique(),distinct_analogues=len(analog[['a','b']].drop_duplicates()),
                     natural_analogue_animals=analog.loc[analog.role==ROLES[0],'animal'].nunique())
    fresh_rank = stats[(stats.role==ROLES[0]) & (stats.cohort=='labelled') & (stats.method=='rank132')].iloc[0]
    prior_rank = pd.read_csv(TEXTURE/'evaluation.csv').query("method=='rank_texture' and role in ['fresh130a','fresh130b']")
    prior_extra = pd.read_csv(REF/'evaluation.csv').query("method=='extra' and role in ['fresh130a','fresh130b']")
    decisions.update(natural_rank132_correct=int(fresh_rank.good),natural_rank132_added=int(fresh_rank.added),
                     nonoverlapping_extra129_correct=int(natural.good+prior_extra.good.sum()),
                     nonoverlapping_extra129_added=int(natural.added+prior_extra.added.sum()),
                     nonoverlapping_rank132_correct=int(fresh_rank.good+prior_rank.good.sum()),
                     nonoverlapping_rank132_added=int(fresh_rank.added+prior_rank.added.sum()))
    (DEST/'decision.json').write_text(json.dumps(decisions,indent=2)+'\n')
    print(stats.query("cohort=='new_identities'")[['role','method','good','added','delta']].to_string(index=False),flush=True)


if __name__ == '__main__':
    args = argparse.ArgumentParser()
    args.add_argument('stage', choices=['audit','summary',*ROLES,RESERVE])
    stage = args.parse_args().stage
    cv2.setNumThreads(1)
    if stage == 'summary':
        summary()
    elif stage == 'audit':
        audit(models(record=True))
    else:
        evaluate(stage,models())
