"""Measure the best competing photograph for every geometric lizard match."""
import argparse
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiments.lizard_alignment_eval import variants
from experiments.lizard_belly_eval import archive_partition, options
from experiments.lizard_dense_belly import OUT, sources
from experiments.lizard_new_recaptures import DEST as FRESH, NEW
from experiments.lizard_recapture_evaluate import leave_one_out, measure
from experiments.lizard_registered_texture import DEST as TEXTURE, FIELDS

DEST = OUT/'175_lizard_geometric_rivals'
GEOMETRY = OUT/'129_lizard_independent_alignment'
GRID = [0., .5, 1., 2., 3., 4.]
BRANCHES = ('combined129', 'extra130', 'texture132')
RECORDED = {'combined129': 'combined', 'extra130': 'extra', 'texture132': 'rank_texture'}


def read_pairs(path):
    return pd.read_csv(path, dtype={'a': str, 'b': str})


def load_role(role):
    if role in NEW:
        photos = pd.read_csv(FRESH/'photos.csv').set_index('image_id')
        return photos[photos.role.eq(role)]
    return sources(role)


def matrix(frame, texture):
    columns = next(c for method, c, _ in variants(frame) if method == 'combined')
    x = np.log1p(frame[columns].to_numpy())
    if texture:
        y = frame[FIELDS].to_numpy().copy()
        y[:, :2] = np.log1p(y[:, :2])
        x = np.column_stack([x, y])
    return x


def geometry_data(role):
    folder = FRESH if role in NEW else GEOMETRY
    return read_pairs(folder/f'{role}_pairs.csv.gz').dropna(subset=['separate'])


def texture_data(role):
    texture = read_pairs(TEXTURE/f'{role}_pairs.csv.gz')
    return texture[texture.usable_texture].copy()


def models():
    identity = load_role('fit').identity
    out = []
    for texture, frame in [(False, geometry_data('fit')), (True, texture_data('fit'))]:
        y = identity.loc[frame.a].to_numpy() == identity.loc[frame.b].to_numpy()
        model = make_pipeline(StandardScaler(), LogisticRegression(C=.3, max_iter=500))
        out.append(model.fit(matrix(frame, texture), y))
    return out


def rivals(frame, parent):
    groups = parent.to_numpy()
    idx = parent.index
    i, j = idx.get_indexer(frame.a), idx.get_indexer(frame.b)
    assert i.min() >= 0 and j.min() >= 0 and (i < j).all()
    scores = np.full((len(parent), len(parent)), np.nan)
    scores[i, j] = scores[j, i] = frame.logit
    alternatives = []
    for row, values in enumerate(scores):
        valid = np.flatnonzero(np.isfinite(values) & (groups != groups[row]))
        order = valid[np.argsort(-values[valid], kind='stable')]
        best = {}
        for photo in order:
            best.setdefault(groups[photo], photo)
            if len(best) == 2:
                break
        alternatives.append(list(best.items()))

    def choose(rows, partners):
        return np.array([next((k for label, k in alternatives[x] if label != groups[y]), -1)
                         for x, y in zip(rows, partners, strict=True)])
    for name, end, other in [('a', i, j), ('b', j, i)]:
        choice = choose(end, other)
        frame['rival_'+name] = np.where(choice >= 0, idx.to_numpy()[choice], '')
        frame['margin_'+name] = np.where(choice >= 0, frame.logit - scores[end, choice], -np.inf)
    frame['margin'] = np.minimum(frame.margin_a, frame.margin_b)
    return frame


def group_ids(frame, parent):
    left = parent.loc[frame.a].to_numpy()
    right = parent.loc[frame.b].to_numpy()
    return frame.assign(one=np.minimum(left,right), two=np.maximum(left,right))


def evidence(role, fitted):
    archive = pd.read_csv(FRESH/f'{role}_predictions.csv', dtype={'image_id':str}).set_index('image_id')
    old_texture = pd.read_csv(TEXTURE/f'{role}_predictions.csv', dtype={'image_id':str}).set_index('image_id')
    assert archive.before.equals(old_texture.before)
    truth = None if role == 'test' else load_role(role).identity.loc[archive.index]
    links = score_links(fitted, geometry_data(role), texture_data(role), archive, truth)
    return links, archive, old_texture, truth


def score_links(fitted, data, local, archive, truth):
    geom, texture = fitted
    base = archive.before
    data = data.copy()
    local = local.copy()
    x = matrix(data, False)
    data['logit'] = geom.decision_function(x)
    data['score'] = geom.predict_proba(x)[:,1]
    links = rivals(data, base)
    local['t_score'] = texture.predict_proba(matrix(local, True))[:,1]
    links = links.merge(local[['a','b','t_score']], how='left', validate='one_to_one')
    assert links.t_score.notna().sum() == len(local)
    links['geometry'] = np.select(
        [links.sift_inliers.ge(4) & links.aliked_inliers.ge(4), links.sift_inliers.ge(4), links.aliked_inliers.ge(4)],
        ['both','sift_only','aliked_only'], default='neither')
    links = group_ids(links, base).query('one != two').copy()
    if truth is None:
        links['correct'] = None
        links['animal'] = None
    else:
        left = truth.reindex(links.a).to_numpy()
        right = truth.reindex(links.b).to_numpy()
        known = pd.notna(left) & pd.notna(right)
        links['correct'] = pd.array(np.where(known, left == right, None), dtype='boolean')
        links['animal'] = left
    rare = archive.rare92
    assert rare.groupby(base).nunique().eq(1).all()
    rare_id = rare.groupby(base).first()
    links['new92'] = links.one.map(rare_id) != links.two.map(rare_id)
    return links


def proposals(links, base, truth, branch):
    eligible = links
    if branch=='texture132':
        eligible = links.dropna(subset=['t_score']).assign(score=lambda f:f.t_score)
    choices = options(eligible,base,truth)
    groups = ['one','two']
    agg = eligible.assign(has_geometry=eligible.geometry.ne('neither')).groupby(groups).agg(
        margin=('margin','min'), spatial=('has_geometry','all'), new92=('new92','all'))
    choices = choices.join(agg,on=groups,validate='one_to_one')
    if branch=='extra130':
        return eligible[eligible.new92], choices[choices.new92]
    return eligible, choices


def select(frame, branch, method, params):
    threshold = params['texture'] if branch == 'texture132' else params['combined']
    frozen = frame.score >= threshold-1e-12
    if method=='original':
        return frozen
    if method=='mutual':
        return frozen & frame.margin.gt(0)
    if method=='margin_only':
        return frame.spatial & frame.margin.gt(params['cuts'][branch][method])
    return frozen & frame.margin.gt(params['cuts'][branch][method])


def choose_threshold(frame, branch, method, params):
    candidates = []
    for value in GRID:
        params['cuts'][branch][method] = value
        sel = frame[select(frame,branch,method,params)]
        n, good = int(sel['size'].sum()), int(sel.correct.sum())
        animals = len({a for row in sel.animals for a in row})
        ok = n>0 and good >= .95*n and animals >= 3
        candidates.append(dict(branch=branch,method=method,threshold=value,total=n,correct=good,animals=animals,eligible=ok))
    valid = [r for r in candidates if r['eligible']]
    best = max(valid, key=lambda r:(r['correct'],r['correct']/r['total'],r['threshold'])) if valid else None
    params['cuts'][branch][method] = best['threshold'] if best else None
    return candidates


def calibrate():
    fitted = models()
    links, old, _, truth = evidence('cal',fitted)
    params = {'combined':json.loads((GEOMETRY/'rules.json').read_text())['combined'],
              'texture':json.loads((TEXTURE/'rules.json').read_text())['rank_texture'],'cuts':{}}
    rows = []
    for branch in BRANCHES:
        _,frame = proposals(links,old.before,truth,branch)
        params['cuts'][branch] = {}
        for method in ('calibrated','margin_only'):
            rows.extend(choose_threshold(frame,branch,method,params))
    pd.DataFrame(rows).to_csv(DEST/'calibration.csv',index=False)
    (DEST/'rules.json').write_text(json.dumps(params,indent=2)+'\n')


def evaluate():
    params = json.loads((DEST/'rules.json').read_text())
    fitted = models()
    stats, evidence_rows, edges, checks = [],[],[],[]
    seen = set(load_role('fit').identity)
    for role in ('cal','holdout',*NEW,'test'):
        links, archived, texture, truth = evidence(role,fitted)
        base = archived.before
        ids = base.index
        ij = np.column_stack(np.triu_indices(len(ids),1))
        if truth is not None:
            assert seen.isdisjoint(truth)
            seen.update(truth)
        output = base.to_frame('before')
        for branch in BRANCHES:
            direct, groups = proposals(links,base,truth,branch)
            direct = direct.assign(spatial=direct.geometry.ne('neither'))
            for method in ('original','mutual','calibrated','margin_only'):
                enabled = method in ('original','mutual') or params['cuts'][branch][method] is not None
                selected = groups[select(groups,branch,method,params)] if enabled else groups.iloc[:0]
                picked = direct[select(direct,branch,method,params)] if enabled else direct.iloc[:0]
                pred = base.replace(dict(zip(selected.two,selected.one)))
                assert pred.nunique() == base.nunique()-len(selected)
                output[branch+'_'+method] = pred
                if method=='original':
                    target = (texture if branch=='texture132' else archived)[RECORDED[branch]]
                    assert np.array_equal(pred.to_numpy()[:,None]==pred.to_numpy(),target.to_numpy()[:,None]==target.to_numpy()),(role,branch)
                    checks.append(dict(role=role,branch=branch,different_pairs=0))
                y = None if truth is None else truth.to_numpy()
                m = measure(base.to_numpy(),pred.to_numpy(),ij,y)
                if y is not None:
                    m.update(leave_one_out(base.to_numpy(),pred.to_numpy(),y))
                row = dict(role=role,branch=branch,method=method,enabled=enabled,images=len(ids),moves=len(selected),
                           direct_pairs=len(picked),direct_correct=None if y is None else int(picked.correct.sum()),**m)
                stats.append(row)
                groups_used = direct.merge(selected[['one','two','size']],on=['one','two'],validate='many_to_one')
                assert len(groups_used)==m['added'] and not m['removed']
                kept = ['a','b','one','two','correct','animal','sift_inliers','aliked_inliers','geometry','new92','score',
                        'logit','rival_a','rival_b','margin_a','margin_b','margin']
                for level,f in [('direct',picked),('group',groups_used)]:
                    cols = kept + (['size'] if level=='group' else [])
                    evidence_rows.append(f[cols].assign(role=role,branch=branch,method=method,level=level))
                if branch=='texture132' and method=='calibrated' and role=='test':
                    history = archive_partition(ids,base.to_numpy(),pred)
                    history.to_csv(DEST/'history.csv',index=False)
        output.to_csv(DEST/f'{role}_predictions.csv')
    result=pd.DataFrame(stats)
    result.to_csv(DEST/'evaluation.csv',index=False)
    records = pd.concat(evidence_rows,ignore_index=True)
    records.to_csv(DEST/'evidence.csv.gz',index=False)
    pd.DataFrame(checks).to_csv(DEST/'reproduction.csv',index=False)
    primary=records.query("branch=='texture132' and method=='calibrated' and level=='group'")
    test=primary[primary.role.eq('test')]
    fresh=primary[primary.role.isin(NEW)]
    for (geometry,size,novel),g in test.groupby(['geometry','size','new92']):
        analogous=fresh[fresh.geometry.eq(geometry)&fresh['size'].eq(size)&fresh.new92.eq(novel)]
        edges.append(dict(geometry=geometry,size=int(size),new92=novel,test_pairs=len(g),fresh_pairs=len(analogous),
                          fresh_correct=int(analogous.correct.sum()),correct_animals=analogous[analogous.correct.eq(True)].animal.nunique()))
    analogues=pd.DataFrame(edges,columns=['geometry','size','new92','test_pairs','fresh_pairs','fresh_correct','correct_animals'])
    analogues.to_csv(DEST/'test_analogues.csv',index=False)
    full=result[(result.branch=='texture132')&(result.method=='calibrated')].set_index('role')
    transfer=full.loc[list(NEW)]
    novel=analogues[analogues.new92.eq(True)]
    ok=bool(len(novel) and novel.correct_animals.ge(2).all() and full.loc[['holdout',*NEW],'delta'].gt(0).all() and
            transfer.good.sum()>=.95*transfer.added.sum() and len(history) and history.different_from_candidate.min()>0)
    (DEST/'decision.json').write_text(json.dumps(dict(passes=ok, fresh_correct=int(transfer.good.sum()),fresh_pairs=int(transfer.added.sum()),
        distinct_from_local_archive=history.different_from_candidate.min()>0 if len(history) else None),default=lambda v:v.item(),indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['calibrate','evaluate'])
    if parser.parse_args().stage=='calibrate':
        calibrate()
    else:
        evaluate()
