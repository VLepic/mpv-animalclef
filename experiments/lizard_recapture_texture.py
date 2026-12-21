"""Use held-out ventral texture to verify distinctive ALIKED recapture matches."""
import argparse
import hashlib
import itertools
import json

import cv2
import numpy as np
import pandas as pd

from experiments.hsu_lizard_matching import OUTPUT, square_image
from experiments.graphs import OUT, ROOT
from experiments.lizard_recapture_data import CACHE, DEST as PANELS
from experiments.lizard_recapture_evaluate import leave_one_out, measure, partition

DEST = OUT/'92_lizard_texture'
SIDE = 128
Y, X = np.indices((SIDE, SIDE), dtype='float32')


def describe(role, key):
    if role == 'test':
        rgb = square_image(OUTPUT/'crops/body'/(key+'.png'))
        mask = square_image(OUTPUT/'crops/body_mask'/(key+'.png'), mask=True) > 0
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    else:
        image = cv2.imread(str(CACHE/(key+'.png')), cv2.IMREAD_UNCHANGED)
        mask = image[:, :, 3] > 127
        gray = cv2.cvtColor(image[:, :, :3], cv2.COLOR_BGR2GRAY)
    area = cv2.resize(mask.astype('f'), (SIDE,SIDE), interpolation=cv2.INTER_AREA)
    gray = cv2.resize(gray.astype('f'), (SIDE,SIDE), interpolation=cv2.INTER_AREA)
    local = cv2.GaussianBlur(gray * area, (0,0), 2.5) / np.maximum(.01, cv2.GaussianBlur(area, (0,0), 2.5))
    safe = cv2.erode((area > .98).astype('uint8'), np.ones((5,5),'uint8'),
                     borderType=cv2.BORDER_CONSTANT, borderValue=0)
    y,x = np.where(area > .5)
    cell_x = (X-x.min())*4 / (np.ptp(x)+1)
    cell_y = (Y-y.min())*4 / (np.ptp(y)+1)
    checker = (np.floor(cell_x) + np.floor(cell_y)).astype(int) % 2
    away = np.minimum(abs(cell_x-np.rint(cell_x)), abs(cell_y-np.rint(cell_y))) > .10
    return gray-local, safe, checker, away


def correlation(a, b):
    a = a - a.mean()
    b = b - b.mean()
    return float((a @ b) / max(1.e-6, np.linalg.norm(a) * np.linalg.norm(b)))


def directions(one, two, source, target):
    signal, safe, checker, away = one
    other, target_safe = two[:2]
    px, py = np.clip(np.rint(source).astype(int), 0, SIDE-1).T
    tx, ty = np.clip(np.rint(target).astype(int), 0, SIDE-1).T
    good = safe[py,px].astype(bool) & target_safe[ty,tx].astype(bool)
    result = []
    for parity in (0,1):
        used = good & (checker[py,px] == parity)
        if used.sum() < 4:
            continue
        matrix, mask = cv2.estimateAffinePartial2D(source[used], target[used], method=cv2.RANSAC,
                                                   ransacReprojThreshold=1.75, maxIters=1000)
        if matrix is None or mask.sum() < 4 or not .45 <= np.linalg.norm(matrix[:,0]) <= 2.2:
            continue
        valid = safe.astype(bool) & away & (checker != parity)
        u = (matrix[0,0]*X+matrix[0,1]*Y+matrix[0,2]).astype('f')
        v = (matrix[1,0]*X+matrix[1,1]*Y+matrix[1,2]).astype('f')
        alternatives = []
        for dx,dy in ((0,0),(-3,0),(3,0),(0,-3),(0,3)):
            valid &= cv2.remap(target_safe,u+dx,v+dy,cv2.INTER_NEAREST).astype(bool)
            alternatives.append(cv2.remap(other,u+dx,v+dy,cv2.INTER_LINEAR))
        if valid.sum() < 100:
            continue
        scores = [correlation(signal[valid], candidate[valid]) for candidate in alternatives]
        result.append((scores[0], scores[0]-max(scores[1:])))
    return result


def features(role, frame, base, ids):
    origin = OUTPUT if role == 'test' else PANELS/role
    with np.load(origin/'aliked_matches.npz') as data:
        assert np.array_equal(data['image_ids'], ids)
        indices, points, triples = data['pairs'], data['keypoints']/4, data['matches']
    assert np.array_equal(ids[indices], frame[['left','right']].to_numpy())
    offsets = np.searchsorted(triples[:,0], np.arange(len(indices)+1))
    photos = [describe(role, key) for key in ids]
    strengths = np.zeros((len(ids),len(ids)))
    a,b = indices.T
    strengths[a,b] = strengths[b,a] = frame.aliked_rarity
    rows = []
    for index in np.flatnonzero(frame.aliked_geometry.ge(8) & ~frame.hsu_pair):
        i,j = indices[index]
        rivals = (base!=base[i]) & (base!=base[j])
        margin = strengths[i,j] / (4+max(strengths[i,rivals].max(),strengths[j,rivals].max()))
        left,right = triples[offsets[index]:offsets[index+1],1:].T
        x,y = points[i,left],points[j,right]
        folds = directions(photos[i],photos[j],x,y)+directions(photos[j],photos[i],y,x)
        corr,gap = np.min(folds, axis=0) if len(folds)==4 else (np.nan,np.nan)
        rows.append(dict(index=index, left=ids[i], right=ids[j], rarity=strengths[i,j],
                         ratio=margin, folds=len(folds), corr=corr, gap=gap))
    return pd.DataFrame(rows,columns=['index','left','right','rarity','ratio','folds','corr','gap']),indices


def predict(rule, options, frame, base, indices):
    if rule is None:
        return base.copy()
    valid = (options.rarity>=rule['strength']) & (options.ratio>=rule['ratio'])
    if rule['corr'] is not None:
        valid &= (options['corr']>=rule['corr']) & (options.gap>=rule['gap'])
    strength = np.zeros(len(indices))
    selected = options[valid]
    strength[selected['index'].to_numpy(dtype=int)] = selected.rarity
    return partition('add',rule['strength'],strength,frame,base,indices)


def compare_archive(output, indices):
    history = ROOT/'experiments/lizard_gps'
    receipt = json.loads((history/'kaggle_result.json').read_text())
    submitted = history/receipt['fileName']
    sha = hashlib.sha256(submitted.read_bytes()).hexdigest()
    assert sha == receipt['downloaded_sha256']
    older = pd.read_csv(submitted, dtype=str).set_index('image_id').loc[output.image_id,'cluster'].to_numpy()
    a,b = indices.T
    expected = older[a] == older[b]
    rows = []
    for method in ('hsu','rare_points','texture'):
        labels = output[method].to_numpy()
        observed = labels[a] == labels[b]
        rows.append(dict(method=method, archived_ref=receipt['ref'], pairs=len(a),
                         coassigned=int(observed.sum()), disagreed_with_archive=int((observed!=expected).sum()),
                         archived_parent=receipt['baseline_submission_id'], archived_public_delta=receipt['public_delta'],
                         verified_csv_sha256=sha))
    pd.DataFrame(rows).to_csv(DEST/'history_comparison.csv',index=False)


def main(role):
    cv2.setNumThreads(1)
    cv2.setRNGSeed(92)
    frame = pd.read_csv(PANELS/(role+'_evidence.csv.gz'), dtype={'left':str,'right':str})
    original = pd.read_csv(PANELS/(role+'_predictions.csv'),dtype={'image_id':str})
    ids,base = original.image_id.to_numpy(),original.hsu.to_numpy()
    options,indices = features(role,frame,base,ids)
    options.to_csv(DEST/(role+'_options.csv'),index=False)
    truth = None
    if role != 'test':
        truth = pd.read_csv(PANELS/'photos.csv').set_index('image_id').loc[ids].identity.to_numpy()
    if role == 'cal':
        rules, search = {}, []
        for name in ('rare_points','texture'):
            gates = list(itertools.product((.15,.30,.45,.60),(.02,.08))) if name == 'texture' else [(None,None)]
            candidates = []
            for strength,ratio,(corr,gap) in itertools.product((4,8,12,20,32,48),(1.,1.5,2.,3.),gates):
                rule = dict(strength=strength,ratio=ratio,corr=corr,gap=gap)
                pred = predict(rule,options,frame,base,indices)
                result = measure(base,pred,indices,truth)
                search.append(dict(method=name,**rule,**result))
                if result['added'] and result['good']>=.95*result['added'] and result['helped']>=3 and result['delta']>0:
                    metric = (result['delta'],-result['added'],strength,ratio,corr or 0,gap or 0)
                    candidates.append((metric,rule))
            rules[name] = max(candidates,key=lambda x:x[0])[1] if candidates else None
        pd.DataFrame(search).to_csv(DEST/'calibration.csv',index=False)
        (DEST/'rules.json').write_text(json.dumps(rules,indent=2)+'\n')
    else:
        rules = json.loads((DEST/'rules.json').read_text())
    results,changes,impact = [],[],[]
    output = original[['image_id','hsu']].copy()
    for name,rule in rules.items():
        pred = predict(rule,options,frame,base,indices)
        output[name] = pred
        results.append(dict(method=name,**measure(base,pred,indices,truth)))
        if truth is not None:
            impact.append(dict(method=name,**leave_one_out(base,pred,truth)))
        a,b = indices.T
        changed = (pred[a]==pred[b]) & (base[a]!=base[b])
        pairs = frame.loc[changed,['left','right','aliked','sift']].merge(options,on=['left','right'],validate='one_to_one')
        assert len(pairs)==changed.sum()
        if truth is not None:
            pairs['true_same'] = truth[a[changed]]==truth[b[changed]]
        changes.append(pairs.assign(method=name))
    output.to_csv(DEST/(role+'_predictions.csv'),index=False)
    if role == 'test':
        compare_archive(output, indices)
    pd.DataFrame(results).to_csv(DEST/(role+'_evaluation.csv'),index=False)
    pd.concat(changes,ignore_index=True).to_csv(DEST/(role+'_changes.csv'),index=False)
    if impact:
        pd.DataFrame(impact).to_csv(DEST/(role+'_sensitivity.csv'),index=False)
    print(role,pd.DataFrame(results).to_string(index=False),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('role',choices=['cal','holdout','test'])
    main(parser.parse_args().role)
