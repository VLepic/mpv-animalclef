"""Find closed geometric keypoint tracks across three distinct lizard pictures."""
import json

import cv2
import numpy as np
import pandas as pd

from experiments.hsu_lizard_matching import OUTPUT
from experiments.competition_graph import export
from experiments.lizard_belly_eval import archive_partition
from experiments.lizard_dense_belly import OUT,PANELS,sources
from experiments.lizard_recapture_evaluate import masks_for,measure,partition,leave_one_out

DEST = OUT/'128_lizard_three_view_tracks'


def retained(data,body):
    points,pairs,triples = (data[key] for key in ('keypoints','pairs','matches'))
    sizes = points.shape[:2]
    observed = np.zeros(sizes,'int32')
    inside,cell = np.zeros(sizes,bool),np.zeros(sizes,int)
    for i,(mask,(origin,size)) in enumerate(body):
        xy = points[i]
        x,y = np.clip(np.rint(xy).astype(int),0,511).T
        inside[i] = mask[y,x]>0
        cx,cy = np.clip(np.floor(4*(xy-origin)/size),0,3).astype(int).T
        cell[i] = cx+4*cy
    endpoints = pairs[triples[:,0]]
    for s in (0,1):
        np.add.at(observed,(endpoints[:,s],triples[:,s+1]),1)
    rarity = np.log((len(points)+1)/(1+observed))/np.log(len(points)+1)
    offsets = np.searchsorted(triples[:,0],np.arange(len(pairs)+1))
    edges = {}
    for ix in np.flatnonzero(np.diff(offsets)>=4):
        a,b = pairs[ix]
        i,j = triples[offsets[ix]:offsets[ix+1],1:].T
        ok = inside[a,i]&inside[b,j]
        i,j = i[ok],j[ok]
        if len(i)<4:
            continue
        affine,inlier = cv2.estimateAffinePartial2D(points[a,i],points[b,j],method=cv2.RANSAC,
            ransacReprojThreshold=7.,maxIters=1000,confidence=.995)
        if affine is None or not .45<=np.linalg.norm(affine[:,0])<=2.2:
            continue
        use = inlier.ravel().astype(bool)
        i,j = i[use],j[use]
        if len(i)<4 or min(len(np.unique(cell[a,i])),len(np.unique(cell[b,j])))<3:
            continue
        assert len(np.unique(i))==len(np.unique(j))==len(i)
        edges[(a,b)] = dict(zip(i,j,strict=True))
    return edges,cell,rarity


def cyclic(a,b,c,one,two,three,cells,rarity):
    keys = [(x,y,three[x]) for x,y in one.items() if x in three and two.get(y)==three[x]]
    if not keys:
        return 0,0,0.
    positions = np.asarray(keys).T
    coverage = min(len(np.unique(cells[p,u])) for p,u in zip((a,b,c),positions,strict=True))
    weights = np.array([rarity[p,u] for p,u in zip((a,b,c),positions,strict=True)])
    strength = float(weights.min(axis=0).sum()) if len(keys)>=4 and coverage>=3 else 0.
    return len(keys),coverage,strength


def tracks(role,ids,body,truth):
    n = len(ids)
    sides = {}
    records = []
    rng = np.random.default_rng(128)
    for matcher in ('aliked','sift'):
        folder = OUTPUT if role=='test' else PANELS/role
        with np.load(folder/f'{matcher}_matches.npz') as data:
            assert np.array_equal(data['image_ids'],ids)
            edges,cell,rarity = retained(data,body)
        neighbors = [set() for _ in range(n)]
        for a,b in edges:
            neighbors[a].add(b)
        matrix = np.zeros((n,n),'float64')
        for (a,b),one in edges.items():
            for c in sorted(neighbors[a]&neighbors[b]):
                two,three = edges[b,c],edges[a,c]
                count,cells,strength = cyclic(a,b,c,one,two,three,cell,rarity)
                shuffled = dict(zip(two,rng.permutation(list(two.values())),strict=True))
                nc,ng,ns = cyclic(a,b,c,one,shuffled,three,cell,rarity)
                records.append(dict(role=role,matcher=matcher,a=ids[a],b=ids[b],c=ids[c],tracks=count,cells=cells,
                                    score=strength,shuffled_tracks=nc,shuffled_cells=ng,shuffled_score=ns,
                                    same=None if truth is None else truth[a]==truth[b]==truth[c]))
                for i,j in ((a,b),(b,c),(a,c)):
                    matrix[i,j] = max(matrix[i,j],strength)
        sides[matcher] = matrix[np.triu_indices(n,1)]
    sides['either'] = np.maximum(sides['aliked'],sides['sift'])
    return sides,records


def main():
    all_tracks,results,search,changes,groups,thresholds = [],[],[],[],[],{}
    for role in ('cal','holdout','test'):
        panel = sources(role)
        ids = panel.index.to_numpy()
        truth = panel.identity.to_numpy() if role!='test' else None
        base = panel.hsu.to_numpy()
        pairs = np.column_stack(np.triu_indices(len(ids),1))
        a,b = pairs.T
        frame = pd.DataFrame({'hsu_pair':base[a]==base[b]})
        older = pd.read_csv(OUT/'92_lizard_texture'/f'{role}_predictions.csv',dtype={'image_id':str}).set_index('image_id').loc[ids,'rare_points'].to_numpy()
        sides,records = tracks(role,ids,masks_for(role,ids),truth)
        all_tracks.extend(records)
        scores = pd.DataFrame({'a':ids[a],'b':ids[b],**sides})
        scores.to_csv(DEST/f'{role}_scores.csv.gz',index=False)
        output = pd.DataFrame({'before':base},index=panel.index)
        for method,s in sides.items():
            if role=='cal':
                feasible = []
                for cut in np.unique(s[(s>0)&~frame.hsu_pair]):
                    pred = partition('add',cut,s,frame,base,pairs)
                    stat = measure(base,pred,pairs,truth)
                    search.append(dict(method=method,cut=cut,**stat))
                    if stat['helped']>=3 and stat['good']>=.95*stat['added']:
                        feasible.append((stat['good'],stat['good']/stat['added'],cut))
                thresholds[method] = float(max(feasible)[-1]) if feasible else None
            pred = partition('add',thresholds[method],s,frame,base,pairs)
            report = measure(base,pred,pairs,truth)
            if truth is not None:
                report.update(leave_one_out(base,pred,truth))
            results.append(dict(role=role,method=method,eligible=int((s>0).sum()),
                                eligible_outside=int(((s>0)&~frame.hsu_pair).sum()),**report))
            select = np.flatnonzero((pred[a]==pred[b])&~frame.hsu_pair)
            assert not report['removed'] and len(select)==report['added']
            for group in np.unique(pred[a[select]]):
                keys = select[pred[a[select]]==group]
                groups.append(dict(role=role,method=method,group=int(group),size=len(keys),
                                   correct=None if truth is None else int((truth[a[keys]]==truth[b[keys]]).sum())))
            for k in select:
                changes.append(dict(role=role,method=method,a=ids[a[k]],b=ids[b[k]],rare92=older[a[k]]==older[b[k]],
                                    correct=None if truth is None else truth[a[k]]==truth[b[k]]))
            output[method] = pred
        output.to_csv(DEST/f'{role}_predictions.csv')
    all_stats = pd.DataFrame(results)
    all_stats.to_csv(DEST/'evaluation.csv',index=False)
    pd.DataFrame(all_tracks).to_csv(DEST/'triangles.csv',index=False)
    pd.DataFrame(search).to_csv(DEST/'calibration.csv',index=False)
    edges = pd.DataFrame(changes,columns=['role','method','a','b','rare92','correct'])
    edges.to_csv(DEST/'added_pairs.csv',index=False)
    edits = pd.DataFrame(groups,columns=['role','method','group','size','correct'])
    edits.to_csv(DEST/'merges.csv',index=False)
    (DEST/'rules.json').write_text(json.dumps(thresholds,indent=2)+'\n')
    history = archive_partition(ids,base,output.either)
    history.to_csv(DEST/'history.csv',index=False)
    held = all_stats[all_stats.method.eq('either')&all_stats.role.eq('holdout')].iloc[0]
    test = edits[edits.method.eq('either')&edits.role.eq('test')]
    verified = edits[edits.method.eq('either')&edits.role.eq('holdout')&edits.correct.eq(edits['size'])]
    new92 = int((edges.method.eq('either')&edges.role.eq('test')&edges.rare92.eq(False)).sum())
    largest = int(verified['size'].max()) if len(verified) else 0
    size = int(test['size'].max()) if len(test) else 0
    ok = (new92>0 and held.helped>=3 and held.good>=.95*held.added and held.min_delta>0
          and 0<size<=largest and len(history)>0 and history.different_from_candidate.min()>0)
    if ok:
        parent = OUT/'63_salamander_pattern/autonomous.csv'
        origin = pd.read_csv(parent,dtype=str).set_index('image_id').loc[ids,'cluster']
        assert np.array_equal(base[:,None]==base,origin.to_numpy()[:,None]==origin.to_numpy())
        pred = output.either.map(origin.groupby(output.either).first())
        pred.index = pred.index.astype(int)
        export(parent,{'TexasHornedLizards':pred},DEST,filename='jesteri_shoda_brisnich_bodu_na_trech_fotkach.csv')
    (DEST/'decision.json').write_text(json.dumps(dict(exported=bool(ok),test_moves=len(test),new_test_pairs_over_92=new92,
              largest_test=size,largest_verified=largest),indent=2)+'\n')


if __name__=='__main__':
    cv2.setNumThreads(1)
    cv2.setRNGSeed(128)
    main()
