"""Verify same-flank candidates using mutual local texture matches and RANSAC."""
import cv2
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score, average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, normalize

from experiments.graphs import META, OUT, ROOT
from experiments.lynx_regions import DEST
from experiments.pattern_clusters import audit

GLOBAL = ['miew','lora','miew_margin','lora_margin']
LOCAL = ['matches','inliers','coverage','fraction','similarity']


def verify(x, y, score):
    result = np.zeros(5)
    result[0] = np.log1p(len(x))
    if len(x)<4:
        return result
    trans, mask = cv2.estimateAffinePartial2D(x,y,method=cv2.RANSAC,ransacReprojThreshold=1.5,maxIters=200)
    if trans is None or not (.55<=np.linalg.norm(trans[:,0])<=1.8):
        return result
    good = mask.ravel().astype(bool)
    n = good.sum()
    if n<4:
        return result
    extent = min(cv2.contourArea(cv2.convexHull(points[good])) for points in (x,y))
    result[1:] = np.log1p(n), np.log1p(extent), n/len(x), np.mean(score[good])
    return result


@torch.inference_mode()
def patch_matches(vectors, mask, coords, left, right):
    output = []
    for offset in range(0,len(left),80):
        a = left[offset:offset+80]
        b = right[offset:offset+80]
        sim = torch.bmm(vectors[a],vectors[b].transpose(1,2))
        sim.masked_fill_(~(mask[a,:,None] & mask[b,None,:]),-2.)
        vals, inds = sim.topk(2,dim=2)
        backs = sim.argmax(dim=1)
        first = inds[:,:,0]
        reverse_vals = sim.topk(2,dim=1).values
        rev_gap = reverse_vals[:,0]-reverse_vals[:,1]
        mutual = backs.gather(1,first) == torch.arange(sim.shape[1],device='cuda')[None,:]
        mutual &= (vals[:,:,0]>.25) & (vals[:,:,0]-vals[:,:,1]>.025) & (rev_gap.gather(1,first)>.025)
        keep = mutual.cpu().numpy()
        match = first.cpu().numpy()
        strength = vals[:,:,0].float().cpu().numpy()
        for i, good in enumerate(keep):
            output.append(verify(coords[a[i],good],coords[b[i],match[i,good]],strength[i,good]))
    return np.stack(output)


def draw_edges(rows, positions, matrices, local):
    groups = []
    for side in ('left','right'):
        ids = rows.index[rows.orientation.eq(side)]
        if len(ids)<4:
            continue
        pos = positions.get_indexer(ids)
        assert (pos>=0).all()
        m,l = [matrix[np.ix_(pos,pos)].copy() for matrix in matrices]
        for sim in (m,l):
            np.fill_diagonal(sim,-2.)
        near = np.argsort(-m,axis=1,kind='stable')[:,:min(12,len(ids)-1)]
        candidate = np.zeros_like(m,bool)
        np.put_along_axis(candidate,near,True,axis=1)
        a,b = np.where(np.triu(candidate|candidate.T,1))
        valid = local[1].sum(1).cpu().numpy()
        usable = (valid[pos[a]]>=8) & (valid[pos[b]]>=8)
        a,b = a[usable],b[usable]
        frame = pd.DataFrame({'a':ids[a],'b':ids[b],'side':side})
        for name,sim in zip(('miew','lora'),(m,l),strict=True):
            other = np.partition(sim,-min(5,len(ids)-1),axis=1)[:,-min(5,len(ids)-1)]
            frame[name] = sim[a,b]
            frame[name+'_margin'] = sim[a,b]-(other[a]+other[b])/2
        if len(frame):
            frame[LOCAL] = patch_matches(*local,pos[a],pos[b])
            if rows.identity.notna().all():
                frame['match'] = rows.loc[ids[a]].identity.to_numpy()==rows.loc[ids[b]].identity.to_numpy()
            groups.append(frame)
    return pd.concat(groups,ignore_index=True)


def merge(base, scored, cutoff, geometry):
    groups = base.copy()
    eligible = scored[scored.score>=cutoff].copy()
    if geometry:
        eligible = eligible[(eligible.inliers>=np.log1p(4)-1e-6)&(eligible.coverage>=np.log1p(6))]
    eligible['ga'] = base.loc[eligible.a].to_numpy()
    eligible['gb'] = base.loc[eligible.b].to_numpy()
    eligible = eligible[eligible.ga!=eligible.gb]
    key = [tuple(sorted(x)) for x in zip(eligible.ga,eligible.gb,strict=True)]
    eligible['pair'] = pd.Series(key,index=eligible.index,dtype=object)
    choices = []
    sizes = base.value_counts()
    for (g,h), evidence in eligible.groupby('pair'):
        if sizes[g]*sizes[h]>36:
            continue
        evidence = evidence.sort_values('score',ascending=False)
        best = evidence.iloc[0]
        strength = best.score
        if min(sizes[g],sizes[h])>1:
            # A second pair must have distinct images on both sides.
            second = evidence[~(evidence.a.isin([best.a,best.b])|evidence.b.isin([best.a,best.b]))]
            if second.empty:
                continue
            strength = second.iloc[0].score
        choices.append((strength,g,h))
    used = set()
    for _,g,h in sorted(choices,reverse=True):
        if g not in used and h not in used:
            groups.loc[base.eq(h)] = g
            used.update((g,h))
    return groups


def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    with np.load(DEST/'regions.npz') as data:
        idx = pd.Index(data['image_id'])
        location = data['location']
        coords = np.stack((location%24,location//24),axis=-1).astype('f')
        local = (torch.from_numpy(data['vectors']).cuda(),torch.from_numpy(data['valid']).cuda(),coords)
    matrices = []
    for path,col in [(OUT/'62_reference_gallery/lynx/miew.npz','vectors'),(OUT/'60_species_lora/lynx/vectors.npz','adapted')]:
        with np.load(path) as pack:
            pos = pd.Index(pack['image_id']).get_indexer(idx)
            assert (pos>=0).all()
            vec = normalize(pack[col][pos])
            matrices.append(vec@vec.T)
    split = pd.read_csv(ROOT/'experiments/lynx_pair_verifier/split.csv')
    selections = {k:pd.Index(v.image_id) for k,v in split.groupby('partition')}
    original = pd.read_csv(OUT/'60_species_lora/lynx/common_clusters.csv').set_index('image_id').frozen_base.astype(str)
    assert set(original.index)==set(selections['holdout'])
    full = pd.read_csv(OUT/'60_species_lora/lynx/full_clusters.csv').set_index('image_id').adapted_direct.astype(str)
    trained_ids = set(META.loc[selections['train'].union(selections['cal'])].identity)
    selections['extra'] = full.index[~full.index.isin(original.index)&~META.loc[full.index].identity.isin(trained_ids)]
    selections['test'] = idx[META.loc[idx].split.eq('test')]
    test = pd.read_csv(OUT/'63_salamander_pattern/autonomous.csv').set_index('image_id').cluster
    parents = dict(holdout=original, extra=full.loc[selections['extra']], test=test.loc[selections['test']])
    values = {}
    for part,ids in selections.items():
        path = DEST/f'{part}_edges.csv'
        if path.exists():
            values[part] = pd.read_csv(path)
        else:
            values[part] = draw_edges(META.loc[ids],idx,matrices,local)
            values[part].to_csv(path,index=False)
        print(part,len(values[part]),flush=True)
    reports = []
    for name,features in [('global',GLOBAL),('geometry',GLOBAL+LOCAL)]:
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500,C=.4))
        model.fit(values['train'][features], values['train'].match)
        scored = {k:v.assign(score=model.predict_proba(v[features])[:,1]) for k,v in values.items()}
        ranked = scored['cal'].sort_values('score',ascending=False)
        if name=='geometry':
            ranked = ranked[(ranked.inliers>=np.log1p(4)-1e-6)&(ranked.coverage>=np.log1p(6))]
        correct = ranked.match.cumsum()
        accepted = (correct>=10)&(correct/np.arange(1,len(ranked)+1)>=.98)&~ranked.score.duplicated(keep='last')
        cut = ranked[accepted].score.min() if accepted.any() else 1.01
        for part,base in parents.items():
            pred = merge(base,scored[part],cut,name=='geometry')
            truth = None if part=='test' else META.loc[base.index].identity.to_numpy()
            report = audit(base.to_numpy(),pred.to_numpy(),truth)
            if truth is not None:
                report['base_ari'] = adjusted_rand_score(truth,base)
                report['ap'] = average_precision_score(scored[part].match,scored[part].score)
            reports.append(dict(method=name,part=part,cut=cut,**report))
            pd.DataFrame({'base':base,'cluster':pred}).to_csv(DEST/f'{part}_{name}.csv',index_label='image_id')
    table=pd.DataFrame(reports)
    table.to_csv(DEST/'evaluation.csv',index=False)
    print(table.to_string(index=False),flush=True)


if __name__ == '__main__':
    main()
