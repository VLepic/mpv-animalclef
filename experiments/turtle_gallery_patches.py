"""Verify earlier identified turtle sightings with two-scale body correspondences."""
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import argparse
import json

import cv2
import numpy as np
import pandas as pd
import torch
from kornia.feature import HardNet

from experiments.lynx_patch_matching.run import WIDTH, extract_body
from experiments.salamander_turtle_patches.run import SEG, TURTLE
from experiments import graphs
from experiments.turtle_head_pairs import all_scores
from experiments.turtle_historical_identity import DEST as HISTORICAL, sources
from experiments.turtle_parent import evaluate

DEST = graphs.OUT/'94_turtle_gallery_patches'


@torch.inference_mode()
def shortlist(meta,banks,members,panels):
    names = np.random.default_rng(93).permutation(sorted(meta.identity.dropna().unique()))
    halves = dict(zip(('half0','half1'),np.array_split(names,2),strict=True))
    records = []
    for (role,cutoff), batch in members.groupby(['role','cutoff']):
        queries = np.sort(batch.image_id.unique())
        refs = meta[meta.split.eq('train') & meta.year.lt(cutoff)]
        if role in panels:
            refs = refs[~refs.index.isin(panels[role].index)]
        if not len(refs):
            continue
        ref_ids = refs.index.to_numpy()
        encounters = pd.MultiIndex.from_frame(refs[['identity','date']]).factorize()[0]
        for scenario in (('full','half0','half1') if role=='cal' else ('full',)):
            eligible = np.arange(len(refs)) if scenario=='full' else np.flatnonzero(refs.identity.isin(halves[scenario]))
            chosen = set()
            for bank in banks.values():
                score = (bank[meta.index.get_indexer(queries)] @ bank[meta.index.get_indexer(ref_ids[eligible])].T).cpu().numpy()
                for key,order in zip(queries,np.argsort(-score,axis=1,kind='stable'),strict=True):
                    seen = set()
                    for j in eligible[order]:
                        encounter = encounters[j]
                        if encounter not in seen:
                            seen.add(encounter)
                            chosen.add((key,ref_ids[j]))
                            if len(seen)==6:
                                break
            records.extend((role,int(cutoff),scenario,a,b) for a,b in sorted(chosen))
    return pd.DataFrame(records,columns=['role','cutoff','scenario','image_id','reference'])


def extract(key,record,root):
    if record['status']!='sam_mask':
        return None
    gray = cv2.imread(str(root/record['rgb_path']),cv2.IMREAD_GRAYSCALE)
    x,y,x1,y1 = record['crop_box']
    mask = cv2.imread(str(root/record['mask_path']),cv2.IMREAD_GRAYSCALE)[y:y1,x:x1]
    return extract_body(gray,mask)


@torch.inference_mode()
def match(pairs,destination=DEST):
    cv2.setNumThreads(1)
    cv2.setRNGSeed(94)
    keys = pd.Index(np.unique(pairs[['image_id','reference']].to_numpy()))
    root = SEG[TURTLE]
    records = {int(r['image_id']):r for r in json.loads((root/'records.json').read_text())}
    sizes = np.zeros(len(keys),dtype=int)
    points = np.zeros((len(keys),WIDTH,2),dtype='float32')
    vectors = torch.zeros((2,len(keys),WIDTH,128),device='cuda')
    model = HardNet().cuda().eval()
    with ThreadPoolExecutor(max_workers=4) as executor:
        # Bound decoded image and patch memory while overlapping CPU extraction with encoding.
        for start in range(0,len(keys),24):
            ids = keys[start:start+24]
            batches = list(executor.map(lambda key: extract(key,records[key],root),ids))
            for offset, result in enumerate(batches):
                if result is None:
                    continue
                xy,_,patches = result
                index = start+offset
                n = len(xy)
                sizes[index] = n
                points[index,:n] = xy
                for scale,values in enumerate(patches):
                    inputs = torch.from_numpy(values[:,None]).cuda().float()/255
                    vectors[scale,index,:n] = model(inputs)
            if start % 480==0:
                print('descriptors',start,'/',len(keys),flush=True)
    a,b = (keys.get_indexer(pairs[col]) for col in ('image_id','reference'))
    first,second = all_scores(points,sizes,vectors,a,b)
    pairs = pairs.assign(patch6=first,patch10=second,evidence=np.minimum(first,second))
    pd.DataFrame({'image_id':keys,'points':sizes}).to_csv(destination/'points.csv',index=False)
    return pairs


def prepare(meta,banks,panels):
    members = pd.read_csv(HISTORICAL/'members.csv',dtype={'group':str})
    members = members[members.role.ne('fit')].copy()
    previous = pd.read_csv(HISTORICAL/'observations.csv.gz',dtype={'group':str})
    cutoffs = previous[['role','group','year','cutoff']].drop_duplicates()
    members = members.merge(cutoffs,on=['role','group','year'],validate='many_to_one')
    members.to_csv(DEST/'members.csv',index=False)
    candidates = shortlist(meta,banks,members,panels)
    candidates.to_csv(DEST/'shortlist.csv.gz',index=False)
    pairs = candidates[['image_id','reference']].drop_duplicates(ignore_index=True)
    print('pairs',len(pairs),'seen in',len(candidates),'panel and gallery combinations',flush=True)
    match(pairs).to_csv(DEST/'local_scores.csv.gz',index=False)


def rankings(meta,destination=DEST):
    proposals = pd.read_csv(destination/'shortlist.csv.gz')
    scores = pd.read_csv(destination/'local_scores.csv.gz')
    proposals = proposals.merge(scores,on=['image_id','reference'],validate='many_to_one')
    proposals['name'] = meta.loc[proposals.reference].identity.to_numpy()
    proposals['date'] = meta.loc[proposals.reference].date.to_numpy()
    cols = ['role','scenario','cutoff','image_id']
    assert (meta.loc[proposals.reference].year.to_numpy()<proposals.cutoff.to_numpy()).all()
    best = proposals.groupby(cols+['name','date'],as_index=False).evidence.max()
    best = best.sort_values('evidence',ascending=False,kind='stable')
    best['day_rank'] = best.groupby(cols+['name']).cumcount()+1
    first = best[best.day_rank.eq(1)].drop(columns=['day_rank','date'])
    second = best[best.day_rank.eq(2)].drop(columns=['day_rank','date']).rename(columns={'evidence':'second'})
    table = first.merge(second,on=cols+['name'],how='left',validate='one_to_one')
    out = []
    for visit in ('one','two'):
        work = table.copy()
        if visit=='two':
            work.evidence = work.second.fillna(0)
        work = work.sort_values('evidence',ascending=False,kind='stable')
        work['rank'] = work.groupby(cols).cumcount()+1
        top = work[work['rank']==1].drop(columns=['rank','second'])
        other = work[work['rank']==2][cols+['evidence']].rename(columns={'evidence':'rival'})
        top = top.merge(other,on=cols,how='left',validate='one_to_one')
        top['margin'] = top.evidence-top.rival.fillna(0)
        top['visits'] = visit
        top['correct'] = top.name.to_numpy()==meta.loc[top.image_id].identity.to_numpy()
        out.append(top)
    return pd.concat(out,ignore_index=True)


def calibration(table):
    rows,rules = [],{}
    for visits in ('one','two'):
        cal = table[table.visits.eq(visits) & table.role.eq('cal')]
        possibilities = []
        for cut,gap in product(range(3,16),(1,2,4,6)):
            selected = cal[cal.evidence.ge(cut) & cal.margin.ge(gap)]
            valid = []
            for scenario,part in [('full',selected[selected.scenario.eq('full')]),('half',selected[selected.scenario.ne('full')])]:
                right = part[part.correct]
                valid.append(len(part)>0 and len(right)>=.99*len(part) and right.name.nunique()>=5)
                rows.append(dict(visits=visits,cut=cut,gap=gap,scenario=scenario,accepted=len(part),right=len(right),
                                 animals=right.name.nunique()))
            if all(valid):
                possibilities.append((int(selected.correct.sum()),cut,gap))
        rules[visits] = list(max(possibilities)[1:]) if possibilities else None
    (DEST/'rules.json').write_text(json.dumps(rules,indent=2)+'\n')
    pd.DataFrame(rows).to_csv(DEST/'calibration.csv',index=False)
    return rules


def decisions(base,meta,votes,half):
    split,merge = base.copy(),base.copy()
    eligible = []
    for group,ids in base.groupby(base,sort=True).groups.items():
        rows = meta.loc[ids]
        names = {}
        for year,part in rows.groupby('year'):
            chosen = votes.loc[part.index.intersection(votes.index)]
            if len(chosen)==0 or chosen.name.nunique()!=1 or (half and 2*len(chosen)<len(part)):
                break
            names[year] = chosen.name.iloc[0]
        else:
            values = sorted(set(names.values()))
            if len(values)>1:
                for name in values[1:]:
                    split.loc[rows.index[rows.year.map(names).eq(name)]] = f'{group}_historie94_{name}'
            else:
                chosen = votes.loc[rows.index.intersection(votes.index)]
                eligible.append((values[0],group,len(chosen)/len(rows),int(chosen.evidence.max())))
    table = pd.DataFrame(eligible,columns=['name','group','coverage','strength'])
    for _,part in table.groupby('name'):
        ordered = part.sort_values(['coverage','strength','group'],ascending=[False,False,True])
        labels = ordered.group.tolist()
        for one,two in zip(labels[::2],labels[1::2]):
            merge.loc[base.eq(two)] = one
    return split,merge


def report(meta,panels,destination=DEST,rules=None):
    scores = rankings(meta,destination)
    if rules is None:
        rules = calibration(scores)
    scores['correct'] = scores.correct.astype('boolean').mask(scores.role.eq('test'))
    scores['accepted'] = False
    for visits,rule in rules.items():
        if rule is not None:
            scores.loc[scores.visits.eq(visits),'accepted'] = scores.evidence.ge(rule[0]) & scores.margin.ge(rule[1])
    scores.to_csv(destination/'votes.csv.gz',index=False)
    results = []
    for role,base in panels.items():
        truth = None if role=='test' else meta.loc[base.index].identity
        output = pd.DataFrame({'before':base})
        for visits,half in product(('one','two'),(False,True)):
            votes = scores[scores.role.eq(role) & scores.visits.eq(visits) & scores.accepted].set_index('image_id')
            assert votes.index.is_unique
            for action,pred in zip(('split','merge'),decisions(base,meta,votes,half),strict=True):
                method = visits+('_half' if half else '_any')
                output[method+'_'+action] = pred
                stats = evaluate(role,0,base,pred,truth)
                assert stats['added' if action=='split' else 'removed']==0
                results.append(dict(method=method,action=action,votes=len(votes),**stats))
        output.to_csv(destination/(role+'_predictions.csv'))
    pd.DataFrame(results).to_csv(destination/'evaluation.csv',index=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--prepare',action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(2)
    meta,banks,panels = sources()
    if args.prepare:
        prepare(meta,banks,panels)
    report(meta,panels)
