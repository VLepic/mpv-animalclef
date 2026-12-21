"""Cross-fit learned gland embeddings against independently registered pore geometry."""
import json

import cv2
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiments import salamander_gland_registration as reg
from experiments.graphs import META,OUT
from experiments.salamander_gland_embedding import DEST
from experiments.salamander_masked_assignment import GroupEvidence,matching_tally,report,tune
from experiments.salamander_masked_miew import DEST as BODY,TRANSFER

MODELS = {'geometry':reg.GEOMETRY,'synthetic':['synthetic','synthetic_margin'],
          'paired':['paired','paired_margin'],'joint':reg.GEOMETRY+['paired','paired_margin','synthetic','synthetic_margin']}


def geometry(records,views):
    p = DEST/'dot_geometry.npz'
    if not p.exists():
        t,r = views
        x,y = [np.stack([reg.dot_map(records[i]) for i in v]) for v in views]
        s,pose = reg.search(x,y,reg.poses())
        valid = (x.max((1,2))[:,None]>0)&(y.max((1,2))>0)
        s[~valid] = -1
        np.savez(p,top=t.to_numpy(),right=r.to_numpy(),peak=s,pose=pose,valid=valid)
    with np.load(p) as g:
        assert np.array_equal(g['top'],views[0]) and np.array_equal(g['right'],views[1])
        return g['peak'],g['pose'],g['valid']


def panels(fold,held,folds):
    src = folds[folds.panel.eq(fold)]
    density = pd.read_csv(TRANSFER/f'{fold}_predictions.csv',dtype={'density':str}).set_index('image_id').density
    data = {part:density.loc[src.index[src.part==part]] for part in ('fit','cal')}
    data['held'] = pd.read_csv(TRANSFER/f'{held}_predictions.csv',dtype={'pattern_medium':str}).set_index('image_id').pattern_medium
    data['test'] = pd.read_csv(OUT/'107_salamander_density_repeats/test_predictions.csv',dtype={'five':str}).set_index('image_id').five
    return data


def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    with np.load(DEST/'vectors.npz') as data:
        vectors = dict(data)
    ids = pd.Index(vectors.pop('ids'))
    views = [ids[META.orientation.loc[ids].eq(v)] for v in ('top','right')]
    records = reg.extract()
    peaks,poses,geom_valid = geometry(records,views)
    matrices = reg.poses()
    check = pd.read_csv(reg.DEST/'test_pairs.csv.gz')
    archive = peaks[views[0].get_indexer(check.top),views[1].get_indexer(check.right)]
    error = np.abs(archive-check.peak)
    assert error.max()<.001,error.max()
    pd.DataFrame([dict(pairs=len(check),maximum=float(error.max()))]).to_csv(DEST/'reproduction.csv',index=False)
    folds = pd.read_csv(BODY/'folds.csv').set_index('image_id')
    ranks,stats,edges,choices,cal,shortlists,highest = [],[],[],{},[],[],[]
    verified = {}
    for fold,held in [('new0','new1'),('new1','new0')]:
        rules,models = {},{}
        for role,base in panels(fold,held,folds).items():
            left,right = [base.index[META.orientation.loc[base.index].eq(v)] for v in ('top','right')]
            ix,iy = views[0].get_indexer(left),views[1].get_indexer(right)
            il,ir = ids.get_indexer(left),ids.get_indexer(right)
            valid = vectors['valid'][il,None]&vectors['valid'][ir]
            vv = np.ix_(ix,iy)
            peak = peaks[vv]
            good = geom_valid[vv]
            sims = {'peak':peak}
            mask = reg.shortlist(peak,10)&good
            retrieved = dict(geometry=mask.copy())
            evidence = {}
            for name in ('synthetic','paired'):
                vectors_ = vectors[name+'_'+fold]
                m = np.where(valid,vectors_[il]@vectors_[ir].T,-1.)
                sims[name] = m
                floor = np.maximum(np.partition(m,-5,axis=1)[:,-5,None],np.partition(m,-5,axis=0)[-5])
                evidence[name] = m
                evidence[name+'_margin'] = m-floor
                retrieved[name] = reg.shortlist(m,10)&valid
                mask |= retrieved[name]
            retrieved['union'] = mask
            l,r = np.where(mask)
            k1,k2 = left.to_numpy()[l],right.to_numpy()[r]
            p = DEST/f'{fold}_{role}_pairs.csv.gz'
            if p.exists():
                table = pd.read_csv(p)
                assert np.array_equal(table.top,k1) and np.array_equal(table.right,k2)
            else:
                geom = []
                for i,j,x,y in zip(k1,k2,ix[l],iy[r],strict=True):
                    key = (i,j)
                    if key not in verified:
                        verified[key] = reg.verify(records[i],records[j],matrices[poses[x,y]])
                    geom.append(verified[key])
                table = pd.DataFrame(geom).assign(top=k1,right=k2,peak=peak[l,r])
                for name,v in evidence.items():
                    table[name] = v[l,r]
                table.to_csv(p,index=False)
            truth = META.identity.loc[left].to_numpy()[:,None]==META.identity.loc[right].to_numpy()
            if role!='test':
                for name,keep in retrieved.items():
                    shortlists.append(dict(source=fold,role=role,method=name,candidates=int(keep.sum()),hits=int(truth[keep].sum()),positives=int(truth.sum())))
            for name,cols in MODELS.items():
                if role=='fit':
                    models[name] = make_pipeline(StandardScaler(),LogisticRegression(C=.3,max_iter=400)).fit(table[cols],truth[l,r])
                score = np.zeros_like(peak)
                score[l,r] = models[name].predict_proba(table[cols])[:,1]
                sims['pair_'+name] = score
                if role=='fit':
                    continue
                group = GroupEvidence(base,left,right,score,role!='test')
                if role=='cal':
                    rules[name],rows = tune(group,fold,name)
                    cal.extend(rows)
                info,changes,top = report(role,fold,name,base,group,rules[name])
                stats.append(info)
                edges.extend(changes)
                highest.extend(top)
            if role!='test':
                ranks.extend(matching_tally(sims,left,right,role,fold))
            print(fold,role,len(table),flush=True)
        choices[fold] = rules
    stats = pd.DataFrame(stats)
    changes = pd.DataFrame(edges,columns=['source','role','method','a','b','correct','outside_gallery'])
    pd.DataFrame(ranks).to_csv(DEST/'retrieval.csv',index=False)
    pd.DataFrame(shortlists).to_csv(DEST/'shortlist.csv',index=False)
    stats.to_csv(DEST/'evaluation.csv',index=False)
    changes.to_csv(DEST/'added_pairs.csv',index=False)
    pd.DataFrame(highest).to_csv(DEST/'top_groups.csv',index=False)
    pd.DataFrame(cal).to_csv(DEST/'calibration.csv',index=False)
    (DEST/'rules.json').write_text(json.dumps(choices,indent=2)+'\n')
    def edge_set(frame):
        return set(frame[['a','b']].itertuples(index=False,name=None))
    held = changes[changes.role.eq('held')&changes.correct.eq(True)]
    def common_test(method):
        tests = changes[changes.role.eq('test')&changes.method.eq(method)]
        return edge_set(tests[tests.source.eq('new0')])&edge_set(tests[tests.source.eq('new1')])
    extra = edge_set(held[held.method.eq('joint')])-edge_set(held[held.method.eq('geometry')])
    confirmed = common_test('joint')
    newtest = confirmed-common_test('geometry')
    s = stats[stats.method.eq('joint')&stats.role.eq('held')]
    outside = len(edge_set(held[held.method.eq('joint')&held.outside_gallery.eq(True)]))
    decision = bool(s.delta.gt(0).all() and (s.correct_added>=.90*s.added).all() and outside and extra and newtest)
    (DEST/'decision.json').write_text(json.dumps(dict(passes_screen=decision,new_correct_vs_geometry=len(extra),confirmed_test_pairs=len(confirmed),
                               new_test_vs_geometry=len(newtest),correct_outside_gallery=outside),indent=2)+'\n')


if __name__=='__main__':
    main()
