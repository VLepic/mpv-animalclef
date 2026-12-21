"""Cross-fit open-set matching between whole dorsal and lateral salamander groups."""
import json

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score,average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiments.graphs import META,OUT
from experiments.pattern_clusters import audit
from experiments.salamander_masked_miew import DEST,TRANSFER

ENCODERS = ['whole','crop','body','scene','adapted']
COLUMNS = {'whole':['whole'],'crop':['whole','crop'],'masked':['whole','crop','body','scene'],
           'adapted':ENCODERS,'masked_date':['whole','crop','body','scene'],'adapted_date':ENCODERS}


def features(index,all_ids,vectors):
    left,right = [index[META.orientation.loc[index].eq(v)] for v in ('top','right')]
    a,b = all_ids.get_indexer(left),all_ids.get_indexer(right)
    assert min(a.min(),b.min())>=0
    d = {}
    for key in ENCODERS:
        scores = (vectors[key][a]@vectors[key][b].T).clip(-1,1)
        low = np.partition(scores,-5,axis=1)[:,-5]
        high = np.partition(scores,-5,axis=0)[-5]
        d[key] = scores.flatten()
        d[key+'_margin'] = (scores-np.maximum(low[:,None],high)).flatten()
    ldate,rdate = [pd.to_datetime(META.date.loc[v]).to_numpy(dtype='datetime64[D]') for v in (left,right)]
    known = np.isfinite(ldate)[:,None]&np.isfinite(rdate)
    days = np.where(known,np.abs((ldate[:,None]-rdate).astype(float)),0)
    d['same_day'] = ((days==0)&known).flatten()
    d['log_days'] = np.log1p(days).flatten()
    d['missing_date'] = (~known).flatten()
    return pd.DataFrame(d),left,right


def columns(name):
    out = [c for k in COLUMNS[name] for c in (k,k+'_margin')]
    if name.endswith('_date'):
        out+=['same_day','log_days','missing_date']
    return out


def matching_tally(values,left,right,role,fold):
    yl,yr = [META.identity.loc[x].to_numpy() for x in (left,right)]
    kl,kr = [META.known_in_gallery.loc[x].to_numpy(dtype=bool) for x in (left,right)]
    rows = []
    for cohort,l,r in [('all',np.ones(len(left),bool),np.ones(len(right),bool)),('outside_gallery',~kl,~kr)]:
        truth = yl[l,None]==yr[r]
        if not truth.any():
            continue
        for model,x in values.items():
            score = x[np.ix_(l,r)]
            lt,rt = truth.any(1),truth.any(0)
            lh = truth[np.arange(l.sum()),score.argmax(1)][lt].sum()
            rh = truth[score.argmax(0),np.arange(r.sum())][rt].sum()
            rows.append(dict(source=fold,role=role,cohort=cohort,model=model,left=int(l.sum()),right=int(r.sum()),pairs=int(truth.sum()),
                             ap=average_precision_score(truth.ravel(),score.ravel()),top_hits=int(lh),top_queries=int(lt.sum()),
                             right_hits=int(rh),right_queries=int(rt.sum())))
    return rows


class GroupEvidence:
    def __init__(self,base,left,right,score,labeled):
        orient = META.orientation.loc[base.index]
        groups = base.groupby(base,sort=True).groups
        left_groups,right_groups = [],[]
        for name,ids in groups.items():
            view = orient.loc[ids]
            if view.eq('top').all():
                left_groups.append((str(name),ids,left.get_indexer(ids)))
            if view.eq('right').all():
                right_groups.append((str(name),ids,right.get_indexer(ids)))
        self.left = left_groups
        self.right = right_groups
        self.s = np.empty((len(left_groups),len(right_groups)))
        self.correct = np.zeros_like(self.s,dtype=int)
        self.total = np.array([len(idx) for _,idx,_ in left_groups])[:,None]*np.array([len(idx) for _,idx,_ in right_groups])
        self.labels = {}
        # Compute the two directed coverages using group reductions on all opposite photos.
        rv = np.column_stack([score[:,pos].max(axis=1) for _,_,pos in right_groups])
        lv = np.column_stack([score[pos].max(axis=0) for _,_,pos in left_groups])
        self.s[:] = .5*(np.vstack([rv[pos].mean(0) for _,_,pos in left_groups])+
                          np.vstack([lv[pos].mean(0) for _,_,pos in right_groups]).T)
        if labeled:
            lnames = [META.identity.loc[ids].value_counts().to_dict() for _,ids,_ in left_groups]
            rnames = [META.identity.loc[ids].value_counts().to_dict() for _,ids,_ in right_groups]
            for i,lc in enumerate(lnames):
                for j,rc in enumerate(rnames):
                    same = lc.keys()&rc.keys()
                    if same:
                        self.labels[i,j] = same
                        self.correct[i,j] = sum(lc[x]*rc[x] for x in same)

    def select(self,mode,cut):
        if mode=='mutual':
            left = np.arange(len(self.s))
            right = self.s.argmax(1)
            back = self.s.argmax(0)
            ok = (back[right]==left)&(self.s[left,right]>=cut)
        else:
            width = self.s.shape[1]
            benefit = np.concatenate((self.s-cut+1.e-12,np.zeros((len(self.s),len(self.s)))),axis=1)
            left,right = linear_sum_assignment(benefit,maximize=True)
            ok = right<width
            left,right = left[ok],right[ok]
            ok = self.s[left,right]>=cut
        return left[ok],right[ok]

    def count(self,l,r):
        names = set().union(*(self.labels.get((i,j),set()) for i,j in zip(l,r,strict=True)))
        return int(self.correct[l,r].sum()),int(self.total[l,r].sum()),len(names)


def tune(group,source,name):
    unique = np.unique(group.s)
    cuts = np.unique(np.r_[unique[-48:],np.quantile(unique,np.r_[np.linspace(.1,.98,24),.985,.99,.995])])
    rows = []
    best = None
    for mode in ('mutual','assignment'):
        for cut in cuts:
            l,r = group.select(mode,cut)
            good,total,animals = group.count(l,r)
            precision = good/total if total else 0
            rows.append(dict(source=source,method=name,mode=mode,cut=cut,merges=len(l),correct=good,added=total,animals=animals))
            rank = good,precision,float(cut),int(mode=='mutual')
            if good>=.9*total and animals>=3 and (best is None or rank>best[0]):
                best = (rank,mode,float(cut))
    return (None if best is None else best[1:]),rows


def report(role,fold,name,base,group,rule):
    l,r = group.select(*rule) if rule else (np.array([],int),np.array([],int))
    y = META.identity.loc[base.index].to_numpy() if role!='test' else None
    pred = base.copy()
    changes = []
    for i,j in zip(l,r,strict=True):
        dst,one,_ = group.left[i]
        _,two,_ = group.right[j]
        pred.loc[two] = dst
        for a in one:
            for b in two:
                changes.append(dict(source=fold,role=role,method=name,a=min(a,b),b=max(a,b),correct=None if y is None else META.identity.at[a]==META.identity.at[b],
                                    outside_gallery=bool(not META.known_in_gallery.at[a] and not META.known_in_gallery.at[b]) if y is not None else None))
    info = audit(base.to_numpy(),pred.to_numpy(),y)
    assert info['removed']==0 and info['added']==len(changes)
    if y is not None:
        info.update(base_ari=adjusted_rand_score(y,base))
        info['delta'] = info['ari']-info['base_ari']
        assert info['correct_added']==sum(c['correct'] for c in changes)
    rank = np.argsort(-group.s,axis=None)[:10]
    sample = []
    for order,(i,j) in enumerate(zip(*np.unravel_index(rank,group.s.shape),strict=True),start=1):
        sample.append(dict(source=fold,role=role,method=name,rank=order,one=group.left[i][0],two=group.right[j][0],
                           score=group.s[i,j],added=group.total[i,j],correct=group.correct[i,j] if y is not None else None))
    return dict(source=fold,role=role,method=name,merges=len(l),**info),changes,sample


def main():
    with np.load(DEST/'vectors.npz') as data:
        vectors = dict(data)
    ids = pd.Index(vectors.pop('ids'))
    folds = pd.read_csv(DEST/'folds.csv').set_index('image_id')
    decisions,stats,ranks,chosen,samples,cal = {},[],[],[],[],[]
    for fold,held in [('new0','new1'),('new1','new0')]:
        vectors['adapted'] = vectors['adapted_'+fold]
        src = folds[folds.panel.eq(fold)]
        sets = {}
        for role in ('fit','cal'):
            idx = src[src.part.eq(role)].index
            # The unsupervised density parent for calibration does not use a pattern model trained on the evaluation half.
            sets[role] = pd.read_csv(TRANSFER/f'{fold}_predictions.csv',dtype={'density':str}).set_index('image_id').density.loc[idx]
        sets['held'] = pd.read_csv(TRANSFER/f'{held}_predictions.csv',dtype={'pattern_medium':str}).set_index('image_id').pattern_medium
        sets['test'] = pd.read_csv(OUT/'107_salamander_density_repeats/test_predictions.csv',dtype={'five':str}).set_index('image_id').five
        ref = pd.read_csv(OUT/'107_salamander_density_repeats/mloci_deleni_potvrzene_opakovanym_shlukovanim.csv').set_index('image_id').cluster
        assert ref.loc[sets['test'].index].equals(sets['test'])
        models,rules = {},{}
        for role,base in sets.items():
            d,left,right = features(base.index,ids,vectors)
            truth = (META.identity.loc[left].to_numpy()[:,None]==META.identity.loc[right].to_numpy()).ravel()
            values = {k:d[k].to_numpy().reshape(len(left),len(right)) for k in ENCODERS}
            for name in COLUMNS:
                cols = columns(name)
                if role=='fit':
                    models[name] = make_pipeline(StandardScaler(),LogisticRegression(C=.3,max_iter=500)).fit(d[cols],truth)
                score = models[name].predict_proba(d[cols])[:,1].reshape(len(left),len(right))
                values['pair_'+name] = score
                if role=='fit':
                    continue
                group = GroupEvidence(base,left,right,score,role!='test')
                if role=='cal':
                    rules[name],rows = tune(group,fold,name)
                    cal.extend(rows)
                info,changes,top = report(role,fold,name,base,group,rules[name])
                stats.append(info)
                chosen.extend(changes)
                samples.extend(top)
            if role!='test':
                ranks.extend(matching_tally(values,left,right,role,fold))
            print(fold,role,len(base),flush=True)
        decisions[fold] = rules
    scores = pd.DataFrame(stats)
    edges = pd.DataFrame(chosen,columns=['source','role','method','a','b','correct','outside_gallery'])
    pd.DataFrame(cal).to_csv(DEST/'calibration.csv',index=False)
    pd.DataFrame(ranks).to_csv(DEST/'retrieval.csv',index=False)
    pd.DataFrame(samples).to_csv(DEST/'top_groups.csv',index=False)
    scores.to_csv(DEST/'evaluation.csv',index=False)
    edges.to_csv(DEST/'added_pairs.csv',index=False)
    (DEST/'rules.json').write_text(json.dumps(decisions,indent=2)+'\n')
    def edge_set(frame):
        return set(frame[['a','b']].itertuples(index=False,name=None))
    outcome = {}
    for name in ('adapted','adapted_date'):
        control = name.replace('adapted','masked')
        held = edges[edges.role.eq('held') & edges.correct.eq(True)]
        novel = edge_set(held[held.method.eq(name)])-edge_set(held[held.method.eq(control)])
        test = edges[edges.role.eq('test')&edges.method.eq(name)]
        agreed = edge_set(test[test.source.eq('new0')])&edge_set(test[test.source.eq('new1')])
        stats1 = scores[scores.method.eq(name)&scores.role.eq('held')]
        outside = len(edge_set(held[held.method.eq(name)&held.outside_gallery.eq(True)]))
        passes = bool(stats1.delta.gt(0).all() and (stats1.correct_added>=.90*stats1.added).all() and novel and outside and agreed)
        outcome[name] = dict(passes_screen=passes,confirmed_test_pairs=len(agreed),extra_correct_vs_control=len(novel),correct_outside_gallery=outside)
    (DEST/'decision.json').write_text(json.dumps(outcome,indent=2)+'\n')


if __name__=='__main__':
    main()
