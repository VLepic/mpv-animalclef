"""Apply the frozen majority rule on mixed panels and score only the labelled animals."""
import json

import cv2
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage,fcluster
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiments import salamander_same_partition as prior
from experiments import salamander_component_selection as study
from experiments import salamander_component_majority as majority
from experiments import salamander_consensus_transfer as transfer
from experiments.graphs import META
from experiments.salamander_consensus_predictions import HELD
from experiments.salamander_mixed_parents import DEST,select


def prepare():
    rows,_,raw = prior.load()
    ids = rows.index
    matrices = dict(spots=raw[-2],fraction=raw[-1])
    with np.load(prior.BODY/'vectors.npz') as data:
        loc = pd.Index(data['ids']).get_indexer(ids)
        assert loc.min()>=0
        for name in prior.IMAGE:
            x = data[name][loc]
            matrices[name] = x@x.T
    return ids,matrices


def predict(index,fit,matrices,ids,rules,old):
    cols = ['same_day','log_days','missing_day']+[c for v in prior.SETS['adapted'] for c in (v,v+'_margin')]
    parts = np.arange(len(index))
    for view in prior.VIEWS:
        sub = fit[META.orientation.loc[fit].eq(view)]
        frame = prior.feature_table(sub,ids,matrices)
        y = META.identity.loc[sub].to_numpy()
        a,b = np.triu_indices(len(y),1)
        reg = make_pipeline(StandardScaler(),LogisticRegression(C=.3,max_iter=500)).fit(frame[cols],y[a]==y[b])
        idx = np.flatnonzero(META.orientation.loc[index].eq(view))
        features = prior.feature_table(index[idx],ids,matrices)
        tree = linkage(1-reg.predict_proba(features[cols])[:,1],method='average')
        p = fcluster(tree,1-rules[view],criterion='distance')
        _,rep,z = np.unique(p,return_inverse=True,return_index=True)
        parts[idx] = idx[rep[z]]
    base = pd.factorize(old)[0]
    mode = rules['mode']
    return base if mode=='parent' else prior.partition(base,prior.restore(old,parts),mode)


def stats_for(panel,base,pred,members,edits):
    known = base.index[META.split.loc[base.index].eq('train')]
    scopes = {'all':known,'outside_gallery':known[~META.known_in_gallery.loc[known]]}
    scores = []
    for scope,q in scopes.items():
        scores.append(dict(panel=panel,scope=scope,images=len(q),components=len(members),
                           **study.stats(base.to_frame('before'),pred,q,True)))
    for digest,s in members.items():
        ix = s.index.intersection(known)
        y = META.identity.loc[ix].to_numpy()
        a,b = np.triu_indices(len(ix),1)
        v = pred.loc[ix].to_numpy()
        w = base.loc[ix].to_numpy()
        added,old = v[a]==v[b],w[a]==w[b]
        for x,z,new in zip(a[added!=old],b[added!=old],added[added!=old],strict=True):
            edits.append(dict(panel=panel,component=digest,a=min(ix[x],ix[z]),b=max(ix[x],ix[z]),added=new,same=y[x]==y[z]))
    return scores


def main():
    cv2.setNumThreads(1)
    cv2.setRNGSeed(49)
    ids,matrices = prepare()
    designs,giant = select()
    old = prior.splits()
    extra,_ = transfer.designs()
    models = {}
    stages = {k:pd.read_csv(DEST/f'{k}_stages.csv',dtype={'density107':str}).set_index('image_id') for k in designs}
    giant_log = []
    for name,q in designs.items():
        base = stages[name].density107
        assert base.index.equals(q)
        surviving = base.loc[q.intersection(giant)]
        gid = surviving.value_counts().idxmax()
        group = q[base.eq(gid)]
        labelled = group[META.split.loc[group].eq('train')]
        giant_log.append(dict(panel=name,original_photos_present=len(surviving),together=len(group.intersection(giant)),
                              total=len(group),labelled=len(labelled),labelled_animals=META.identity.loc[labelled].nunique()))
    for split,bank,rules_file,original in [(old,prior.DEST/'adapted.npz',prior.DEST/'rules.json',True),
                                          (extra,transfer.DEST/'adapted.npz',transfer.DEST/'partition_rules.json',False)]:
        frames = {}
        settings = json.loads(rules_file.read_text())
        with np.load(bank) as data:
            pos = pd.Index(data['ids']).get_indexer(ids)
            assert pos.min()>=0
            for fold,d in split.items():
                first = fold.split('_')[0]
                held = HELD[first]
                f = (prior.DEST/f'{fold}_cal_predictions.csv' if original else transfer.DEST/f'{fold}_cal.csv')
                frames[fold,'cal'] = pd.read_csv(f).set_index('image_id')
                x = data[fold][pos]
                matrices['adapted'] = x@x.T
                rules = settings[fold]['adapted'] if original else settings[fold]
                for mode in ('uniform','neighbours'):
                    role = held+'_'+mode
                    ix = designs[role]
                    kj = ix[META.split.loc[ix].eq('train')]
                    assert set(META.identity.loc[kj]).isdisjoint(META.identity.loc[d['fit'].union(d['cal'])])
                    base = stages[role].density107
                    labels = predict(ix,d['fit'],matrices,ids,rules,base)
                    frames[fold,mode] = pd.DataFrame({'before':base,'adapted':labels})
        previous = [p for p in (study.DEST/'registration.csv',transfer.DEST/'registration.csv',
                                majority.DEST/'registration.csv',DEST/'registration.csv') if p.exists()]
        evidence,members = study.extract(frames,embeddings_path=bank,destination=DEST/'arbitration',
                                         additional_cache=previous,labelled_roles={'cal'})
        for mode in ('uniform','neighbours'):
            query = {(k,'test' if role==mode else role):v for (k,role),v in frames.items() if role in (mode,'cal')}
            ev = {(k,'test' if role==mode else role):v for (k,role),v in evidence.items() if role in (mode,'cal')}
            g = {(k,'test' if role==mode else role):v for (k,role),v in members.items() if role in (mode,'cal')}
            preds,_,_ = transfer.assess(query,ev,g,False,role='test')
            models.update({(k,mode):v for k,v in preds.items()})
    scores,edits = [],[]
    for role in designs:
        held,mode = role.split('_')
        first, = [k for k,v in HELD.items() if v==held]
        selected = majority.voting([models[k,mode] for k in (first,first+'_r1',first+'_r2')],2)
        base = stages[role].density107
        pred = transfer.assemble(base,selected)
        pred.rename('majority').to_csv(DEST/f'{role}_predictions.csv')
        scores.extend(stats_for(role,base,pred,selected,edits))
    result = pd.DataFrame(scores)
    result.to_csv(DEST/'evaluation.csv',index=False)
    pd.DataFrame(edits).to_csv(DEST/'changed_pairs.csv',index=False)
    pd.DataFrame(giant_log).to_csv(DEST/'large_group.csv',index=False)
    all_scores = result[result.scope.eq('all')].set_index('panel').delta
    mode_means = all_scores.groupby(all_scores.index.str.split('_').str[-1]).mean()
    ok = all_scores.gt(0).sum()>=4 and all_scores.min()>=-.005 and mode_means.gt(0).all()
    (DEST/'decision.json').write_text(json.dumps(dict(eligible_for_queue=bool(ok),improved=int(all_scores.gt(0).sum())),indent=2)+'\n')
    print(result.to_string(index=False),flush=True)


if __name__=='__main__':
    (DEST/'arbitration').mkdir(exist_ok=True)
    main()
