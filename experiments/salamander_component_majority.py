"""Measure identical component proposals selected by any two of three calibrations."""
from collections import Counter
import json

import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from experiments import salamander_component_selection as study
from experiments import salamander_consensus_transfer as transfer
from experiments.graphs import META,OUT
from experiments.salamander_consensus_predictions import HELD

DEST = OUT/'146_salamander_majority'


def voting(models, votes):
    ballots = Counter(d for model in models for d in model)
    selected, used = {},set()
    for model in models:
        for digest,sub in model.items():
            if ballots[digest]>=votes and digest not in selected:
                assert used.isdisjoint(sub.index)
                selected[digest] = sub
                used.update(sub.index)
    return selected


def review(panel,frame,selected,method):
    before = frame.before
    known = panel!='test'
    pred = transfer.assemble(before,selected)
    scopes = {'all':before.index}
    if known:
        scopes['outside_gallery'] = before.index[~META.known_in_gallery.loc[before.index]]
    scores = []
    for scope,idx in scopes.items():
        scores.append(dict(panel=panel,scope=scope,method=method,components=len(selected),images=len(idx),
                           **study.stats(frame,pred,idx,known)))
    leave, edits = [],[]
    for digest,sub in selected.items():
        ix = sub.index
        a,b = np.triu_indices(len(ix),1)
        old,new = before.loc[ix].to_numpy(),sub.to_numpy()
        left,right = old[a]==old[b], new[a]==new[b]
        for x,y,added in zip(ix[a[left!=right]],ix[b[left!=right]],right[left!=right],strict=True):
            entry = dict(panel=panel,method=method,component=digest,a=min(x,y),b=max(x,y),added=added)
            if known:
                entry['same'] = META.at[x,'identity']==META.at[y,'identity']
            edits.append(entry)
        if known:
            smaller = pred.copy()
            smaller.loc[ix] = 'parent_'+before.loc[ix].astype(str)
            for scope,q in scopes.items():
                y = META.identity.loc[q]
                delta = adjusted_rand_score(y,smaller.loc[q])-adjusted_rand_score(y,before.loc[q])
                leave.append(dict(panel=panel,method=method,scope=scope,excluded=digest,delta=delta))
    return pred,scores,leave,edits


def main():
    cv2.setNumThreads(1)
    cv2.setRNGSeed(49)
    old = study.parts()
    new = {}
    design,_ = transfer.designs()
    for fold in design:
        for role in ('cal','eval'):
            new[fold,role] = pd.read_csv(transfer.DEST/f'{fold}_{role}.csv').set_index('image_id')
    extra_cache = [p for p in (study.DEST/'registration.csv',transfer.DEST/'registration.csv') if p.exists()]
    models = {}
    for frames,bank,original in [(old,study.MODELS/'adapted.npz',True),(new,transfer.DEST/'adapted.npz',False)]:
        evidence, members = study.extract(frames,embeddings_path=bank,destination=DEST,additional_cache=extra_cache)
        result,_,_ = transfer.assess(frames,evidence,members,original)
        models.update(result)
        if original:
            election,_,_ = transfer.assess(frames,evidence,members,False,role='test')
    scores,leave,edits = [],[],[]
    for name,panel in [*HELD.items(),('test','test')]:
        if name=='test':
            frame = old['original','test']
            ballots = list(election.values())
        else:
            frame = old[name,'eval']
            ballots = [models[k] for k in (name,name+'_r1',name+'_r2')]
        parts = frame[['before']].copy()
        for votes,method in [(3,'unanimous'),(2,'majority')]:
            selected = voting(ballots,votes)
            pred,stats,loo,changes = review(panel,frame,selected,method)
            scores.extend(stats)
            leave.extend(loo)
            edits.extend(changes)
            parts[method] = pred
        ref = (pd.read_csv(study.DEST/'competition_consensus.csv').set_index('image_id').cluster if panel=='test'
               else pd.read_csv(transfer.DEST/f'{panel}_consensus.csv').set_index('image_id').consensus)
        assert adjusted_rand_score(ref.loc[parts.index],parts.unanimous)==1.
        parts.to_csv(DEST/f'{panel}_predictions.csv')
    result = pd.DataFrame(scores)
    result.to_csv(DEST/'evaluation.csv',index=False)
    sens = pd.DataFrame(leave)
    sens.to_csv(DEST/'leave_one_out.csv',index=False)
    pd.DataFrame(edits).to_csv(DEST/'changed_pairs.csv',index=False)
    held = result[result.method.eq('majority')&result.panel.ne('test')]
    ok = held[held.scope.eq('all')].delta.gt(0).all() and held[held.scope.eq('outside_gallery')].delta.ge(0).all()
    ok = bool(ok and sens[sens.method.eq('majority')].delta.ge(-1e-10).all())
    (DEST/'decision.json').write_text(json.dumps(dict(passes_existing_panels=ok,needs_mixed_panel_check=True),indent=2)+'\n')
    print(result.to_string(index=False),flush=True)


if __name__=='__main__':
    main()
