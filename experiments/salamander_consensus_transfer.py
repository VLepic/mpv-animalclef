"""Measure exact agreement of three independently trained partitions per held panel."""
from hashlib import sha256
import json

import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from experiments import salamander_component_selection as study
from experiments.graphs import META
from experiments.salamander_consensus_predictions import HELD
from experiments.salamander_consensus_training import DEST,designs


def assess(frames, evidence, members, original, role='eval'):
    results, logs, rules = {},[],[]
    for fold in sorted({k[0] for k in frames}):
        cal = evidence[fold,'cal']
        cal = cal[cal.allowed]
        cut = None
        if cal.component.nunique()>=4 and cal.truth.nunique()==2:
            cut, tables = study.calibrate(cal,'visual')
            tables['fold'] = fold
            logs.append(tables)
        key = fold,role
        e = evidence[key]
        frame = frames[key]
        take = set()
        if cut is not None and len(e):
            scored = study.score_pairs(cal,e,'visual')
            take = study.accepted(scored,cut)
        pred = study.apply(frame,members[key],take)
        results[fold] = {}
        for c in take:
            idx = members[key][c]
            sub = pred.loc[idx]
            groups = sorted(tuple(sorted(v)) for v in sub.groupby(sub).groups.values())
            digest = sha256(repr(groups).encode()).hexdigest()
            results[fold][digest] = sub
        metrics = study.stats(frame,pred,frame.index,role!='test')
        rules.append(dict(fold=fold,cut=cut,components=len(take),**metrics))
        if original:
            prior = pd.read_csv(study.DEST/'components.csv.gz')
            ck = prior[(prior.fold==fold)&prior.role.eq('eval')&prior.variant.eq('visual')&prior.accepted]
            assert set(ck.component)==take
            old = pd.read_csv(study.DEST/'evaluation.csv')
            ref = old[(old.fold==fold)&old.role.eq('eval')&old.variant.eq('visual')&old.scope.eq('all')].iloc[0]
            assert np.isclose(metrics['ari'],ref.ari) and int(ref.added)==metrics['added'] and int(ref.removed)==metrics['removed']
    return results,logs,rules


def assemble(base,accepted):
    pred = 'parent_'+base.astype(str)
    for digest,sub in accepted.items():
        labels = pd.factorize(sub)[0].astype(str)
        pred.loc[sub.index] = [f'{digest}_{v}' for v in labels]
    return pred


def main():
    cv2.setNumThreads(1)
    cv2.setRNGSeed(49)
    old = {key:f for key,f in study.parts().items() if key[1]!='test'}
    extra = {}
    design,_ = designs()
    for fold in design:
        for role in ('cal','eval'):
            extra[fold,role] = pd.read_csv(DEST/f'{fold}_{role}.csv').set_index('image_id')
    all_models, checks, rules = {},[],[]
    for frames,bank,original in [(old,study.MODELS/'adapted.npz',True),(extra,DEST/'adapted.npz',False)]:
        previous = [study.DEST/'registration.csv'] if (study.DEST/'registration.csv').exists() else []
        evidence, members = study.extract(frames,embeddings_path=bank,destination=DEST,additional_cache=previous)
        result,logs,tables = assess(frames,evidence,members,original)
        all_models.update(result)
        checks.extend(logs)
        rules.extend(tables)
    pd.concat(checks,ignore_index=True).to_csv(DEST/'arbitration_calibration.csv',index=False)
    pd.DataFrame(rules).to_csv(DEST/'individual_models.csv',index=False)
    overall,sensitivity,records,links = [],[],[],[]
    for first,panel in HELD.items():
        folds = [first,first+'_r1',first+'_r2']
        common = set.intersection(*(set(all_models[k]) for k in folds))
        accepted = {d:all_models[first][d] for d in common}
        frame = old[first,'eval']
        before = frame.before
        pred = assemble(before,accepted)
        pd.DataFrame(dict(before=before,consensus=pred)).to_csv(DEST/f'{panel}_consensus.csv')
        scopes = {'all':before.index,'outside_gallery':before.index[~META.known_in_gallery.loc[before.index]]}
        for scope,idx in scopes.items():
            overall.append(dict(panel=panel,scope=scope,images=len(idx),components=len(common),
                                **study.stats(frame,pred,idx,True)))
        for d,sub in accepted.items():
            idx = sub.index
            labels = sub.to_numpy()
            old_labels = before.loc[idx].to_numpy()
            u,v = np.triu_indices(len(idx),1)
            y = META.identity.loc[idx].to_numpy()
            change = (labels[u]==labels[v])^(old_labels[u]==old_labels[v])
            for i,j in zip(u[change],v[change],strict=True):
                links.append(dict(panel=panel,a=min(idx[i],idx[j]),b=max(idx[i],idx[j]),
                                  added=labels[i]==labels[j],same=y[i]==y[j]))
            records.append(dict(panel=panel,signature=d,photos=len(idx),pairs=int(change.sum())))
            remaining = pred.copy()
            remaining.loc[idx] = 'parent_'+before.loc[idx].astype(str)
            for scope,q in scopes.items():
                delta = (adjusted_rand_score(META.identity.loc[q],remaining.loc[q])
                         -adjusted_rand_score(META.identity.loc[q],before.loc[q]))
                sensitivity.append(dict(panel=panel,scope=scope,excluded=d,delta=delta))
    scores = pd.DataFrame(overall)
    scores.to_csv(DEST/'evaluation.csv',index=False)
    sens = pd.DataFrame(sensitivity,columns=['panel','scope','excluded','delta'])
    sens.to_csv(DEST/'leave_one_out.csv',index=False)
    pd.DataFrame(records,columns=['panel','signature','photos','pairs']).to_csv(DEST/'confirmed_components.csv',index=False)
    pd.DataFrame(links,columns=['panel','a','b','added','same']).to_csv(DEST/'changed_pairs.csv',index=False)
    ok = (scores[scores.scope.eq('all')].delta.gt(0).all() and scores[scores.scope.eq('outside_gallery')].delta.ge(0).all()
          and len(sens)>0 and sens.delta.ge(-1e-10).all())
    decision = dict(validated_for_queue=bool(ok),active_panels=int(scores[scores.scope.eq('all')].components.gt(0).sum()))
    (DEST/'decision.json').write_text(json.dumps(decision,indent=2)+'\n')
    print(scores.to_string(index=False),decision,flush=True)


if __name__=='__main__':
    main()
