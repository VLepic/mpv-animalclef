"""Fit flank-aware open-set gallery votes and measure edits to existing clusters."""
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, normalize

from experiments import graphs
from experiments.lynx_flank_tokens import DEST
from experiments.pattern_clusters import audit
from experiments.reference_gallery import hidden_labels

SINGLE = ['m1','l1','m1_gap','l1_gap']
MULTI = [*SINGLE,'m2','l2','m2_gap','l2_gap','count']
LOCAL = [*MULTI,'fur1','fur2','fur_gap','fur2_gap','wins','second_wins']
METHODS = {'single':SINGLE,'multi':MULTI,'fur':LOCAL}


def rivals(values):
    """Best competing column for every candidate."""
    at = values.argmax(axis=1)
    last = np.partition(values,-2,axis=1)[:,-2:]
    out = np.broadcast_to(last[:,-1,None],values.shape).copy()
    out[np.arange(len(values)),at] = last[:,0]
    return out


class Banks:
    def __init__(self):
        self.meta = graphs.META[graphs.META.dataset.eq(graphs.NAMES['lynx'])]
        self.tokens = {}
        self.global_sim = []
        for side in ('left','right'):
            positions = pd.read_csv(DEST/f'{side}_tokens.csv').set_index('image_id')
            self.tokens[side] = (positions, np.load(DEST/f'{side}_matches.npy',mmap_mode='r'))
        for path,name in [(graphs.OUT/'62_reference_gallery/lynx/miew.npz','vectors'),
                          (graphs.OUT/'60_species_lora/lynx/vectors.npz','adapted')]:
            with np.load(path) as data:
                pos = pd.Index(data['image_id']).get_indexer(self.meta.index)
                assert (pos>=0).all()
                v = normalize(data[name][pos])
                self.global_sim.append(v@v.T)

    def side(self,side,query,refs,labels):
        positions,texture = self.tokens[side]
        q = query.intersection(positions.index,sort=False)
        r = refs.intersection(positions.index,sort=False)
        if not len(q) or labels.loc[r].nunique()<2:
            return None
        by_name = labels.loc[r].groupby(labels.loc[r],sort=True).indices
        names = np.array(list(by_name),dtype=object)
        left,right = self.meta.index.get_indexer(q),self.meta.index.get_indexer(r)
        m,l = [x[np.ix_(left,right)] for x in self.global_sim]
        arrays = {n:np.full((len(q),len(names)),-1.,np.float32) for n in MULTI+LOCAL[len(MULTI):]}
        chosen = np.full((len(q),len(names),8),-1,dtype=np.int32)
        for col,loc in enumerate(by_name.values()):
            n = min(len(loc),8)
            for key,bank in [('m',m),('l',l)]:
                values = np.sort(bank[:,loc],axis=1)
                arrays[key+'1'][:,col] = values[:,-1]
                if len(loc)>1:
                    arrays[key+'2'][:,col] = values[:,-2]
            arrays['count'][:,col] = np.log1p(n)
            order = np.argsort(-(m[:,loc]+l[:,loc]),axis=1,kind='stable')[:,:n]
            chosen[:,col,:n] = np.asarray(loc)[order]
        for key in ('m','l'):
            alt = rivals(arrays[key+'1'])
            for k in ('1','2'):
                arrays[key+k+'_gap'] = arrays[key+k]-alt
        qloc = positions.loc[q]
        refpos = positions.index.get_indexer(r)
        enough = (positions.end-positions.start).to_numpy()>=8
        valid_support = np.zeros((len(q),len(names)),dtype=np.int16)
        for i,(start,end) in enumerate(qloc.itertuples(index=False,name=None)):
            if end-start<8:
                continue
            safe = refpos[chosen[i].clip(0)]
            good = (chosen[i]>=0)&enough[safe]
            obs = (texture[start:end,safe.ravel()].reshape(end-start,len(names),8).astype('f')/127.5)-1
            obs = np.where(good[None,:,:],obs,-1.)
            high = np.partition(obs,-2,axis=2)[:,:,-2:]
            one,two = high[:,:,1], high[:,:,0]
            alt = rivals(one)
            k = min(12,end-start)
            for name,signal in [('fur1',one),('fur2',two),('fur_gap',one-alt),('fur2_gap',two-alt)]:
                arrays[name][i] = np.partition(signal,-k,axis=0)[-k:].mean(axis=0)
            arrays['wins'][i] = (one>alt).mean(axis=0)
            arrays['second_wins'][i] = (two>alt).mean(axis=0)
            valid_support[i] = good.sum(axis=1)
        frame = pd.DataFrame({key:v.ravel() for key,v in arrays.items()})
        frame['query'] = np.repeat(q.to_numpy(),len(names))
        frame['candidate'] = np.tile(names,len(q))
        frame['refs'] = np.tile([len(g) for g in by_name.values()],len(q))
        frame['local_refs'] = valid_support.ravel()
        return frame

    def features(self,query,refs,labels):
        assert query.intersection(refs).empty and labels.loc[refs].notna().all()
        result = pd.concat([self.side(s,query,refs,labels) for s in self.tokens],ignore_index=True)
        result['truth'] = result['query'].map(self.meta.identity)
        known = result.candidate.eq(result.truth).groupby(result['query']).any()
        result['present'] = result['query'].map(known)
        return result


def splits(banks):
    m = banks.meta
    table = pd.read_csv(graphs.ROOT/'experiments/lynx_pair_verifier/split.csv')
    identities = {s:set(v.identity) for s,v in table.groupby('partition')}
    parents = {s:pd.read_csv(graphs.OUT/'64_lynx_patch_geometry'/f'{s}_geometry.csv',dtype={'base':str})
               .set_index('image_id').base for s in ('holdout','extra','test')}
    identities['extra'] = set(m.loc[parents['extra'].index].identity)
    for role,labels in identities.items():
        assert all(labels.isdisjoint(v) for k,v in identities.items() if k!=role)
    return {s:m.index[m.identity.isin(identities[s])] for s in ('train','cal')}, parents


def episodes(banks, role, pop, distractors):
    m = banks.meta
    frames = []
    for seed in range(4):
        rng = np.random.default_rng((8300 if role=='train' else 8400)+seed)
        queries = []
        for _,photos in m.loc[pop].groupby('identity'):
            queries.extend(rng.choice(photos.index,max(1,round(.38*len(photos))),replace=False))
        query = pd.Index(queries)
        refs = pop.difference(query).union(distractors)
        for case in range(3):
            hide = [] if case==0 else hidden_labels(m.loc[query].identity,830+seed,case==2)
            active = refs[~m.loc[refs].identity.isin(hide)]
            frame = banks.features(query,active,m.identity)
            frames.append(frame.assign(episode=3*seed+case))
    return pd.concat(frames,ignore_index=True)


def best(frame,model,method):
    ranked = frame.assign(score=model.predict_proba(frame[METHODS[method]])[:,1])
    index = ranked.groupby(['episode','query'],sort=False).score.idxmax()
    top = ranked.loc[index].copy()
    support = np.ones(len(top),dtype=bool)
    if method!='single':
        support = top.refs.ge(2).to_numpy()
    if method=='fur':
        support = support & top.local_refs.ge(2).to_numpy()
    return top.assign(support=support)


def tune(fit,cal):
    chosen,all_votes,summary = {},[],[]
    correct = fit.candidate.eq(fit.truth)
    # Equal weight per query identity, then balance impostors and true candidates.
    weight = 1/fit.groupby('truth').truth.transform('size').to_numpy()
    weight = weight/np.where(correct,weight[correct].sum(),weight[~correct].sum())
    weight *= len(weight)/weight.sum()
    for name,cols in METHODS.items():
        model = make_pipeline(StandardScaler(),LogisticRegression(C=.25,max_iter=400))
        model.fit(fit[cols],correct,logisticregression__sample_weight=weight)
        v = best(cal,model,name).sort_values('score',ascending=False)
        valid = v[v.support]
        right = valid.truth.eq(valid.candidate)
        n = np.arange(1,len(valid)+1)
        photographs = (~valid['query'].where(right).duplicated()&right).cumsum()
        animals = (~valid.truth.where(right).duplicated()&right).cumsum()
        ok = ((right.cumsum()>=.98*n) & ((~valid.present).cumsum()<=.01*(~v.present).sum()) &
              (photographs>=10)&(animals>=4)&~valid.score.duplicated(keep='last'))
        cut = float(valid.score[ok].min()) if ok.any() else 1.01
        chosen[name]=(model,cut)
        all_votes.append(v.assign(method=name,accepted=v.support&v.score.ge(cut)))
        summary.append(dict(method=name,cut=cut,fit_rows=len(fit),cal_votes=len(v),accepted=int((valid.score>=cut).sum())))
    pd.concat(all_votes).to_csv(DEST/'calibration_votes.csv',index=False)
    pd.DataFrame(summary).to_csv(DEST/'thresholds.csv',index=False)
    joblib.dump(chosen,DEST/'calibrated_models.joblib')
    return chosen


def labelled_merge(base, ballots):
    accepted = ballots[ballots.accepted].set_index('query').candidate.reindex(base.index)
    result = base.copy()
    supports = {}
    for g,ids in base.groupby(base,sort=False).groups.items():
        names = accepted.loc[ids].dropna()
        if len(names)*2>=len(ids) and names.nunique()==1:
            supports.setdefault(names.iloc[0],[]).append(g)
    for values in supports.values():
        if len(values)>1:
            result.loc[base.isin(values[1:])] = values[0]
    return result


def measure(meta,base,pred,role,scenario,mode,records,groups):
    test = role=='test'
    y = None if test else meta.loc[base.index].identity.to_numpy()
    out = audit(base.to_numpy(),pred.to_numpy(),y)
    assert out['removed']==0
    if not test:
        out['base_ari']=adjusted_rand_score(y,base)
        out['delta']=out['ari']-out['base_ari']
    for g,ids in pred.groupby(pred).groups.items():
        previous = base.loc[ids]
        if previous.nunique()<=1:
            continue
        block = audit(previous.to_numpy(),pred.loc[ids].to_numpy(),None if test else meta.loc[ids].identity.to_numpy())
        groups.append(dict(role=role,scenario=scenario,method=mode,target=g,images=len(ids),
                           sizes=','.join(map(str,previous.value_counts())),**block))
    records.append(dict(role=role,scenario=scenario,method=mode,**out))


def retrieval_quality(votes):
    results=[]
    for (role,scenario,method),frame in votes.groupby(['role','scenario','method']):
        if scenario=='anonymous':
            continue
        top=frame[frame.support].nlargest(int(np.ceil(.10*len(frame))),'score')
        kept=frame[frame.accepted]
        known=role!='test'
        results.append(dict(role=role,scenario=scenario,method=method,queries=len(frame),
                            present=int(frame.present.eq(True).sum()) if known else None,
                            top_count=len(top),top_correct=int(top.truth.eq(top.candidate).sum()) if known else None,
                            accepted=len(kept),accepted_correct=int(kept.truth.eq(kept.candidate).sum()) if known else None))
    return pd.DataFrame(results)


def main():
    banks = Banks()
    m = banks.meta
    selections,parents=splits(banks)
    fit = episodes(banks,'train',selections['train'],pd.Index([],dtype=int))
    cal = episodes(banks,'cal',selections['cal'],selections['train'])
    models=tune(fit,cal)
    train=m.index[m.split.eq('train')]
    reserved=parents['holdout'].index.union(parents['extra'].index)
    records,groups,votes=[],[],[]
    for role,base in parents.items():
        refs=train if role=='test' else train.difference(reserved)
        scenarios={'known':[]}
        if role!='test':
            truth=m.loc[base.index].identity
            labels=set(truth)
            scenarios.update(mixed0=hidden_labels(truth,831),mixed1=hidden_labels(truth,831,True),unknown=list(labels))
        predictions=pd.DataFrame({'base':base})
        for scenario,hide in [*scenarios.items(),('anonymous',[])]:
            subset=refs[~m.loc[refs].identity.isin(hide)]
            if scenario=='anonymous':
                singleton=base.map(base.value_counts()).eq(1)
                frame=banks.features(base.index[singleton],base.index[~singleton],base)
                # In this scenario candidates are existing cluster names, not known identities.
                frame['present']=pd.NA
            else:
                frame=banks.features(base.index,subset,m.identity)
            frame['episode']=0
            for mode,(model,cut) in models.items():
                v=best(frame,model,mode)
                v['accepted']=v.support&v.score.ge(cut)
                votes.append(v.assign(role=role,scenario=scenario,method=mode))
                if scenario=='anonymous':
                    pred=base.copy()
                    accepted=v[v.accepted].set_index('query').candidate
                    pred.loc[accepted.index]=accepted
                else:
                    pred=labelled_merge(base,v)
                measure(m,base,pred,role,scenario,mode,records,groups)
                predictions[f'{scenario}_{mode}']=pred
        predictions.to_csv(DEST/f'{role}_predictions.csv')
    all_votes=pd.concat(votes)
    all_votes.to_csv(DEST/'votes.csv',index=False)
    retrieval_quality(all_votes).to_csv(DEST/'retrieval_quality.csv',index=False)
    pd.DataFrame(records).to_csv(DEST/'evaluation.csv',index=False)
    pd.DataFrame(groups).to_csv(DEST/'merges.csv',index=False)


if __name__=='__main__':
    main()
