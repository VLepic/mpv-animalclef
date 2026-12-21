"""Audit whether registered scenery or presentation style explains false lynx matches."""
import json

import joblib
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score, average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiments import lynx_markov_flow as flow
from experiments import lynx_masked_partition as masked
from experiments.graphs import META, OUT
from experiments.lynx_camera_background import DEST, matrices
from experiments.pattern_clusters import audit
from experiments.salamander_full_parent import disagreements

MIX = OUT/'164_lynx_mixed_neighbours'
PENALTIES = np.log([1,2,4,8,16])
MAIN = 'style_and_fur'


def subset(base,ids,data):
    idx=ids.get_indexer(base.index)
    assert idx.min()>=0
    a,b=np.triu_indices(len(base),1)
    return {k:x[idx[a],idx[b]].astype('f') for k,x in data.items()}


def ranks(values,ranges):
    normalized={}
    for name,x in values.items():
        low,high=ranges[name]
        if low is None or high-low<1e-5:
            normalized[name]=np.zeros(len(x),'f')
        else:
            normalized[name]=np.nan_to_num(((x-low)/(high-low)).clip(0,1),nan=0.)
    return normalized


def risks(values,limits):
    v=ranks(values,limits)
    measured=np.isfinite(values['fur'])
    weak=(1.-v['fur'])*measured
    registered=np.minimum(v['aligned'],v['advantage'])
    style=np.minimum(v['tone'],v['shape'])
    return {'scene_and_fur':registered*weak,'scene':registered,'outside_color':v['color']*weak,
            MAIN:style*weak,'style':style,'tone_and_fur':v['tone']*weak,'tone':v['tone'],'weak_fur':weak,
            'style_strong_fur':style*v['fur']*measured},v['fur']


def original(base,ids,vectors,models,ablated=None):
    f,valid=masked.make_pairs(base,ids,vectors)
    p=models['whole'].predict_proba(f[masked.columns('whole')])[:,1]
    core=f.loc[valid,masked.columns('adapted')]
    p[valid]=models['adapted'].predict_proba(core)[:,1]
    if ablated is None:
        return p,core,valid
    ab=p.copy()
    ab[valid]=ablated.predict_proba(core[ablated.feature_names_in_])[:,1]
    return p,ab


def fit(train,ids,arr,bank,models):
    vals=subset(train,ids,arr)
    p,core,valid=original(train,ids,bank,models)
    a,b=np.triu_indices(len(train),1)
    truth=META.identity.loc[train.index].to_numpy()
    y=truth[a]==truth[b]
    limits={}; rows=[]
    for name,x in vals.items():
        keep=~y & np.isfinite(x)
        if name=='color':
            keep &= valid
        quantiles=(.75,.99) if name=='fur' else (.90,.99)
        bounds=[float(z) for z in np.quantile(x[keep],quantiles)] if keep.any() else [None,None]
        limits[name]=bounds
        rows.append(dict(feature=name,eligible_different=keep.sum(),lower_quantile=quantiles[0],upper_quantile=quantiles[1],
                         lower=bounds[0],upper=bounds[1]))
    pd.DataFrame(rows).to_csv(DEST/'training_quantiles.csv',index=False)
    r,_=risks(vals,limits)
    logodds=logit(p.clip(1e-12,1-1e-12))
    x=np.stack([r[MAIN],r['style_strong_fur']],axis=1).astype(float)
    def objective(beta):
        logp=logodds+x@beta
        loss=(np.logaddexp(0,logp)-y*logp).sum()+.5*(beta@beta)
        gradient=x.T@(expit(logp)-y)+beta
        return float(loss),gradient
    opt=minimize(objective,np.zeros(2),jac=True,bounds=[(-4,4)]*2,method='L-BFGS-B')
    assert opt.success
    columns=[k for k in masked.columns('adapted') if not k.startswith('scene')]
    ctrl=make_pipeline(StandardScaler(),LogisticRegression(C=.3,max_iter=400)).fit(core[columns],y[valid])
    return limits,opt.x,ctrl


def cluster(logodds):
    return fcluster(linkage(1-expit(logodds),method='average'),.7,criterion='distance')


def calibrate(frames,ids,arr,bank,models,limits):
    records=[]
    for panel,(base,prior) in frames.items():
        if not panel.startswith('cal'):
            continue
        p,_,_=original(base,ids,bank,models)
        z=logit(p.clip(1e-12,1-1e-12)); y=META.identity.loc[base.index].to_numpy()
        if disagreements(cluster(z),prior.to_numpy()):
            raise ValueError(f'Could not replay 135 on {panel}')
        risk,_=risks(subset(base,ids,arr),limits)
        capped=flow.capped_samples(y)
        baseline=adjusted_rand_score(y,prior)
        raw=np.mean([adjusted_rand_score(y[ix],prior.to_numpy()[ix]) for ix in capped])
        for method in ('scene_and_fur',MAIN):
            for penalty in PENALTIES:
                proposed=cluster(z-penalty*risk[method])
                gain=adjusted_rand_score(y,proposed)-baseline
                capped_gain=np.mean([adjusted_rand_score(y[ix],proposed[ix]) for ix in capped])-raw
                records.append(dict(panel=panel,method=method,penalty=float(penalty),delta=gain,capped_delta=capped_gain))
    df=pd.DataFrame(records)
    df.to_csv(DEST/'calibration.csv',index=False)
    avg=df.groupby(['method','penalty'],as_index=False)[['delta','capped_delta']].mean()
    avg['criterion']=avg[['delta','capped_delta']].min(axis=1)
    avg=avg.sort_values(['criterion','penalty'],ascending=[False,True])
    avg.to_csv(DEST/'calibration_settings.csv',index=False)
    return avg.drop_duplicates('method').set_index('method').penalty.to_dict()


def error_rates(panel,cohort,known,y,p,group_link,features,limits):
    a,b=np.triu_indices(len(y),1)
    r,fur=risks(features,limits)
    common=known[a]&known[b]&np.isfinite(features['fur'])&(fur<.5)&(p>=.30)
    truth=y[a]==y[b]
    # Match the context-positive score and parent-group composition within this cohort.
    strata=2*np.minimum((20*p).astype(int),19)+group_link.astype(int)
    out=[]
    for signal,x in [('registered_background',r['scene']),('tone_and_silhouette',r['style']),('tone',r['tone'])]:
        can_measure=np.isfinite(features['advantage']) if signal=='registered_background' else np.isfinite(features['tone'])
        high=common&can_measure&(x>=.5)
        low=common&can_measure&(x<.5)
        h=np.bincount(strata[high],minlength=40)
        l=np.bincount(strata[low],minlength=40)
        hs=np.bincount(strata[high & ~truth],minlength=40)
        ls=np.bincount(strata[low & ~truth],minlength=40)
        supported=(h>0)&(l>0)
        n=int(h[supported].sum())
        out.append(dict(panel=panel,cohort=cohort,signal=signal,high=int(high.sum()),high_false=int((high & ~truth).sum()),
                        low=int(low.sum()),matched_high=n,matched_false_fraction=hs[supported].sum()/n if n else np.nan,
                        control_false_fraction=(h[supported]@(ls[supported]/l[supported]))/n if n else np.nan))
    return out


def evaluate(frames,ids,arr,bank,models,limits,beta,ctrl,rules):
    stats=[]; matches=[]; coverage=[]; reproduction=[]; omit=[]
    gallery=set(META.loc[META.dataset.eq('LynxID2025') & META.role.eq('gallery'),'identity'].dropna())
    for name,(base,prior) in frames.items():
        if name.startswith('cal'):
            continue
        prior=prior.to_numpy()
        p,ab=original(base,ids,bank,models,ctrl)
        z=logit(p.clip(1e-12,1-1e-12))
        features=subset(base,ids,arr)
        r,fur=risks(features,limits)
        y=META.identity.loc[base.index]
        known=y.notna().to_numpy()
        a,b=np.triu_indices(len(base),1)
        group=base.to_numpy()
        group_link=group[a]==group[b]
        coverage.append(dict(panel=name,photos=len(base),pairs=len(a),original_registered=np.isfinite(features['advantage']).sum(),
                             positive_scene=(r['scene']>0).sum(),tone_and_shape=np.isfinite(features['tone']).sum(),
                             comparable_fur=np.isfinite(features['fur']).sum(),strong_style_weak_fur=np.count_nonzero(r[MAIN]),
                             extreme_style=(r['style']>=.5).sum()))
        q=y.to_numpy()
        cohorts={'all':known,'outside_gallery':known&~y.isin(gallery).to_numpy()}
        for cohort,mask in cohorts.items():
            if mask.sum()>1:
                matches.extend(error_rates(name,cohort,mask,q,p,group_link,features,limits))
        methods={'original':z,'background_calibrated':z-rules['scene_and_fur']*r['scene_and_fur'],
                 MAIN:z-rules[MAIN]*r[MAIN],'style_fur_x4':z-np.log(4)*r[MAIN],
                 'scene_fur_x4':z-np.log(4)*r['scene_and_fur'],'scene_x4':z-np.log(4)*r['scene'],
                 'outside_color_x4':z-np.log(4)*r['outside_color'],'style_x4':z-np.log(4)*r['style'],
                 'tone_fur_x4':z-np.log(4)*r['tone_and_fur'],'tone_x4':z-np.log(4)*r['tone'],
                 'weak_fur_x4':z-np.log(4)*r['weak_fur'],
                 'learned':z+beta[0]*r[MAIN]+beta[1]*r['style_strong_fur'],'without_crop_scene':logit(ab.clip(1e-12,1-1e-12))}
        output=pd.DataFrame({'parent84':base,'parent135':prior},index=base.index)
        for method,score in methods.items():
            pred=cluster(score)
            if method=='original':
                diff=disagreements(pred,prior)
                assert diff==0,(name,diff)
                reproduction.append(dict(panel=name,pairs=len(a),differences=diff))
            output[method]=pred
            total=audit(prior,pred,None)
            for cohort,mask in cohorts.items():
                if not mask.sum() and cohort!='all':
                    continue
                m=np.flatnonzero(mask)
                row=dict(panel=name,cohort=cohort,method=method,known=len(m),all_added=total['added'],all_removed=total['removed'])
                if len(m)>1:
                    known_y=q[m]
                    baseline=adjusted_rand_score(known_y,prior[m])
                    info=audit(prior[m],pred[m],known_y)
                    pair=mask[a]&mask[b]
                    row.update(**info,delta=info['ari']-baseline,macro_delta=(info['ari']-baseline)/4,
                               delta84=info['ari']-adjusted_rand_score(known_y,group[m]),
                               ap=average_precision_score(q[a[pair]]==q[b[pair]],score[pair]))
                    if method in (MAIN,'tone_fur_x4'):
                        for animal in np.unique(known_y):
                            subset_ix=m[known_y!=animal]
                            gain=adjusted_rand_score(q[subset_ix],pred[subset_ix])-adjusted_rand_score(q[subset_ix],prior[subset_ix])
                            omit.append(dict(panel=name,cohort=cohort,method=method,animal=animal,delta=gain))
                stats.append(row)
        output.to_csv(DEST/f'{name}_predictions.csv')
        print(name,'finished',flush=True)
    stats=pd.DataFrame(stats); stats.to_csv(DEST/'evaluation.csv',index=False)
    pd.DataFrame(matches).to_csv(DEST/'matched_error.csv',index=False)
    pd.DataFrame(reproduction).to_csv(DEST/'reproduction.csv',index=False)
    pd.DataFrame(coverage).to_csv(DEST/'pair_coverage.csv',index=False)
    pd.DataFrame(omit).to_csv(DEST/'leave_one_out.csv',index=False)
    ds=stats.query("cohort=='all' and method==@MAIN").set_index('panel')
    mixes=[f'panel_{l}_mix{i}' for l in ('a','b') for i in range(2)]
    valid=bool(ds.loc[['mixed','full_capped','unseen'],'delta'].gt(0).all() and ds.loc[mixes,'delta'].ge(0).all())
    (DEST/'decision.json').write_text(json.dumps(dict(qualified_locally=valid,held_rule=MAIN,preferred_strength=rules[MAIN]),indent=2)+'\n')


def main():
    ids,arr=matrices()
    with np.load(masked.DEST/'vectors.npz') as data:
        assert np.array_equal(data['ids'],ids)
        bank={k:data[k] for k in data if k!='ids'}
    models=joblib.load(masked.DEST/'pair_models.joblib')
    train=masked.parents()['train']
    frames=flow.panels()
    for g in ('a','b'):
        for i in range(2):
            name=f'panel_{g}_mix{i}'
            d=pd.read_csv(MIX/f'{name}_predictions.csv').set_index('image_id')
            frames[name]=(d.parent84,d.parent135)
    train_names=set(META.identity.loc[train.index])
    cal_names=set(META.identity.loc[frames['cal'][0].index])
    assert train_names.isdisjoint(cal_names)
    held_names=train_names|cal_names
    roles=[('train',train)]
    for name,(base,_) in frames.items():
        labels=set(META.identity.loc[base.index].dropna())
        if not name.startswith('cal'):
            assert held_names.isdisjoint(labels),name
        roles.append((name,base))
    pd.concat([META.loc[b.index,['identity','orientation']].assign(panel=name) for name,b in roles]).to_csv(DEST/'photo_roles.csv.gz')
    limits,beta,ctrl=fit(train,ids,arr,bank,models)
    rules=calibrate(frames,ids,arr,bank,models,limits)
    (DEST/'rules.json').write_text(json.dumps(dict(penalty=rules,weak_fur_coefficient=float(beta[0]),
                                                 strong_fur_coefficient=float(beta[1])),indent=2)+'\n')
    evaluate(frames,ids,arr,bank,models,limits,beta,ctrl,rules)


if __name__=='__main__':
    main()
