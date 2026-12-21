"""Estimate per-photograph reliability for frozen masked and unmasked lynx scores."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.metrics import adjusted_rand_score, average_precision_score

from experiments import lynx_markov_flow as flow
from experiments import lynx_masked_partition as masked
from experiments.graphs import META, OUT, ROOT
from experiments.lynx_identity_weighted_pairs import MIX, weights
from experiments.pattern_clusters import audit
from experiments.salamander_full_parent import disagreements


DEST = OUT/'182_lynx_mask_quality_gate'
PHYSICAL = ['mask_pixels_log', 'crop_fraction', 'fill', 'edge_mass', 'crop_rim_mass', 'sam_confidence']
CONSISTENCY = ['body_crop_cosine', 'whole_crop_cosine', 'neighbour_overlap']
VARIANTS = {'constant': [], 'mask': PHYSICAL, 'agreement': CONSISTENCY, 'joint': PHYSICAL+CONSISTENCY}
CUTS = [.23, .26, .28, .30, .32, .34, .38]


def data():
    with np.load(masked.DEST/'vectors.npz') as raw:
        v = dict(raw)
    ids = pd.Index(v.pop('ids'), name='image_id')
    physical = json.loads((ROOT/'outputs/animal_sam_ablation/LynxID2025/segmentation_manifest.json').read_text())
    records = pd.DataFrame(json.loads((Path(physical['root'])/'records.json').read_text()))
    records.index = records.image_id.astype(int)
    records = records.loc[ids]
    valid = v['valid']
    assert np.array_equal(valid, records.status.eq('sam_mask'))
    box = np.stack(records.crop_box)
    w, h = records.width.to_numpy(), records.height.to_numpy()
    area = (box[:,2]-box[:,0])*(box[:,3]-box[:,1])
    with np.load(OUT/'133_lynx_regional_embeddings/mask_coverage.npz') as masks:
        assert np.array_equal(masks['ids'],ids)
        mass = np.clip(masks['coverage'],0,1)
    assert np.array_equal(mass.sum(axis=(1,2))>0, valid)
    edge = np.zeros(mass.shape,dtype=bool)
    edge[:,:,0] = (box[:,0]==0)[:,None]
    edge[:,0,:] |= (box[:,1]==0)[:,None]
    edge[:,:,-1] |= (box[:,2]==w)[:,None]
    edge[:,-1,:] |= (box[:,3]==h)[:,None]
    q = pd.DataFrame(index=ids)
    q['valid'] = valid
    q['mask_pixels_log'] = np.log1p(records.animal_fraction*w*h)
    q['crop_fraction'] = area/(w*h)
    q['fill'] = mass.mean(axis=(1,2))
    q['edge_mass'] = (edge*mass).sum(axis=(1,2))/np.maximum(mass.sum(axis=(1,2)),1e-10)
    outer = mass.sum(axis=(1,2))-mass[:,1:-1,1:-1].sum(axis=(1,2))
    q['crop_rim_mass'] = outer/np.maximum(mass.sum(axis=(1,2)),1e-10)
    q['sam_confidence'] = records.model_confidence
    q['body_crop_cosine'] = np.einsum('ij,ij->i',v['body'],v['crop'])
    q['whole_crop_cosine'] = np.einsum('ij,ij->i',v['whole'],v['crop'])
    train = masked.parents()['train']
    train = train[valid[ids.get_indexer(train.index)]]
    rng = np.random.default_rng(182)
    anchors = pd.Index(np.concatenate([
        rng.choice(part.index,min(len(part),8),replace=False)
        for _,part in META.loc[train.index].groupby('identity',sort=True)]))
    counter = ids.get_indexer(anchors)
    ranks = []
    for model in ('crop','adapted'):
        sim = v[model] @ v[model][counter].T
        sim[counter,np.arange(len(counter))] = -np.inf
        ranks.append(np.argsort(-sim,axis=1,kind='stable')[:,:8])
    q['neighbour_overlap'] = np.array([len(set(a)&set(b))/8 for a,b in zip(*ranks,strict=True)])
    q.loc[~valid,PHYSICAL+CONSISTENCY] = np.nan
    return ids, v, q, anchors


def inputs(base, ids, v, pair_models):
    frame, ok = masked.make_pairs(base,ids,v)
    whole = pair_models['whole'].decision_function(frame[masked.columns('whole')])
    logits = {}
    for branch in ['crop','adapted']:
        logits[branch] = whole.copy()
        logits[branch][ok] = pair_models[branch].decision_function(frame.loc[ok,masked.columns(branch)])
    a,b=np.triu_indices(len(base),1)
    return dict(a=a, b=b,
                valid=ok, crop=logits['crop'], adapted=logits['adapted'])


def design(photo, columns, center=None, scale=None):
    raw = photo[columns].fillna(0).to_numpy(dtype=float)
    if center is None:
        good=raw[photo.valid.to_numpy()]
        center=np.mean(good,axis=0)
        scale=np.maximum(np.std(good,axis=0),1e-5)
    x = np.clip((raw-center)/scale,-5,5)
    return np.column_stack((np.ones(len(photo)),x)),center,scale


def fit(photo, inp, y, keep, columns):
    trained=photo.iloc[np.flatnonzero(keep)]
    _,c,s=design(trained,columns)
    x,_,_=design(photo,columns,c,s)
    a,b=inp['a'],inp['b']
    use=inp['valid'] & keep[a] & keep[b]
    assert len(np.unique(y[keep]))>=2
    # The inclusion weights use the counts of training photographs for each identity.
    w,_=weights(y,a,b,use,20,True)
    w /= w.sum()
    i,j=a[use],b[use]
    target=(y[i]==y[j]).astype(float)
    weak=inp['crop'][use]
    change=inp['adapted'][use]-weak
    prior=np.zeros(x.shape[1])
    prior[0]=np.log(3.)
    penalty=np.full(len(prior),.015)
    penalty[0]=.001

    def objective(beta):
        trust=expit(x@beta)
        g=np.sqrt(trust[i]*trust[j])
        logits=weak+g*change
        residual=w*(expit(logits)-target)*change*g*.5
        mass=np.bincount(i,weights=residual,minlength=len(x))+np.bincount(j,weights=residual,minlength=len(x))
        loss=np.dot(w,np.logaddexp(0,logits)-target*logits)
        delta=beta-prior
        return float(loss+.5*np.dot(penalty*delta,delta)), x.T@(mass*(1-trust))+penalty*delta

    result=minimize(objective,prior,jac=True,method='L-BFGS-B',options={'ftol':1e-12,'gtol':1e-8,'maxiter':200})
    assert result.success,result.message
    return dict(coefficients=result.x,center=c,scale=s,columns=columns)


def trust(photo,model):
    x,_,_=design(photo,model['columns'],model['center'],model['scale'])
    p=expit(x@model['coefficients'])
    p[~photo.valid.to_numpy()]=0
    return p


def interpolate(inp, g, strength):
    base=expit(inp['adapted'])
    if strength==0:
        return base
    change=inp['crop']-inp['adapted']
    probability=expit(inp['adapted']+strength*(1-g)*change)
    probability[~inp['valid']]=base[~inp['valid']]
    return probability


def folders():
    frames=flow.panels()
    for prefix in ('panel_a','panel_b'):
        for index in range(2):
            name=f'{prefix}_mix{index}'
            d=pd.read_csv(MIX/f'{name}_predictions.csv').set_index('image_id')
            frames[name]=(d.parent84,d.parent135)
    return frames


def build_models(photo,inp,y):
    # Balance the capped counts while assigning whole animals to folds.
    sizes=pd.Series(y).value_counts().sort_index().sort_values(ascending=False,kind='stable')
    totals=[0]*4
    ids_to_fold={}
    for animal,n in sizes.items():
        dest=int(np.argmin(totals))
        ids_to_fold[animal]=dest
        totals[dest]+=min(20,int(n))
    pd.DataFrame([dict(identity=k,fold=v,images=int(sizes[k])) for k,v in ids_to_fold.items()]).to_csv(DEST/'folds.csv',index=False)
    fold=np.array([ids_to_fold[a] for a in y])
    cv,full={},{}
    for name,cols in VARIANTS.items():
        full[name]=fit(photo,inp,y,np.ones(len(y),bool),cols)
        cv[name]={}
        for i in range(4):
            for j in range(i,4):
                keep=(fold!=i)&(fold!=j)
                cv[name][i,j]=fit(photo,inp,y,keep,cols)
    return full,cv,ids_to_fold


def cross_weights(photo,inp,cv,folds,y):
    a,b=inp['a'],inp['b']
    side=np.array([folds[v] for v in y])
    low=np.minimum(side[a],side[b])
    high=np.maximum(side[a],side[b])
    g=np.zeros(len(a))
    for (i,j),m in cv.items():
        which=(low==i)&(high==j)
        confidence=trust(photo,m)
        g[which]=np.sqrt(confidence[a[which]]*confidence[b[which]])
    return g


def tree_cut(score,cut):
    return fcluster(linkage(1-score,method='average'),1-cut,criterion='distance')


def calibrate():
    ids,v,q,anchors=data()
    q.to_csv(DEST/'photo_quality.csv')
    META.loc[anchors,['identity']].to_csv(DEST/'anchors.csv')
    frames=folders()
    base=frames['cal'][0]
    pair_models=joblib.load(masked.DEST/'pair_models.joblib')
    full,cv,folds=build_models(q.loc[base.index],inputs(base,ids,v,pair_models),META.identity.loc[base.index].to_numpy())
    joblib.dump(full,DEST/'trust_models.joblib')
    coef=[]
    for name,model in full.items():
        for col,val in zip(['intercept',*model['columns']],model['coefficients'],strict=True):
            coef.append(dict(method=name,feature=col,beta=val))
    pd.DataFrame(coef).to_csv(DEST/'coefficients.csv',index=False)
    grid=[]
    for name,(parent,prior) in frames.items():
        if not name.startswith('cal'):
            continue
        inp=inputs(parent,ids,v,pair_models)
        photo=q.loc[parent.index]
        y=META.identity.loc[parent.index].to_numpy()
        original_ari=adjusted_rand_score(y,prior)
        limited=flow.capped_samples(y)
        baseline=np.mean([adjusted_rand_score(y[ix],prior.to_numpy()[ix]) for ix in limited])
        for method in VARIANTS:
            g=cross_weights(photo,inp,cv[method],folds,y)
            for strength in [0,.5,1.]:
                tree=linkage(1-interpolate(inp,g,strength),method='average')
                for cut in ([.30] if not strength else CUTS):
                    pred=fcluster(tree,1-cut,criterion='distance')
                    stats=dict(panel=name,method=method,strength=strength,cut=cut,
                        full=adjusted_rand_score(y,pred)-original_ari,
                        capped=np.mean([adjusted_rand_score(y[ix],pred[ix]) for ix in limited])-baseline)
                    if strength==0:
                        assert disagreements(prior,pred)==0,(name,stats)
                    grid.append(stats)
    result=pd.DataFrame(grid)
    result.to_csv(DEST/'calibration.csv',index=False)
    summary=result.groupby(['method','strength','cut'],as_index=False)[['full','capped']].mean()
    summary['criterion']=summary[['full','capped']].min(axis=1)
    summary['distance']=abs(summary.cut-.3)
    summary=summary.sort_values(['criterion','strength','distance','cut'],ascending=[False,True,True,True])
    summary.to_csv(DEST/'settings.csv',index=False)
    selected=summary.drop_duplicates('method').set_index('method')[['strength','cut']].to_dict('index')
    quality=trust(q.loc[base.index],full['joint'])
    available=q.loc[base.index].valid.to_numpy()
    bins={k:np.quantile(x,[1/3,2/3]).tolist() for k,x in [('trust',quality[available]),('confidence',q.loc[base.index[available],'sam_confidence'])]}
    (DEST/'rules.json').write_text(json.dumps(dict(selected=selected,quality_bins=bins),indent=2)+'\n')


def compare_subset(panel,cohort,mask,y,old,new,method,rule):
    rows=np.flatnonzero(mask)
    if len(rows)<2 or len(np.unique(y[rows]))<2:
        return None
    t=y[rows]
    result=audit(old[rows],new[rows],t)
    before=adjusted_rand_score(t,old[rows])
    return dict(panel=panel,cohort=cohort,method=method,rule=rule,photos=len(rows),
                animals=len(np.unique(t)),baseline=before,delta=result['ari']-before,**result)


def quality_effects(panel,metric,bins,y,available,old,new):
    a,b=np.triu_indices(len(y),1)
    known=available[a] & available[b]
    before=old[a]==old[b]
    after=new[a]==new[b]
    same=y[a]==y[b]
    out=[]
    weakest=np.minimum(bins[a],bins[b])
    for group,label in [(0,'no_mask'),(1,'low'),(2,'middle'),(3,'high')]:
        use=known & (weakest==group)
        add=use & ~before & after
        remove=use & before & ~after
        out.append(dict(panel=panel,metric=metric,weakest=label,known_pairs=int(use.sum()),added=int(add.sum()),
                        true_added=int((add&same).sum()),removed=int(remove.sum()),false_removed=int((remove&~same).sum())))
    return out


def evaluate():
    ids,v,q,anchors=data()
    frames=folders()
    config=json.loads((DEST/'rules.json').read_text())
    gates=joblib.load(DEST/'trust_models.joblib')
    models=joblib.load(masked.DEST/'pair_models.joblib')
    gallery=set(META.loc[META.dataset.eq('LynxID2025') & META.role.eq('gallery'),'identity'].dropna())
    trained=set(META.identity.loc[masked.parents()['train'].index]) | set(META.identity.loc[frames['cal'][0].index])
    assert len(trained)==28 and set(META.identity.loc[anchors])<=trained
    evaluation,summaries,checks,edits,ablations,drop,ranks,identity_edits=[],[],[],[],[],[],[],[]
    for name,(parent,prior) in frames.items():
        inp=inputs(parent,ids,v,models)
        orig=prior.to_numpy()
        original_probability=interpolate(inp,None,0)
        verify=tree_cut(original_probability,.30)
        err=disagreements(verify,orig)
        assert err==0,(name,err)
        checks.append(dict(panel=name,photos=len(parent),differences=err))
        if name.startswith('cal'):
            continue
        meta=META.loc[parent.index]
        y=meta.identity.to_numpy()
        known=meta.identity.notna().to_numpy()
        assert trained.isdisjoint(set(y[known]))
        unseen=(~meta.identity.isin(gallery)).to_numpy() & known
        photo=q.loc[parent.index]
        valid=photo.valid.to_numpy()
        joint=trust(photo,gates['joint'])
        bucket={}
        for key,vals in [('trust',joint),('confidence',photo.sam_confidence.fillna(0).to_numpy())]:
            bucket[key]=np.where(valid,1+np.searchsorted(config['quality_bins'][key],vals,side='right'),0)
        output=parent.to_frame('parent84')
        output['parent135']=orig
        output['mask_trust']=np.where(valid,joint,np.nan)
        a,b=inp['a'],inp['b']
        yy=known[a]&known[b]
        truth_pair=y[a[yy]]==y[b[yy]]
        for method in VARIANTS:
            tr=trust(photo,gates[method])
            g=np.sqrt(tr[a]*tr[b])
            selected=config['selected'][method]
            cache={}
            for rule,strength,cut in [('calibrated',selected['strength'],selected['cut']),('full_at_135_cut',1.,.30)]:
                if strength not in cache:
                    proba=interpolate(inp,g,strength)
                    cache[strength]=(linkage(1-proba,method='average'),proba)
                tree,proba=cache[strength]
                pred=fcluster(tree,1-cut,criterion='distance')
                output[method+'_'+rule]=pred
                info=audit(orig,pred,None)
                edits.append(dict(panel=name,method=method,rule=rule,**info))
                for cohort,mask in [('all',known),('outside_gallery',unseen)]:
                    result=compare_subset(name,cohort,mask,y,orig,pred,method,rule)
                    if result:
                        evaluation.append(result)
                if method=='joint':
                    if rule=='full_at_135_cut':
                        match=yy & (y[a]==y[b])
                        lost=match & (orig[a]==orig[b]) & (pred[a]!=pred[b])
                        gained=match & (orig[a]!=orig[b]) & (pred[a]==pred[b])
                        lost_counts=pd.Series(y[a[lost]]).value_counts()
                        gained_counts=pd.Series(y[a[gained]]).value_counts()
                        for animal in np.unique(y[known]):
                            identity_edits.append(dict(panel=name,identity=animal,
                                  lost_true=int(lost_counts.get(animal,0)),gained_true=int(gained_counts.get(animal,0))))
                    for ckey,bins in bucket.items():
                        for j,label in enumerate(['no_mask','low','middle','high']):
                            row=compare_subset(name,ckey+'_'+label,known&(bins==j),y,orig,pred,method,rule)
                            if row:
                                summaries.append(row)
                        ablations.extend(dict(**row,rule=rule) for row in quality_effects(name,ckey,bins,y,known,orig,pred))
                    for animal in np.unique(y[known]):
                        use=known&(y!=animal)
                        delta=adjusted_rand_score(y[use],pred[use])-adjusted_rand_score(y[use],orig[use])
                        drop.append(dict(panel=name,rule=rule,omitted=animal,delta=delta))
                if yy.any() and truth_pair.any():
                    ranks.append(dict(panel=name,method=method,rule=rule,known_pairs=len(truth_pair),
                                      ap=average_precision_score(truth_pair,proba[yy])))
        output.to_csv(DEST/f'{name}_predictions.csv')
    stats=pd.DataFrame(evaluation)
    stats.to_csv(DEST/'evaluation.csv',index=False)
    pd.DataFrame(identity_edits).to_csv(DEST/'changes_by_animal.csv',index=False)
    pd.DataFrame(ranks).to_csv(DEST/'ranking.csv',index=False)
    pd.DataFrame(summaries).to_csv(DEST/'by_quality.csv',index=False)
    pd.DataFrame(ablations).to_csv(DEST/'pair_edits_by_quality.csv',index=False)
    pd.DataFrame(checks).to_csv(DEST/'reproduction.csv',index=False)
    pd.DataFrame(edits).to_csv(DEST/'all_edits.csv',index=False)
    pd.DataFrame(drop).to_csv(DEST/'leave_one_out.csv',index=False)
    primary=stats.query("method=='joint' and rule=='calibrated' and cohort=='all'").set_index('panel')
    mixed=[k for k in primary.index if '_mix' in k]
    passed=bool(primary.loc[['mixed','full_capped','unseen'],'delta'].gt(0).all() and
                len(mixed)==4 and primary.loc[mixed,'delta'].ge(0).all())
    (DEST/'decision.json').write_text(json.dumps(dict(passes=passed,full=primary.at['mixed','delta'],
        full_capped=primary.at['full_capped','delta'],unseen=primary.at['unseen','delta'],
        mixed_min=primary.loc[mixed,'delta'].min()),indent=2)+'\n')
    print(primary[['photos','baseline','ari','delta']].round(5).to_string())


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['calibrate','evaluate'])
    if parser.parse_args().stage=='calibrate':
        calibrate()
    else:
        evaluate()
