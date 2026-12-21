"""Fit MegaDescriptor on lynx head crops, calibrate two-reference retrieval and test cluster edits."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import adjusted_rand_score, average_precision_score
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

from experiments import lora_data, lora_train
from experiments.competition_graph import export
from experiments.graphs import META, OUT
from experiments.lynx_head_crops import DEST
from experiments.pattern_clusters import audit

BODY = OUT/'84_lynx_full_panel'
METHODS = ('body','frozen','adapted','frozen_body','adapted_body')
MARGINS = (0.,.01,.025,.05,.1,.15)
LINK_FIELDS = ['query','candidate','score','margin','ref1','ref2','size','correct','identity','cross_view']


def layout():
    rows = META[META.dataset.eq('LynxID2025')].copy()
    masks = pd.read_csv(DEST/'masks.csv').set_index('image_id')
    assert set(masks.index)==set(rows.index[rows.orientation.isin(['left','right','front'])])
    rows['valid'] = rows.index.isin(masks.index[masks.valid])
    rows['crop'] = [DEST/'heads'/f'{key}.npz' for key in rows.index]
    development = pd.read_csv(OUT/'87_lynx_merge_compatibility/dev_photos.csv')
    train = set(development.loc[development.development_set.eq('train'),'identity'])
    names = np.array(sorted(development.loc[development.development_set.eq('cal'),'identity'].unique()),dtype=str)
    epoch,cal = np.split(np.random.default_rng(113).permutation(names),[5])
    assert len(train)==15 and len(cal)==8 and train.isdisjoint(names)
    rows['role'] = np.select([rows.identity.isin(train),rows.identity.isin(epoch),rows.identity.isin(cal),rows.split.eq('test')],
                             ['gallery','epoch','cal','test'],default='evaluation')
    rows[['role','identity','orientation','valid']].to_csv(DEST/'photo_roles.csv')
    return rows


def train_head(rows):
    valid = rows[rows.valid]
    cache = Path('/tmp/animalclef113-head-prefix')
    torch.set_num_threads(3)
    model = lora_data.backbone()
    lora_data.prepare('lynx',model,rows=valid,target=DEST,folder=cache)
    del model
    torch.cuda.empty_cache()
    epoch = valid.index[valid.role.eq('epoch')].to_numpy()
    common = pd.read_csv(BODY/'holdout_predictions.csv').image_id
    lora_train.train('lynx',rows=valid,folder=DEST,cache=cache,val_ids=epoch,common_ids=common)


class Similarity:
    def __init__(self,rows):
        self.ids = rows.index[rows.valid]
        paths = [(DEST/'vectors.npz',{'frozen':'frozen','adapted':'adapted'}),
                 (OUT/'62_reference_gallery/lynx/miew.npz',{'vectors':'miew'}),
                 (OUT/'60_species_lora/lynx/vectors.npz',{'adapted':'body_lora'})]
        self.matrices = {}
        for path,fields in paths:
            with np.load(path) as data:
                indices = pd.Index(data['image_id']).get_indexer(self.ids)
                assert indices.min()>=0 and len(set(indices))==len(indices)
                for field,key in fields.items():
                    v = normalize(data[field][indices])
                    self.matrices[key] = v@v.T
        self.matrices['body'] = .5*(self.matrices.pop('miew')+self.matrices.pop('body_lora'))
        for method in ('frozen','adapted'):
            self.matrices[method+'_body'] = .5*(self.matrices[method]+self.matrices['body'])

    def pairs(self,role,keys,rows):
        keys = keys.intersection(self.ids)
        loc = self.ids.get_indexer(keys)
        a,b = np.triu_indices(len(keys),1)
        y = rows.identity.loc[keys].to_numpy(dtype=str)
        view = rows.orientation.loc[keys].to_numpy(dtype=str)
        valid = {'all':np.ones(len(a),bool),'same':view[a]==view[b],'cross':view[a]!=view[b],
                 'front_and_flank':(view[a]=='front') ^ (view[b]=='front'),
                 'opposite_flanks':(view[a]!=view[b])&(view[a]!='front')&(view[b]!='front')}
        for mode,mask in valid.items():
            same = y[a[mask]]==y[b[mask]]
            if not len(same) or not same.any():
                continue
            for method,matrix in self.matrices.items():
                scores = matrix[loc[a[mask]],loc[b[mask]]]
                yield dict(role=role,orientation=mode,method=method,photos=len(keys),pairs=len(same),
                           positive=int(same.sum()),ap=average_precision_score(same,scores))

    def links(self,base,rows,method):
        groups = base.groupby(base,sort=False).groups
        eligible = {group:m for group,m in groups.items() if 2<=len(m)<=8}
        refs = {group:m.intersection(self.ids) for group,m in eligible.items()}
        refs = {g:m for g,m in refs.items() if len(m)>=2}
        query = base.index[base.map(base.value_counts()).eq(1)].intersection(self.ids)
        if len(refs)<2 or not len(query):
            return pd.DataFrame(columns=LINK_FIELDS)
        idx = self.ids.get_indexer(query)
        rank = np.empty((len(query),len(refs)),np.float32)
        direct = np.empty((len(query),len(refs),2),int)
        matrix = self.matrices[method]
        for j,keys in enumerate(refs.values()):
            values = matrix[np.ix_(idx,self.ids.get_indexer(keys))]
            two = np.argsort(values,axis=1,kind='stable')[:,-2:]
            rank[:,j] = np.take_along_axis(values,two,axis=1)[:,0]
            direct[:,j] = keys.to_numpy()[two[:,::-1]]
        choices = np.argsort(rank,axis=1,kind='stable')[:,-2:]
        candidates = np.asarray(list(refs),dtype=str)
        out = []
        truth = rows.identity.loc[query]
        for i,k in enumerate(query):
            runner,best = choices[i]
            margin = float(rank[i,best]-rank[i,runner])
            if margin<=0:
                continue
            name=candidates[best]
            a,b = direct[i,best]
            y = truth.at[k]
            correct = None if pd.isna(y) else int(rows.identity.loc[eligible[name]].eq(y).sum())
            out.append(dict(query=k,candidate=name,score=float(rank[i,best]),margin=margin,ref1=a,ref2=b,
                            size=len(eligible[name]),correct=correct,identity=y,
                            cross_view=not rows.orientation.loc[[a,b]].eq(rows.orientation.at[k]).all()))
        return pd.DataFrame(out,columns=LINK_FIELDS)


def episodes(rows):
    pop = rows[rows.role.eq('cal')&rows.valid]
    groups = list(pop.groupby('identity').groups.items())
    for k in range(30):
        rng = np.random.default_rng(11300+k)
        hide = set(rng.choice([name for name,_ in groups],max(1,len(groups)//4),replace=False))
        contents = {}
        for name,ids in groups:
            photos = rng.permutation(ids)
            count = 0
            if name not in hide and len(photos)>=3:
                count = int(rng.integers(2,min(8,len(photos)-1)+1))
                contents.update(dict.fromkeys(photos[:count],f'group_{name}'))
            for key in photos[count:count+5]:
                contents[key] = f'query_{key}'
        yield k,pd.Series(contents,dtype=str)


def winners(links,margin):
    good = links[links.margin.ge(margin)].copy()
    if good.empty:
        return good
    group = good.groupby(['episode','candidate'])
    good = good[good.score.eq(group.score.transform('max'))]
    return good[~good.duplicated(['episode','candidate'],keep=False)]


def tune(links):
    best = None
    good_configs = []
    for margin in MARGINS:
        top = winners(links,margin).sort_values('score',ascending=False).reset_index(drop=True)
        if top.empty:
            continue
        correct = top.correct.cumsum()
        count = top['size'].cumsum()
        first_id = top.correct.gt(0) & ~top.identity.where(top.correct.gt(0)).duplicated()
        enough = (correct.ge(.98*count) & first_id.cumsum().ge(3) &
                  (~top.episode.duplicated()).cumsum().ge(3) & ~top.score.duplicated(keep='last'))
        for i in np.flatnonzero(enough):
            entry = dict(min_score=top.score.at[i],min_margin=margin,
                         correct=int(correct.at[i]),added=int(count.at[i]),precision=correct.at[i]/count.at[i])
            good_configs.append(entry)
    if good_configs:
        best = max(good_configs,key=lambda x:(x['correct'],x['precision'],x['min_score'],x['min_margin']))
    return best


def opportunities(base,rows):
    sizes=base.map(base.value_counts())
    valid=rows.valid.loc[base.index]
    query=base.index[valid & sizes.eq(1)]
    targets={name:keys for name,keys in base[sizes.between(2,8)].groupby(base).groups.items()
             if valid.loc[keys].sum()>=2}
    out=dict(usable_singletons=len(query),available_groups=len(targets))
    if not rows.identity.loc[base.index].isna().any():
        names={rows.identity.at[keys[0]] for keys in targets.values() if rows.identity.loc[keys].nunique()==1}
        out['singletons_with_pure_correct_target']=int(rows.identity.loc[query].isin(names).sum())
    return out


def main():
    rows = layout()
    db = Similarity(rows)
    configs,episode_links = {},[]
    for method in METHODS:
        frames = [db.links(base,rows,method).assign(episode=k) for k,base in episodes(rows)]
        links = pd.concat(frames,ignore_index=True)
        episode_links.append(links.assign(method=method))
        configs[method] = tune(links)
    pd.DataFrame([dict(method=method,active=c is not None,**(c or {})) for method,c in configs.items()]).to_csv(DEST/'calibration.csv',index=False)
    pd.concat(episode_links,ignore_index=True).to_csv(DEST/'calibration_votes.csv.gz',index=False)
    pair_eval = list(db.pairs('cal',rows.index[rows.role.eq('cal')],rows))
    reports,attachments,changed,inventory = [],[],[],[]
    for role in ('holdout','extra','mixed','familiar','unseen','test'):
        earlier = pd.read_csv(BODY/f'{role}_predictions.csv',dtype={'base':str,'anonymous_agreement':str}).set_index('image_id')
        keys = earlier.index
        if role!='test':
            assert rows.role.loc[keys].eq('evaluation').all()
            pair_eval.extend(db.pairs(role,keys,rows))
        pred_frame = pd.DataFrame(index=keys)
        for label,col in [('parent','base'),('planned','anonymous_agreement')]:
            base = earlier[col]
            inventory.append(dict(role=role,base=label,**opportunities(base,rows)))
            pred_frame[label] = base
            for method in METHODS:
                links = db.links(base,rows,method).assign(episode=0)
                c = configs[method]
                if c:
                    best = winners(links,c['min_margin'])
                    moves = best[best.score.ge(c['min_score'])]
                else:
                    moves = links.iloc[:0]
                pred = base.copy()
                for r in moves.itertuples():
                    pred.at[r.query] = r.candidate
                    attachments.append(dict(role=role,base=label,method=method,**r._asdict()))
                    for other in base.index[base.eq(r.candidate)]:
                        assert other!=r.query
                        match = None if role=='test' else rows.identity.at[other]==rows.identity.at[r.query]
                        changed.append(dict(role=role,base=label,method=method,a=min(other,r.query),
                                            b=max(other,r.query),correct=match))
                pred_frame[label+'_'+method] = pred
                truth = None if role=='test' else rows.identity.loc[keys]
                stats = audit(base.to_numpy(),pred.to_numpy(),None if truth is None else truth.to_numpy())
                assert stats['removed']==0 and stats['added']==moves['size'].sum()
                if truth is not None:
                    stats['base_ari'] = adjusted_rand_score(truth,base)
                    stats['delta'] = stats['ari']-stats['base_ari']
                reports.append(dict(role=role,base=label,method=method,images=len(base),moves=len(moves),
                                    cross_view=int(moves.cross_view.sum()),**stats))
        pred_frame.to_csv(DEST/f'{role}_predictions.csv')
    results = pd.DataFrame(reports)
    edges = pd.DataFrame(changed,columns=['role','base','method','a','b','correct'])
    results.to_csv(DEST/'evaluation.csv',index=False)
    pd.DataFrame(pair_eval).to_csv(DEST/'pair_quality.csv',index=False)
    pd.DataFrame(inventory).to_csv(DEST/'opportunities.csv',index=False)
    pd.DataFrame(attachments,columns=['role','base','method',*LINK_FIELDS]).to_csv(DEST/'attachments.csv',index=False)
    edges.to_csv(DEST/'added_pairs.csv',index=False)
    for method in ('adapted_body','adapted','frozen_body','frozen'):
        measured = results[results.base.eq('planned') & results.method.eq(method)].set_index('role')
        known = measured.drop(index='test')
        if measured.at['test','added']==0 or known.delta.lt(0).any() or known.correct_added.lt(.95*known.added).any():
            continue
        if measured.loc[['holdout','mixed'],'delta'].min()<=0:
            continue
        accepted = edges[edges.base.eq('planned')&edges.method.eq(method)&edges.role.ne('test')&edges.correct.eq(True)]
        if rows.identity.loc[accepted.a].nunique()<3:
            continue
        target = pd.read_csv(DEST/'test_predictions.csv').set_index('image_id')
        parent = BODY/'rysi_pripojeni_podle_boku_a_kresby_srsti.csv'
        assert hashlib.sha256(parent.read_bytes()).hexdigest()=='3699578e4a40e88823f379a7d55d5a3307ee52c48c467727453375b7c44a37b4'
        assert pd.read_csv(parent).set_index('image_id').loc[target.index,'cluster'].equals(target.planned)
        export(parent,{'LynxID2025':target['planned_'+method]},DEST,filename='rysi_pripojeni_podle_hlavy_a_dvou_referenci.csv')
        break


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--evaluate-only', action='store_true')
    args=parser.parse_args()
    with threadpool_limits(limits=3,user_api='blas'):
        if not args.evaluate_only:
            train_head(layout())
        main()
