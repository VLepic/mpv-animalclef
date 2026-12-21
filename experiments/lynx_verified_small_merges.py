"""Verify reciprocal, small group unions over the winning pre-84 lynx partition."""
from itertools import combinations
import hashlib
import json

import joblib
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiments.graphs import META, OUT
from experiments.lynx_component_rollback import BODY, CAL, CAPPED, DEV, MIX, MIXED, OLD, TESTED, TRAIN, inputs, read
from experiments.lynx_markov_flow import probability
from experiments.tied_submission import digest

DEST = OUT / '185_lynx_verified_small_merges'
WINNER = OUT / '107_salamander_density_repeats/odevzdani'
SPATIAL = OUT / '134_lynx_spatial_lora'
HELD = TESTED[:-1]
CUTS = list(np.round(np.arange(.50, 1, .01), 2)) + [.995, .999]
PAIR_COLS = ['a', 'b', 'known', 'correct', 'identity', 'group_a', 'group_b']


def original(name):
    if name in TRAIN + CAL:
        return read(DEV / f'{name}_parents.csv').geometry
    if name in ('panel_a', 'panel_b') + MIXED:
        return read(MIX / f'{name}_predictions.csv').parent63
    if name == 'full_capped':
        return read(CAPPED / f'{name}_parent.csv').final
    return read(OLD / f'{name}_predictions.csv').base


def competition():
    plan = json.loads((WINNER / 'plan.json').read_text())
    receipt = json.loads((WINNER / 'kaggle_result.json').read_text())
    path = WINNER / plan['filename']
    assert plan['ref'] == receipt['ref'] == 59720272 and plan['state'] == 'complete'
    assert hashlib.sha256(path.read_bytes()).hexdigest() == receipt['downloaded_sha256'] == plan['sha256']
    return read(path)


def group_competitors(matrix, labels, members):
    # For A -> B, the outside match is the best group other than A and B.
    scores = np.stack([matrix[:, subset].max(axis=1) for subset in members], axis=1)
    row = np.arange(len(labels))
    scores[row, labels] = -np.inf
    top = scores.argmax(axis=1)
    first = scores[row, top].copy()
    scores[row, top] = -np.inf
    return top, first, scores.max(axis=1)


def witness(matrix, competitors, a, b, one, two, key):
    block = matrix[np.ix_(a, b)]
    best = np.r_[block.max(axis=1), block.max(axis=0)]
    query = np.r_[a, b]
    partner = np.repeat([two, one], [len(a), len(b)])
    top, first, second = competitors
    outside = np.where(top[query] == partner, second[query], first[query])
    valid = np.isfinite(best) & np.isfinite(outside)
    margin = best[valid] - outside[valid]
    values = block[np.isfinite(block)]
    f = {key + '_coverage': valid.mean(),
         key + '_cross_mean': values.mean() if len(values) else np.nan,
         key + '_cross_min': values.min() if len(values) else np.nan,
         key + '_cross_max': values.max() if len(values) else np.nan,
         key + '_weakest_match': best[valid].min() if valid.any() else np.nan,
         key + '_mean_match': best[valid].mean() if valid.any() else np.nan,
         key + '_worst_margin': margin.min() if len(margin) else np.nan,
         key + '_mean_margin': margin.mean() if len(margin) else np.nan,
         key + '_first_fraction': (margin > 0).mean() if len(margin) else np.nan}
    return f, bool(valid.all() and (margin > 0).all())


class Panel:
    def __init__(self, name, bank, miew_models, spatial):
        self.name = name
        base = original(name)
        p84, p135, local = inputs(name)
        assert base.index.equals(p84.index)
        self.ids = base.index.to_numpy()
        self.base = pd.factorize(base)[0]
        self.p84 = pd.factorize(p84)[0]
        self.p135 = pd.factorize(p135)[0]
        assert pd.DataFrame({'before': self.base, 'after': self.p84}).groupby('before').after.nunique().max() == 1
        self.truth = META.identity.loc[self.ids].to_numpy()
        self.known = pd.notna(self.truth)
        self.members = [np.flatnonzero(self.base == group) for group in range(self.base.max()+1)]
        miew = probability(p84, *bank, miew_models)
        replay = fcluster(linkage(1-miew, method='average'), .7, criterion='distance')
        assert adjusted_rand_score(replay, self.p135) == 1
        miew = squareform(miew.astype('f'))
        mi, mass, vectors = spatial
        pos = mi.get_indexer(self.ids)
        assert (pos >= 0).all()
        mega = vectors[pos] @ vectors[pos].T
        mega[~mass[pos], :] = -np.inf
        mega[:, ~mass[pos]] = -np.inf
        sims = [(key, matrix, group_competitors(matrix, self.base, self.members))
                for key, matrix in [('miew', miew), ('mega', mega)]]
        geo = np.full(miew.shape, np.nan, dtype='f')
        geo[local.i, local.j] = geo[local.j, local.i] = np.log1p(local.lg) + .25*np.log1p(local.hardnet_10)
        side = META.orientation.loc[self.ids].fillna('').to_numpy()
        collect = {}
        for group, members in enumerate(self.members):
            body = np.unique(self.p135[members])
            if len(members) <= 6 and len(body) == 1:
                collect.setdefault(body[0], []).append(group)
        rows = []
        for peers in collect.values():
            for one, two in combinations(peers, 2):
                a, b = self.members[one], self.members[two]
                if len(a)*len(b) > 16:
                    continue
                ext = geo[np.ix_(a, b)]
                measured = ext[np.isfinite(ext)]
                flanks = (side[a,None] == side[b]) & np.isin(side[a,None], ['left','right'])
                f = dict(one=one,two=two,size_min=min(len(a),len(b)),size_max=max(len(a),len(b)),
                         geometry_coverage=len(measured)/ext.size,
                         geometry_max=measured.max() if len(measured) else np.nan,
                         geometry_mean=measured.mean() if len(measured) else np.nan,
                         orientation_same_flank=flanks.mean())
                passes = []
                for key, matrix, competitors in sims:
                    feats, full = witness(matrix, competitors, a, b, one, two, key)
                    f.update(feats)
                    passes.append(full)
                f['strict'] = all(passes)
                if self.known[a].all() and self.known[b].all():
                    f['pure'] = (self.truth[a,None] == self.truth[b]).all()
                rows.append(f)
        self.rows = pd.DataFrame(rows)
        if 'pure' not in self.rows:
            self.rows['pure'] = np.nan
        self.parents = (self.ari(self.base), self.ari(self.p84), self.ari(self.p135))
        if name == 'test':
            official = competition()
            assert adjusted_rand_score(official.cluster.loc[self.ids], self.base) == 1
        self.repro = dict(panel=name, images=len(base), known=self.known.sum(),
                          base_groups=base.nunique(), parent84_groups=p84.nunique(), parent135_groups=p135.nunique(),
                          candidates=len(rows), strict_candidates=int(self.rows.strict.sum()),
                          reproduced135=True, original_equals_59720272=True if name=='test' else None)

    def ari(self, labels):
        return adjusted_rand_score(self.truth[self.known], labels[self.known]) if self.known.any() else np.nan

    def assign(self, classifier, fields):
        self.rows['score'] = classifier.predict_proba(self.rows[fields])[:,1]
        for mode in ('main', 'strict'):
            eligible = self.rows if mode == 'main' else self.rows[self.rows.strict]
            left = eligible[['one', 'score']].rename(columns={'one': 'group'})
            right = eligible[['two', 'score']].rename(columns={'two': 'group'})
            all_scores = pd.concat([left, right])
            grouped = all_scores.groupby('group').score
            tops = all_scores[all_scores.score == grouped.transform('max')]
            unique = tops[~tops.group.duplicated(keep=False)].set_index('group').score
            self.rows['mutual_'+mode] = self.rows.one.map(unique).eq(self.rows.score) & self.rows.two.map(unique).eq(self.rows.score)

    def select(self, mode, cut):
        if cut is None:
            return self.rows.iloc[:0]
        return self.rows[self.rows['mutual_'+mode] & self.rows.score.ge(cut)]

    def changes(self, chosen):
        pred = self.base.copy()
        pairs = []
        assert not pd.concat([chosen.one,chosen.two]).duplicated().any()
        for edge in chosen.itertuples():
            a, b = self.members[edge.one], self.members[edge.two]
            pred[b] = edge.one
            for i in a:
                for j in b:
                    has_truth = bool(self.known[i] and self.known[j])
                    good = self.truth[i] == self.truth[j] if has_truth else None
                    first, second = sorted([self.ids[i],self.ids[j]])
                    pairs.append((first,second,has_truth,good,self.truth[i] if has_truth and good else None,
                                  edge.one,edge.two))
        return pred, pd.DataFrame(pairs,columns=PAIR_COLS)

    def measure(self, chosen):
        pred, edges = self.changes(chosen)
        known = edges[edges.known.eq(True)]
        correct = known[known.correct.eq(True)]
        with_labels = known.groupby(['group_a','group_b']).size()
        all_sizes = edges.groupby(['group_a','group_b']).size()
        complete = set(with_labels.index[with_labels.eq(all_sizes.reindex(with_labels.index))])
        clean = set(known[known.correct.eq(False)].groupby(['group_a','group_b']).groups)
        ari = self.ari(pred)
        output = dict(panel=self.name, merges=len(chosen), added=len(edges), known=len(known),
                      correct=len(correct), wrong=len(known)-len(correct), complete_merges=len(complete),
                      completely_correct_merges=len(complete-clean), known_impure_merges=len(clean),
                      identities=correct.identity.nunique(), biggest_merge=int(all_sizes.max()) if len(all_sizes) else 0,
                      largest_identity_fraction=correct.identity.value_counts(normalize=True).max() if len(correct) else np.nan,
                      ari=ari, base_ari=self.parents[0], delta_base=ari-self.parents[0],
                      delta84=ari-self.parents[1],delta135=ari-self.parents[2])
        return output,pred,edges


def known_summary(edges):
    if not len(edges):
        return dict(correct=0, wrong=0, identities=0, largest_identity_fraction=None)
    unique=edges[edges.known.eq(True)].drop_duplicates(['a','b'])
    good=unique[unique.correct.eq(True)]
    return dict(correct=len(good),wrong=len(unique)-len(good),identities=good.identity.nunique(),
                largest_identity_fraction=good.identity.value_counts(normalize=True).max() if len(good) else None)


def tune(panels, mode):
    results, eligible = [], []
    cached = {}
    for cut in CUTS:
        all_pairs, deltas = [], []
        for name in CAL:
            panel = panels[name]
            sel = panel.select(mode,cut)
            key = (name,tuple(sel.index))
            if key not in cached:
                cached[key] = panel.measure(sel)
            stats, _, pairs = cached[key]
            all_pairs.append(pairs)
            deltas.append(stats['delta_base'])
        summary=known_summary(pd.concat(all_pairs,ignore_index=True))
        good, bad = summary['correct'], summary['wrong']
        valid=(summary['identities'] >= 3 and good >= .95*(good+bad) and min(deltas) >= -1e-12)
        results.append(dict(method=mode,cut=cut,**summary,worst_delta=min(deltas),eligible=valid))
        if valid:
            eligible.append((good,-bad,cut))
    return (max(eligible)[-1] if eligible else None), results


def historical(pairs, panel):
    out=pairs[['a','b']].copy()
    a,b=[pd.Index(panel.ids).get_indexer(out[key]) for key in ('a','b')]
    assert (a>=0).all() and (b>=0).all()
    out['also84']=panel.p84[a]==panel.p84[b]
    archived=pd.read_csv(OUT/'114_lynx_registered_fur/added_pairs.csv').query("role=='test'")
    def keyset(frame):
        return {tuple(sorted(v)) for v in frame[['a','b']].itertuples(index=False,name=None)}
    for kind in ('body','geometry','heldout'):
        old=keyset(archived[archived.method==kind])
        out['also114_'+kind]=[tuple(row) in old for row in out[['a','b']].itertuples(index=False,name=None)]
    path=OUT/'117_lynx_two_geometric_matches'
    bids=pd.read_csv(path/'proposals.csv').query("role=='test' and reciprocal and method=='independent'")
    plans=read(path/'test_predictions.csv').planned
    old_groups={tuple(sorted([str(v.one),str(v.two)])) for v in bids.itertuples()}
    out['also117_two_witnesses']=[tuple(sorted([str(plans[u]),str(plans[v])])) in old_groups
                                   for u,v in out[['a','b']].itertuples(index=False,name=None)]
    return out


def archive_signatures():
    old=pd.read_csv(OUT/'179_tied_public_scores/verified_history.csv')
    signatures=dict(zip(old.ref,old.partition.str.split('|',regex=False).str[1]))
    order=read(OUT/'63_salamander_pattern/autonomous.csv').index
    order=META.dataset.loc[order].loc[lambda series:series.eq('LynxID2025')].index
    assert signatures[59704689]==digest(competition().cluster.loc[order])
    # Compare only numbered studies with the historical partition signatures.
    files = [
        path
        for pattern in ("[0-9]*_*/kaggle_result.json", "[0-9]*_*/odevzdani/kaggle_result.json")
        for path in OUT.glob(pattern)
    ]
    for path in files:
        info=json.loads(path.read_text())
        csv=path.parent/info.get('fileName','')
        if (csv.is_file() and str(info.get('status','')).endswith('COMPLETE') and
                hashlib.sha256(csv.read_bytes()).hexdigest()==info.get('downloaded_sha256')):
            value=digest(read(csv).cluster.loc[order])
            assert signatures.setdefault(int(info['ref']),value)==value
    return order,signatures


def transfer(pairs):
    results=[]
    for name in MIXED:
        pred=read(DEST/f'{name}_predictions.csv')
        shared=pairs[pairs.a.isin(pred.index)&pairs.b.isin(pred.index)]
        for mode,block in shared.groupby('method'):
            a,b=block.a,block.b
            same0=pred.original.loc[a].to_numpy()==pred.original.loc[b].to_numpy()
            same1=pred[mode].loc[a].to_numpy()==pred[mode].loc[b].to_numpy()
            assert not (same0&~same1).any()
            results.append(block[['a','b','method']].assign(panel=name,already_joined=same0,
                                                            added=same1&~same0,joined=same1))
    pd.concat(results,ignore_index=True).to_csv(DEST/'test_pair_transfer.csv',index=False)


def main():
    with np.load(BODY/'vectors.npz') as data:
        raw=dict(data)
    bank=(pd.Index(raw.pop('ids')),raw)
    models=joblib.load(BODY/'pair_models.joblib')
    with np.load(SPATIAL/'spatial.npz') as data:
        vectors=data['body'].astype('f')
        vectors/=np.maximum(np.linalg.norm(vectors,axis=1,keepdims=True),1e-8)
        spatial=(pd.Index(data['ids']),data['mass'].sum(axis=1)>0,vectors)
    panels={k:Panel(k,bank,models,spatial) for k in TRAIN+CAL}
    identities=lambda names:set().union(*[set(panels[p].truth[panels[p].known]) for p in names])
    assert identities(TRAIN).isdisjoint(identities(CAL))
    dev=pd.concat([panels[k].rows.assign(panel=k) for k in TRAIN],ignore_index=True)
    fields=[c for c in dev if c.startswith(('size_', 'geometry_', 'orientation_', 'miew_', 'mega_'))]
    imputer=SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True)
    clf=make_pipeline(imputer,StandardScaler(),LogisticRegression(C=.3,max_iter=500))
    weights=1/dev.panel.map(dev.panel.value_counts())
    assert dev.pure.notna().all()
    clf.fit(dev[fields],dev.pure.astype(bool),logisticregression__sample_weight=weights*(len(dev)/weights.sum()))
    joblib.dump({'features':fields,'classifier':clf},DEST/'group_model.joblib')
    for pop in panels.values():
        pop.assign(clf,fields)
    cuts, calibration={}, []
    for mode in ('main','strict'):
        cut, data=tune(panels,mode)
        cuts[mode]=cut
        calibration.extend(data)
    (DEST/'cuts.json').write_text(json.dumps(cuts,indent=2)+'\n')
    pd.DataFrame(calibration).to_csv(DEST/'calibration.csv',index=False)
    print('frozen thresholds',cuts,flush=True)
    for k in TESTED:
        panels[k]=Panel(k,bank,models,spatial)
        assert identities([k]).isdisjoint(identities(TRAIN+CAL))
        panels[k].assign(clf,fields)
    rows,detail,all_edges,overlap=[],[],[],[]
    for name,panel in panels.items():
        pred_frame=pd.DataFrame({'original':panel.base,'parent84':panel.p84,'parent135':panel.p135},index=pd.Index(panel.ids,name='image_id'))
        for method in ('main','strict','main_fixed','strict_fixed'):
            mode=method.split('_')[0]
            cut=.9 if method.endswith('_fixed') else cuts[mode]
            selected=panel.select(mode,cut)
            stats,pred,edges=panel.measure(selected)
            rows.append(dict(method=method,**stats))
            pred_frame[method]=pred
            all_edges.append(edges.assign(panel=name,method=method))
            if name=='test':
                overlap.append(historical(edges,panel).assign(method=method))
                current=competition()
                merged=current.cluster.copy()
                for edge in selected.itertuples():
                    ids=panel.ids[panel.members[edge.two]]
                    merged.loc[ids]=current.cluster.loc[panel.ids[panel.members[edge.one][0]]]
                assert adjusted_rand_score(merged.loc[panel.ids],pred)==1
                current.assign(cluster=merged).to_csv(DEST/f'local_{method}.csv')
        pred_frame.to_csv(DEST/f'{name}_predictions.csv')
        detail.append(panel.rows.assign(panel=name))
        print(name,panel.repro['candidates'],'proposals',flush=True)
    stats=pd.DataFrame(rows)
    stats.to_csv(DEST/'evaluation.csv',index=False)
    pd.concat(detail,ignore_index=True).to_csv(DEST/'proposals.csv.gz',index=False)
    edges=pd.concat(all_edges,ignore_index=True)
    edges.to_csv(DEST/'added_pairs.csv.gz',index=False)
    previous=pd.concat(overlap)
    previous.to_csv(DEST/'test_overlap.csv',index=False)
    transfer(previous)
    pd.DataFrame([v.repro for v in panels.values()]).to_csv(DEST/'reproduction.csv',index=False)
    choices=[]
    archive_order,signatures=archive_signatures()
    for mode in stats.method.unique():
        sel=stats[stats.method.eq(mode)].set_index('panel')
        cases=edges[edges.method.eq(mode)&edges.panel.isin(HELD)]
        s=known_summary(cases)
        old=previous[previous.method==mode]
        correctly_transferred=(sel.delta_base.loc[['mixed','full_capped']].gt(0).all()
                               and sel.delta_base.loc[['unseen',*MIXED]].ge(-1e-12).all())
        known=sel.loc[list(HELD),'delta_base']
        sig=digest(read(DEST/'test_predictions.csv')[mode].loc[archive_order])
        archived_match=[ref for ref,archived in signatures.items() if archived==sig]
        new84=int((~old.also84.astype(bool)).sum())
        qualified=(not mode.endswith('_fixed') and correctly_transferred and s['identities']>=3
                   and s['correct']>=.95*(s['correct']+s['wrong']) and new84>0 and not archived_match)
        choices.append(dict(method=mode,**s,worst_held_delta=known.min(),test_new_beyond84=new84,
                            verified_references=len(signatures),same_lynx_as_archived_refs=sorted(archived_match),
                            qualified=bool(qualified)))
    (DEST/'decision.json').write_text(json.dumps(choices,indent=2)+'\n')


if __name__=='__main__':
    main()
