"""Minimum-weight cuts between independently named salamanders in the same natural component."""
import json
from itertools import combinations

import networkx as nx
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.sparse.csgraph import connected_components

from experiments import salamander_dorsal_linkage as prior
from experiments.graphs import META,OUT
from experiments.local_reference import load
from experiments.salamander_connected_training import STRESS,designs
from experiments.salamander_reciprocal_gallery import verify

DEST = OUT/'153_salamander_anchored_cut'


def separate(group,votes,prob,counts,mode):
    anchored = votes[votes['pass']]
    names = sorted(anchored.anchor.unique())
    base = np.zeros(len(group),dtype=int)
    if len(names)<2:
        return base,'insufficient_names'
    n,contract = connected_components(counts>=24,directed=False)
    vertex = pd.Series(contract,index=group)
    terminal = {label:set(vertex.loc[g.index]) for label,g in anchored.groupby('anchor')}
    if any(terminal[a]&terminal[b] for a,b in combinations(names,2)):
        return base,'strong_link_conflict'
    a,b = np.triu_indices(len(group),1)
    different = contract[a]!=contract[b]
    x,y = contract[a[different]],contract[b[different]]
    source = prob if mode=='model' else counts.astype(float)/256
    w = 1+np.rint(1_000_000*source[a[different],b[different]]).astype(np.int64)
    capacity = np.zeros((n,n),dtype=np.int64)
    np.add.at(capacity,(np.minimum(x,y),np.maximum(x,y)),w)
    large = int(w.sum())+1
    best = None
    for name in names:
        graph = nx.from_numpy_array(capacity+capacity.T,edge_attr='capacity')
        for label,nodes in terminal.items():
            side = 'source' if label==name else 'sink'
            graph.add_edges_from(((side,int(node)) for node in nodes),capacity=large)
        value,cut = nx.minimum_cut(graph,'source','sink',capacity='capacity')
        pred = np.isin(contract,list(cut[0]-{'source'})).astype(int)
        cost = (int(value),int((pred[a]!=pred[b]).sum()),name)
        if best is None or cost<best[0]:
            best = cost,pred
    return best[1],'cut'


def main():
    design,chosen,ranks,groups,parents,giant = prior.evaluation_sets()
    for name in ('new0_uniform','new1_uniform','holdout_uniform'):
        base = pd.read_csv(OUT/f'147_salamander_mixed_panels/{name}_predictions.csv').set_index('image_id').majority
        parents[name] = base
        ranks[name] = base.index[META.orientation.loc[base.index].eq('top')]
        groups[name] = {str(k):v for k,v in base.groupby(base).groups.items() if len(v)>=12 and META.orientation.loc[v].eq('top').all()}
    for name in ('new0_neighbours','new1_neighbours','holdout_neighbours'):
        base = parents[name]
        groups[name] = {str(k):v for k,v in base.groupby(base).groups.items() if len(v)>=12 and META.orientation.loc[v].eq('top').all()}
    rows,raw,_ = load()
    _,control,target = designs()
    clean = set(META.identity.loc[control.union(pd.Index(target))])
    dorsal = rows.index[rows.split.eq('train') & rows.orientation.eq('top')]
    natural = {p:v for p,v in ranks.items() if not p.startswith(('control_','family_'))}
    scores,_ = prior.models(design,natural,save_calibration=False)
    votes_log,records,links = [],[],[]
    for name,index in ranks.items():
        check = name not in natural
        if check and not name.endswith('_development'):
            continue
        model = None if check else np.median(np.stack([expit(v) for v in scores['pigment'][name].values()]),axis=0)
        for tag,group in groups[name].items():
            for pool in (('group',) if check else ('batch','group')):
                unused = group if pool=='group' else index
                refs = dorsal.difference(unused)
                assert not len(group.intersection(refs))
                votes = verify(rows,raw,group,refs)
                votes = votes[votes['mode'].eq('reciprocal')]
                assert set(votes.index)==set(group)
                votes_log.append(votes.assign(panel=name,group=tag,pool=pool))
                ipos,pos = index.get_indexer(group),rows.index.get_indexer(group)
                count = raw[np.ix_(pos,pos)]
                accepted = votes[votes['pass']]
                for method in (('geometry',) if check else ('model','geometry')):
                    prob = None if check else model[np.ix_(ipos,ipos)]
                    part,state = separate(group,votes,prob,count,method)
                    a,b = np.triu_indices(len(group),1)
                    cut = part[a]!=part[b]
                    y = META.identity.loc[group]
                    known = y.notna().to_numpy()
                    held = y.isin(clean).to_numpy()
                    same = y.fillna('').to_numpy()[a]==y.fillna('').to_numpy()[b]
                    labelled_votes = accepted[accepted.truth.notna()]
                    record = dict(panel=name,group=tag,pool=pool,method=method,images=len(group),assigned=len(accepted),
                                  names=accepted.anchor.nunique(),known_assigned=len(labelled_votes),
                                  correct_assigned=int(labelled_votes.anchor.eq(labelled_votes.truth).sum()),state=state,
                                  removed=int(cut.sum()),known_removed=int((cut&known[a]&known[b]).sum()),
                                  correct_removed=int((cut&known[a]&known[b]&~same).sum()),
                                  clean_removed=int((cut&held[a]&held[b]).sum()),clean_correct=int((cut&held[a]&held[b]&~same).sum()))
                    records.append(record)
                    for x,z in zip(a[cut],b[cut],strict=True):
                        links.append(dict(panel=name,group=tag,pool=pool,method=method,a=min(group[x],group[z]),b=max(group[x],group[z]),
                                          known=known[x]&known[z],held=held[x]&held[z],same=bool(y.iloc[x]==y.iloc[z]) if known[x] and known[z] else None))
    result = pd.DataFrame(records)
    result.to_csv(DEST/'group_results.csv',index=False)
    pd.concat(votes_log).to_csv(DEST/'votes.csv.gz')
    pd.DataFrame(links).to_csv(DEST/'removed_pairs.csv.gz',index=False)
    natural_known = result[result.panel.isin(natural) & result.panel.ne('test') & result.pool.eq('batch') & result.method.eq('model')]
    test = result[result.panel.eq('test') & result.pool.eq('batch') & result.method.eq('model')]
    decision = dict(competition_removed=int(test.removed.sum()),known_removed=int(natural_known.known_removed.sum()),
                    clean_removed=int(natural_known.clean_removed.sum()),measured_clean_panels=int(natural_known.groupby('panel').clean_removed.sum().gt(0).sum()))
    (DEST/'decision.json').write_text(json.dumps(decision,indent=2)+'\n')
    print(result[(result.method=='model')&(result.assigned>0)].to_string(index=False),decision,flush=True)


if __name__=='__main__':
    main()
