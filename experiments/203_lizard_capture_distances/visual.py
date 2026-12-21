"""Recompute registered, off-landmark texture for direct and transitive HSU relations."""
from pathlib import Path
import cv2
import networkx as nx
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score
from experiments.run_hsu_lizard import article_edges
from experiments import lizard_hsu_bridges as source
from experiments import lizard_unused_recapture_eval as frozen

DEST=Path(__file__).resolve().parent
ROLES=('cal','holdout','fresh130a','fresh130b','natural176','texas176','other176','test')


def load(role):
    folder,_,_,_,saved=source.paths(role)
    prior=pd.read_csv(saved/f'{role}_predictions.csv',dtype={'image_id':str}).set_index('image_id')
    raw={}
    for detector in ('aliked','sift'):
        with np.load(folder/f'{detector}_matches.npz') as data:
            assert np.array_equal(data['image_ids'],prior.index)
            d={key:data[key] for key in ('pairs','counts','keypoints','matches')}
        d['offsets']=np.searchsorted(d['matches'][:,0],np.arange(len(d['pairs'])+1)); raw[detector]=d
    edges=raw['aliked']['pairs']; assert np.array_equal(edges,raw['sift']['pairs'])
    on=article_edges(raw['aliked']['counts'],raw['sift']['counts'])
    g=nx.Graph(); g.add_nodes_from(range(len(prior))); g.add_edges_from(edges[on]); groups=source.components(g)
    assert adjusted_rand_score(groups,prior.before)==1
    selected=set(map(tuple,edges[groups[edges[:,0]]==groups[edges[:,1]]]))
    return raw,prior,g,selected


def main():
    cv2.setNumThreads(1); cv2.setRNGSeed(129)
    models=frozen.models(); audits=[]; results=[]
    old=pd.read_csv(source.DEST/'crossing_scores.csv',dtype={'a':str,'b':str}).set_index(['role','a','b'])
    for role in ROLES:
        raw,prior,graph,pairs=load(role)
        scored,rep=source.describe(role,raw,prior.index,pairs,models)
        scored['direct']=[graph.has_edge(i,j) for i,j in scored.index]
        scored['role']=role; scored['group']=[prior.before.iloc[i] for i,j in scored.index]
        bridge_pairs={tuple(sorted(pair)) for pair in nx.bridges(graph)}
        scored['bridge']=[pair in bridge_pairs for pair in scored.index]
        selected=scored.reset_index().set_index(['role','a','b']); common=selected.index.intersection(old.index)
        if len(common):
            np.testing.assert_allclose(selected.loc[common,['p129','p132']],old.loc[common,['p129','p132']],atol=2e-6,equal_nan=True)
        audits.extend([dict(**r,agrees_with_180=len(common)) for r in rep]); results.append(scored.reset_index())
        print(role,len(pairs),int(scored.direct.sum()),int(scored.bridge.sum()),len(common),flush=True)
    pd.concat(results,ignore_index=True).to_csv(DEST/'hsu_visual.csv',index=False)
    pd.DataFrame(audits).to_csv(DEST/'visual_reproduction.csv',index=False)


if __name__=='__main__':
    main()
