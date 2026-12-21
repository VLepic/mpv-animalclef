"""Frozen physical ordering and leave-group-identity-out calibration for anchor-only splits."""
from functools import lru_cache
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import squareform
from scipy.stats import rankdata

from experiments.graphs import META,OUT
from experiments.local_reference import load

DEST=Path(__file__).resolve().parent
UNION=OUT/'196_salamander_capture_alignment/transfer_input_edges.csv.gz'


def seed(value):
    return int.from_bytes(hashlib.sha256(str(value).encode()).digest()[:4],'little')


class Evidence:
    def __init__(self):
        edges=pd.read_csv(UNION).query("rule=='union'")
        self.neighbors={}
        for a,b in edges[['a','b']].itertuples(index=False,name=None):
            self.neighbors.setdefault(a,set()).add(b); self.neighbors.setdefault(b,set()).add(a)
        with np.load(OUT/'187_salamander_ordered_spots/alignments.npz') as data:
            self.ids=pd.Index(data['ids'])
            pigment=squareform(data['values'][:,1])
        rows,counts,_=load()
        pos=rows.index.get_indexer(self.ids)
        self.count=counts[np.ix_(pos,pos)]
        with np.load(OUT/'158_salamander_bilateral_pores/similarities.npz') as data:
            assert np.array_equal(data['ids'],self.ids)
            pores=np.minimum(data['right_weaker'],data['left_weaker'])
            pores[(data['right_valid']<.5)|(data['left_valid']<.5)]=-1
        self.score=np.zeros_like(pigment,dtype='float32')
        for x in (self.count,pigment,pores):
            vals=x.astype('f')
            np.fill_diagonal(vals,-np.inf)
            tail=rankdata(-vals,axis=1,method='max')/len(vals)
            self.score-=np.log(np.maximum(tail,tail.T)).astype('f')/3
        self.truth=META.identity.loc[self.ids].to_numpy()
        self.byname={n:self.ids.get_indexer(idx) for n,idx in META.loc[self.ids].dropna(subset=['identity']).groupby('identity').groups.items()}
        self.rank_pair=np.argsort(-self.score[np.triu_indices(len(self.ids),1)],kind='stable')
        self.pa,self.pb=np.triu_indices(len(self.ids),1)
        self.pa=self.pa[self.rank_pair]; self.pb=self.pb[self.rank_pair]
        keep=(pd.notna(self.truth[self.pa])&pd.notna(self.truth[self.pb])&(self.count[self.pa,self.pb]>=24))
        self.pa,self.pb=self.pa[keep],self.pb[keep]

    def names(self,group,panel,mode):
        excluded=set(group if mode=='group' else panel)
        names={};conflict=False; direct=[]
        for q in group:
            refs=self.neighbors.get(q,set())-excluded
            labels={META.at[r,'identity'] for r in refs if pd.notna(META.at[r,'identity'])}
            if mode.startswith('open'):
                labels={x for x in labels if seed(x)%2==int(mode[-1])}
            if len(labels)>1:conflict=True
            if len(labels)==1:names[q]=labels.pop()
            direct.extend((q,p) for p in self.neighbors.get(q,set()) if p>q and p in group)
        return names,direct,conflict

    @lru_cache(maxsize=1024)
    def repeat_threshold(self,excluded):
        valid=~np.isin(self.truth[self.pa],excluded)&~np.isin(self.truth[self.pb],excluded)
        a,b=self.pa[valid],self.pb[valid]
        same=self.truth[a]==self.truth[b]
        scores=self.score[a,b]
        covered=np.zeros(len(a),int)
        covered[same]=~pd.Series(self.truth[a[same]]).duplicated().to_numpy()
        good=np.cumsum(same); counts=np.arange(1,len(a)+1)
        allowed=np.flatnonzero((good>=.995*counts)&(np.cumsum(covered)>=5)&np.r_[scores[:-1]!=scores[1:],True])
        if not len(allowed):return np.inf,0,0
        k=max(allowed,key=lambda x:(good[x],good[x]/counts[x],scores[x]))
        return float(scores[k]),int(good[k]),int(counts[k])

    @lru_cache(maxsize=4096)
    def calibration_samples(self,excluded,size,core):
        # A true repeat has one same-name photo among the anonymous remainder.
        # Each synthetic core contains real different photos of one held-out name.
        all_names=sorted(set(self.byname)-set(excluded))
        allow=np.concatenate([self.byname[n] for n in all_names])
        repeated=[n for n in all_names if len(self.byname[n])>core]
        if len(repeated)<5:return np.array([]),np.array([])
        size=max(1,size)
        rng=np.random.default_rng(seed(('cal198',size,core)))
        pos=[];neg=[]
        for n in repeated:
            members=self.byname[n]
            remainder=allow[self.truth[allow]!=n]
            for i in range(8):
                select=rng.choice(members,core+1,replace=False)
                strengths=self.score[select[:-1]].max(0)
                distractors=remainder
                if i%2:
                    best=max(size,len(remainder)//5)
                    distractors=remainder[np.argpartition(-strengths[remainder],best-1)[:best]]
                distractors=rng.choice(distractors,size,replace=False)
                neg.append(strengths[distractors].max())
                pos.append(max(strengths[select[-1]],strengths[distractors[:-1]].max(initial=0)))
        return np.asarray(pos),np.asarray(neg)

    def cut(self,ids,names,direct,excluded,expanded=True):
        names_set=sorted(set(names.values()))
        if len(names_set)!=2:
            return {},{}
        g=self.ids.get_indexer(ids);assert g.min()>=0
        n=len(ids);pos={v:k for k,v in enumerate(ids)}
        graph=np.eye(n,dtype=bool)
        for a,b in direct:graph[pos[a],pos[b]]=graph[pos[b],pos[a]]=True
        t,correct,total=self.repeat_threshold(excluded)
        matrix=self.score[np.ix_(g,g)]
        counts=self.count[np.ix_(g,g)]
        if expanded:graph|=(matrix>=t)&(counts>=24)
        _,codes=connected_components(graph,directed=False)
        core={}
        for label in names_set:
            components={codes[pos[k]] for k,v in names.items() if v==label}
            members=np.flatnonzero(np.isin(codes,list(components)))
            # Every propagated member has to be directly linked to a named photo.
            seeds=[pos[k] for k,v in names.items() if v==label]
            if not graph[np.ix_(members,seeds)].any(1).all():return {},dict(reason='unverified_chain')
            core[label]=members
        a,b=names_set
        if set(core[a])&set(core[b]):return {},dict(reason='overlapping_names')
        un=np.setdiff1d(np.arange(n),np.r_[core[a],core[b]])
        if not len(un):return {},dict(reason='already_fully_named')
        detail=dict(reason='evaluated',remainder=len(un),repeat_cut=t,repeat_correct=correct,repeat_total=total)
        strength={};status={}
        for k,name in enumerate(names_set):
            c=core[name]
            scores=matrix[np.ix_(c,un)].max(0)
            s=float(scores.max())
            positive,negative=self.calibration_samples(excluded,len(un),len(c))
            lo=float(np.quantile(positive,.10)) if len(positive) else np.nan
            hi=float(np.quantile(negative,.95)) if len(negative) else np.nan
            strength[name]=s
            status[name]='weak' if s<=lo and s<hi else 'strong' if s>=hi else 'uncertain'
            detail.update({f'name{k}':name,f'core{k}':' '.join(str(ids[i]) for i in c),f'score{k}':s,
                           f'best{k}':ids[un[scores.argmax()]],f'weak{k}':lo,f'strong{k}':hi,
                           f'status{k}':status[name],f'episodes{k}':len(positive),
                           f'negative_at_least{k}':np.mean(negative>=s) if len(negative) else np.nan,
                           f'positive_at_most{k}':np.mean(positive<=s) if len(positive) else np.nan})
        weak=[k for k in names_set if status[k]=='weak']
        accepted=weak if len(weak)==2 or (len(weak)==1 and 'strong' in status.values()) else []
        forced=[] if strength[a]==strength[b] else [min(names_set,key=strength.get)]
        choices={}
        for rule,selected in [('calibrated',accepted),('weaker',forced),('both',names_set)]:
            parts=np.zeros(n,dtype=int)
            for i,label in enumerate(selected,1):parts[core[label]]=i
            choices[rule]=parts
        return choices,detail
