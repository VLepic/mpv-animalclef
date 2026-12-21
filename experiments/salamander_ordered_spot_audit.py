"""Reproduce synthetic transforms and expose the components underlying selected test pairs."""
import argparse
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.spatial.distance import squareform

from experiments.salamander_ordered_spots import DEST,FIELDS


def native(folder,spots,offsets,pairs=None):
    spots.astype('float32').tofile(folder/'spots')
    offsets.astype('int32').tofile(folder/'offsets')
    exe=folder/'align'
    subprocess.run(['g++','-std=c++17','-O3','-fopenmp',str(DEST/'align.cpp'),'-o',str(exe)],check=True)
    args=[str(exe),str(len(offsets)-1),str(folder)]
    if pairs is not None:
        np.savetxt(folder/'which',pairs,fmt='%i')
        args.append(str(folder/'which'))
    subprocess.run(args,check=True)


def synthetic():
    with np.load(DEST/'islands.npz') as data:
        ids,xy,offsets=data['ids'],data['islands'],data['offsets']
    rng=np.random.default_rng(187)
    all_spots=[]
    keys=[]
    for i in rng.choice(np.flatnonzero(np.diff(offsets)>=8),32,replace=False):
        source=xy[offsets[i]:offsets[i+1]].copy()
        reversed_=source[::-1].copy()
        reversed_[:,:2]=1-reversed_[:,:2]
        reversed_[:,6:]=reversed_[:,6:][:,::-1]
        transformed=source.copy()
        transformed[:,0]=.94*source[:,0]+.03
        transformed[:,1]=.90*source[:,1]+.045
        transformed[:,2]*=.9
        transformed[:,3:5]*=np.sqrt(.9)
        shuffle=source.copy()
        permutation=rng.permutation(len(source))
        shuffle[:,1:]=source[permutation,1:]
        all_spots.extend((source,reversed_,transformed,shuffle))
        keys.append(ids[i])
    ofs=np.r_[0,np.cumsum(list(map(len,all_spots)))]
    with TemporaryDirectory() as name:
        folder=Path(name)
        native(folder,np.concatenate(all_spots),ofs)
        x=np.fromfile(folder/'results','float32').reshape(-1,len(FIELDS))
    lookup=squareform(np.arange(len(x),dtype=int))
    records=[]
    for i,key in enumerate(keys):
        for j,label in enumerate(('reversed','scaled','permuted'),1):
            values=x[lookup[4*i,4*i+j]]
            records.append(dict(image_id=key,transform=label,**dict(zip(FIELDS,values,strict=True))))
    out=pd.DataFrame(records)
    out.to_csv(DEST/'synthetic.csv',index=False)
    score=out.pivot(index='image_id',columns='transform',values='normalized')
    assert (score.reversed>.999).all() and (score.scaled>score.permuted).all()


def explain():
    with np.load(DEST/'islands.npz') as data:
        ids,xy,offsets=pd.Index(data['ids']),data['islands'],data['offsets']
    added=pd.read_csv(DEST/'added_pairs.csv.gz')
    # Include every test proposal plus all pooled novel outcomes from the primary branch on labelled panels.
    pairs=added[(added.panel=='test')|((added.method=='joint') & added.known)][['a','b']].drop_duplicates()
    external=pd.read_csv(DEST/'test_external_pairs.csv.gz').query("method=='joint'")[['a','b']].copy()
    external[['a','b']]=np.sort(external[['a','b']].to_numpy(),axis=1)
    pairs=pd.concat([pairs,external],ignore_index=True).drop_duplicates()
    indices=np.stack([ids.get_indexer(pairs[c]) for c in ['a','b']],axis=1)
    assert (indices>=0).all()
    with TemporaryDirectory() as name:
        folder=Path(name)
        native(folder,xy,offsets,indices)
        links=pd.read_csv(folder/'correspondences',sep=' ',header=None,
            names=['i','j','first_spot','second_spot','strength','alignment'])
    for side,letter,order in [('a','i','first_spot'),('b','j','second_spot')]:
        k=links[letter].to_numpy(dtype=int)
        where=offsets[k]+links[order].to_numpy(dtype=int)
        links[side]=ids[k]
        links[side+'_long']=xy[where,0]
        links[side+'_lateral']=xy[where,1]
        links[side+'_pixels']=xy[where,2]
    links['strong']=links.strength.ge(.50)
    links.to_csv(DEST/'correspondences.csv.gz',index=False)
    print(len(pairs),'pairs',len(links),'matches',int(links.strong.sum()),'strong',flush=True)


def example_plot():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import ConnectionPatch
    additions=pd.read_csv(DEST/'added_pairs.csv.gz')
    fresh=additions.query("method=='joint' and stage==146")
    success=fresh[(fresh.panel=='holdout')&fresh.correct.eq(True)].iloc[0]
    failure=fresh[(fresh.panel=='new0')&fresh.correct.eq(False)].sort_values(['a','b']).iloc[0]
    external=pd.read_csv(DEST/'test_external_pairs.csv.gz').query("method=='joint' and stage==146").iloc[0]
    examples=[(success,'Holdout · stejný mlok'),(failure,'Nový panel 0 · různí mloci'),(external,'Soutěž · identita neznámá')]
    links=pd.read_csv(DEST/'correspondences.csv.gz')
    with np.load(DEST/'ribbons.npz') as data:
        ids=pd.Index(data['ids'])
        maps=data['images']
    fig,axes=plt.subplots(2,3,figsize=(11.2,2.8),layout='constrained')
    for col,(pair,title) in enumerate(examples):
        left,right=sorted([int(pair.a),int(pair.b)])
        matched=links[(links.a==left)&(links.b==right)].sort_values('first_spot')
        flip=matched.second_spot.iloc[-1]<matched.second_spot.iloc[0]
        strong=matched[matched.strong].sort_values('strength',ascending=False).head(6)
        for row,key in enumerate((left,right)):
            ax=axes[row,col]
            img=maps[ids.get_loc(key)]
            if row and flip:
                img=img[::-1,::-1]
            ax.imshow(img.T,origin='lower',extent=(0,1,0,1),aspect='auto',cmap='YlGn',vmin=0,vmax=1)
            ax.set(xticks=[],yticks=[],ylabel=str(key))
            if row==0: ax.set_title(title,fontsize=10)
        for r in strong.itertuples():
            first=(r.a_long,r.a_lateral)
            second=(1-r.b_long,1-r.b_lateral) if flip else (r.b_long,r.b_lateral)
            for row,point in enumerate((first,second)):
                axes[row,col].scatter(*point,s=15,facecolors='none',edgecolors='#a62144',linewidths=.85)
            conn=ConnectionPatch(first,second,'data','data',axesA=axes[0,col],axesB=axes[1,col],
                                 linewidth=.6,color='#a62144',alpha=.55)
            fig.add_artist(conn)
    fig.savefig(DEST/'priklady.png',dpi=180)
    plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['synthetic','explain','plot'])
    {'synthetic':synthetic,'explain':explain,'plot':example_plot}[parser.parse_args().stage]()
