"""Check texture separately under the SIFT and ALIKED alignments, and measure their agreement."""
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from experiments import lizard_registered_texture as texture
from experiments.lizard_recapture_evaluate import masks_for
from visual import ROLES, load

DEST=Path(__file__).resolve().parent


def one(d,i,j,n,mask,images,library):
    ix=n*i-i*(i+1)//2+j-i-1
    p,q=d['matches'][d['offsets'][ix]:d['offsets'][ix+1],1:].T
    a,b=d['keypoints'][i,p],d['keypoints'][j,q]
    def interior(x,k):
        u,v=np.clip(np.rint(x).astype(int),0,511).T
        return mask[k][0][v,u].astype(bool)
    keep=interior(a,i)&interior(b,j)
    aligned=texture.landmarks(a[keep],b[keep])
    if aligned is None:
        return None,dict.fromkeys(texture.FIELDS,np.nan)
    fields=texture.directions(library,images[i],images[j],*aligned)
    return aligned,dict(zip(texture.FIELDS,fields,strict=True))


def overlap(first,second,mask):
    if first is None or second is None:
        return 0,np.nan,np.nan
    support=[]
    for _,points,_ in (first,second):
        hull=cv2.convexHull(np.rint(points).astype(np.int32))
        region=np.zeros((512,512),dtype=np.uint8)
        cv2.fillConvexPoly(region,hull,1)
        support.append(region)
    y,x=np.where((support[0]&support[1]&mask[0].astype(bool))[::4,::4]); x,y=4*x,4*y
    if not len(x):
        return 0,np.nan,np.nan
    xy=np.column_stack([x,y,np.ones(len(x))]); p=xy@first[0].T; q=xy@second[0].T
    on=np.ones(len(x),bool)
    for v in (p,q):
        a,b=np.rint(v).astype(int).T
        inside=(a>=0)&(a<512)&(b>=0)&(b<512)
        on&=inside&mask[1][np.clip(b,0,511),np.clip(a,0,511)].astype(bool)
    err=np.linalg.norm(p[on]-q[on],axis=1)
    return (len(err),*np.quantile(err,[.5,.9])) if len(err) else (0,np.nan,np.nan)


def main():
    library=texture.library(); cv2.setNumThreads(1); cv2.setRNGSeed(129); rows=[]
    for role in ROLES:
        raw,prior,_,pairs=load(role); members=sorted({i for pair in pairs for i in pair}); keys=prior.index[members]
        mask=dict(zip(members,masks_for(role,keys),strict=True)); images=dict(zip(members,texture.photos(role,keys),strict=True))
        for i,j in sorted(pairs):
            info=dict(role=role,a=prior.index[i],b=prior.index[j]); fits=[]
            for det in ('aliked','sift'):
                fitted,scores=one(raw[det],i,j,len(prior),mask,images,library)
                fits.append(fitted); info.update({f'{det}_{k}':v for k,v in scores.items()})
            n,q50,q90=overlap(*fits,(mask[i][0],mask[j][0])); rows.append(dict(**info,common_hull_sites=n,warp_difference_median=q50,warp_difference_p90=q90))
    pd.DataFrame(rows).to_csv(DEST/'independent_registrations.csv',index=False)
    print(len(rows),'HSU pairs independently registered by both detectors')


if __name__=='__main__':
    main()
