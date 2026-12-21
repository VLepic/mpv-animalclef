"""Estimate turtle view from the head crop and its location inside the body crop."""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiments.graphs import ROOT
from experiments.turtle_cross_side_heads import DEST, HIST, SIDES
from experiments.turtle_scute_data import sources

def gradients(image):
    dy,dx=np.gradient(image.astype(np.float32))
    direction=(np.arctan2(dy,dx) % np.pi)*9/np.pi
    floor=np.floor(direction).astype(int)
    fraction=direction-floor
    y,x=np.indices(image.shape)
    cell=(y//8)*6+x//8
    mag=np.hypot(dx,dy)
    bins=np.bincount((cell*9+floor%9).ravel(),weights=(mag*(1-fraction)).ravel(),minlength=324)
    bins+=np.bincount((cell*9+(floor+1)%9).ravel(),weights=(mag*fraction).ravel(),minlength=324)
    cells=bins.reshape(6,6,9)
    blocks=np.concatenate([cells[a:a+5,b:b+5] for a,b in [(0,0),(0,1),(1,0),(1,1)]],axis=2)
    blocks/=np.maximum(1e-8,np.linalg.norm(blocks,axis=2,keepdims=True))
    return blocks.ravel()


def describe(record):
    path,body=record
    with np.load(ROOT/path) as data:
        rgb=data['color']
        mask=data['mask'].astype(np.uint8)
        head=json.loads(str(data['record']))
    assert head['valid'] and int(body['image_id'])==head['image_id']
    x0,y0,x1,y1=head['box']
    bx,by,ex,ey=body['crop_box']
    w,h=max(1,ex-bx),max(1,ey-by)
    cx=((x0+x1)/2-bx)/w-.5
    cy=((y0+y1)/2-by)/h-.5
    geom=np.array([cx,cy,(x1-x0)/w,(y1-y0)/h,np.log(w/h),float(body['status']=='sam_mask')],np.float32)
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    gray=cv2.resize(gray,(48,48),interpolation=cv2.INTER_AREA)
    mask=cv2.resize(mask,(48,48),interpolation=cv2.INTER_NEAREST)>0
    values=gray[mask].astype(float)
    if len(values):
        gray=np.where(mask,np.clip(128+40*(gray.astype(float)-values.mean())/max(8,values.std()),1,255),0).astype(np.uint8)
    views=[]
    for flip in (False,True):
        im=np.ascontiguousarray(gray[:,::-1] if flip else gray)
        shape=im>0
        geo=geom.copy()
        if flip:
            geo[0]*=-1
        feature=np.concatenate([gradients(im),cv2.resize(im,(8,8),interpolation=cv2.INTER_AREA).ravel()/255.,
                                cv2.resize(shape.astype(float),(8,8),interpolation=cv2.INTER_AREA).ravel(),geo])
        views.append(feature.astype(np.float32))
    return np.stack(views)


def main():
    cv2.setNumThreads(1)
    rows=pd.read_csv(HIST/'photo_roles.csv').set_index('image_id')
    rows=rows[rows.valid].copy()
    layout=json.loads((ROOT/'outputs/animal_sam_ablation/SeaTurtleID2022/segmentation_manifest.json').read_text())
    bodies={int(x['image_id']):x for x in json.loads((Path(layout['root'])/'records.json').read_text())}
    with ThreadPoolExecutor(max_workers=5) as pool:
        x=np.stack(list(pool.map(describe,((r.path,bodies[r.Index]) for r in rows.itertuples()))))
    side=rows.orientation.map(SIDES)
    train=rows.role.eq('gallery') & side.notna()
    swap={'left':'right','right':'left','other':'other'}
    labels=np.r_[side[train],side[train].map(swap)]
    inputs=np.concatenate([x[train,0],x[train,1]])
    clf=make_pipeline(StandardScaler(),LogisticRegression(C=.012,max_iter=500)).fit(inputs,labels)
    order=pd.Index(clf.classes_)
    restored=order.get_indexer([swap[k] for k in order])
    p=(clf.predict_proba(x[:,0])+clf.predict_proba(x[:,1])[:,restored])/2
    assert np.allclose(p.sum(1),1)
    out=pd.DataFrame(p,index=rows.index,columns=order)
    out.to_csv(DEST/'side_probabilities.csv')
    joblib.dump(clf,DEST/'side_model.joblib')
    _,panels=sources()
    targets={k:v.index for k,v in panels.items() if k not in ('fit','test')}
    targets['epoch']=rows.index[rows.role=='epoch']
    reports=[]
    for name,ids in targets.items():
        keys=ids.intersection(side.dropna().index)
        y=side.loc[keys]
        guess=out.loc[keys].idxmax(axis=1)
        high=out.loc[keys].max(axis=1)>=.8
        reports.append(dict(panel=name,known=len(y),accuracy=accuracy_score(y,guess),balanced=balanced_accuracy_score(y,guess),
                            logloss=log_loss(y,out.loc[keys,order],labels=order),
                            confident=high.sum(),high_accuracy=accuracy_score(y[high],guess[high]) if high.any() else np.nan))
    pd.DataFrame(reports).to_csv(DEST/'side_accuracy.csv',index=False)
    print(pd.DataFrame(reports).to_string(index=False),flush=True)


if __name__=='__main__':
    main()
