"""Describe the masked surroundings of salamanders photographed on the same day."""
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from experiments.post40.salamanders import RECORDS, SEG
from experiments.graphs import META, OUT

DEST = OUT/'69_capture_scene'
DATA = Path('/data/animal-clef-26-zcu-fav')


def color_distribution(lab, valid):
    hist = cv2.calcHist([lab],[0,1,2],valid.astype('uint8'),[8,8,8],[0,256,0,256,0,256]).ravel()
    return np.sqrt(hist/max(1.,hist.sum()))


def capture(i):
    cv2.setNumThreads(1)
    im = cv2.imread(str(DATA/META.at[i,'path']))
    mask = cv2.imread(str(SEG/RECORDS[i]['mask_path']),0)
    assert mask.shape == im.shape[:2]
    ratio = 480/max(mask.shape)
    size = tuple(max(1,round(n*ratio)) for n in mask.shape[::-1])
    image = cv2.resize(im,size,interpolation=cv2.INTER_AREA)
    animal = cv2.resize(mask,size,interpolation=cv2.INTER_NEAREST)>0
    dilation = lambda r: cv2.dilate(animal.astype('uint8'),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(r,r)))>0
    valid = ~dilation(17)
    ring = valid & dilation(85)
    gray = cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    lab = cv2.cvtColor(image,cv2.COLOR_BGR2LAB)
    hists = [color_distribution(lab,valid),color_distribution(lab,ring)]
    safe = cv2.erode(valid.astype('uint8'),np.ones((7,7),dtype='uint8'))
    points,descs = cv2.SIFT_create(nfeatures=320,contrastThreshold=.015).detectAndCompute(gray,safe*255)
    # Keep every descriptor patch outside the animal mask.
    dist = cv2.distanceTransform(valid.astype('uint8'),cv2.DIST_L2,5)
    ok = [j for j,k in enumerate(points) if dist[round(k.pt[1]),round(k.pt[0])]>=2.5*k.size]
    pts = np.float32([points[k].pt for k in ok]).reshape(-1,2)
    desc = descs[ok].astype(np.uint8) if ok else np.empty((0,128),np.uint8)
    gray96 = cv2.resize(gray,(96,96),interpolation=cv2.INTER_AREA)
    mask96 = cv2.resize(valid.astype('f'),(96,96),interpolation=cv2.INTER_AREA)>.95
    return i,np.stack(hists),pts,desc,gray96,mask96,np.array(size)


def agreement(one,two):
    h1,x,d,im,m,sz1 = one
    h2,y,e,jm,n,sz2 = two
    features = list((h1*h2).sum(axis=1))
    result = np.zeros(7)
    if min(len(x),len(y))>=4:
        matcher = cv2.BFMatcher()
        d,e = d.astype('f'),e.astype('f')
        fwd = matcher.knnMatch(d,e,k=2)
        rev = matcher.knnMatch(e,d,k=2)
        back = {p.queryIdx:p.trainIdx for p,q in rev if p.distance<.82*q.distance}
        pairs = [(p.queryIdx,p.trainIdx) for p,q in fwd if p.distance<.82*q.distance and back.get(p.trainIdx)==p.queryIdx]
        result[0] = np.log1p(len(pairs))
        if len(pairs)>=4:
            a,b = np.array(pairs).T
            affine,inliers = cv2.estimateAffinePartial2D(x[a],y[b],method=cv2.RANSAC,ransacReprojThreshold=3,maxIters=1000)
            if affine is not None and .35<=np.linalg.norm(affine[:,0])<=2.8:
                used = inliers.ravel().astype(bool)
                k = int(used.sum())
                cover = min(cv2.contourArea(cv2.convexHull(x[a[used]]))/np.prod(sz1),
                            cv2.contourArea(cv2.convexHull(y[b[used]]))/np.prod(sz2))
                result[1:4] = np.log1p(k),k/len(a),np.sqrt(cover)
                # Transfer the fitted transformation to the two downsampled grayscale images.
                aug = np.vstack((affine,[0,0,1]))
                trans = (np.diag([96/sz2[0],96/sz2[1],1])@aug@np.diag([sz1[0]/96,sz1[1]/96,1]))[:2]
                shared = n & (cv2.warpAffine(m.astype('uint8'),trans,(96,96),flags=cv2.INTER_NEAREST)>0)
                if shared.sum()>=100 and k>=4:
                    u = cv2.warpAffine(im.astype('f'),trans,(96,96))[shared]
                    v = jm[shared].astype('f')
                    result[4] = shared.mean()
                    result[5] = np.mean((u-u.mean())*(v-v.mean()))/max(1.,u.std()*v.std())
                    result[6] = 1.-np.mean(np.abs(u-v))/255
    return features+list(result)


SCENE = ['global_color','ring_color','matches','inliers','inlier_fraction','coverage','overlap','correlation','photometric']


def main():
    rows = META[META.dataset.eq('SalamanderID2025')]
    with ProcessPoolExecutor(5) as pool:
        bank = {i:vals for i,*vals in pool.map(capture,rows.index,chunksize=8)}
    records=[]
    cv2.setNumThreads(1)
    cv2.setRNGSeed(69)
    for (split,day),group in rows.dropna(subset=['date']).groupby(['split','date']):
        for a,b in combinations(group.index,2):
            records.append([a,b,split,day,*agreement(bank[a],bank[b])])
    table=pd.DataFrame(records,columns=['a','b','split','day',*SCENE])
    table.to_csv(DEST/'scene_pairs.csv',index=False)
    print(table.groupby('split').size(),flush=True)


if __name__ == '__main__':
    main()
