"""Measure registered background structure without animal pixels, plus same-flank body evidence."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from experiments.hsu_reproduction.data import DATA
from experiments.graphs import META, OUT, ROOT
from experiments.lynx_flank_tokens import DEST as FUR

DEST = OUT/'183_lynx_camera_background'
HEIGHT, WIDTH = 6, 8


def block_image(rgb, mask):
    small = cv2.resize(rgb,(160,128),interpolation=cv2.INTER_AREA)
    animal = cv2.resize(mask.astype('f'),(160,128),interpolation=cv2.INTER_AREA)>0
    animal = cv2.dilate(animal.astype('uint8'),np.ones((7,7),np.uint8))>0
    image = small[8:104,16:144]
    free = ~animal[8:104,16:144]
    gray = cv2.cvtColor(image,cv2.COLOR_BGR2GRAY).astype('f')
    # Each descriptor uses only pixels in its own 16px square.
    cells = gray.reshape(HEIGHT,16,WIDTH,16).transpose(0,2,1,3)
    sample = cells.reshape(HEIGHT,WIDTH,8,2,8,2).mean(axis=(3,5)).reshape(HEIGHT,WIDTH,-1)
    sample -= sample.mean(axis=2,keepdims=True)
    norm = np.linalg.norm(sample,axis=2,keepdims=True)
    clear = free.reshape(HEIGHT,16,WIDTH,16).all(axis=(1,3))
    usable = clear & (norm[:,:,0]>=24)
    descriptors = np.where(usable[:,:,None],sample/np.maximum(norm,1e-10),0.).astype('f')
    lab = cv2.cvtColor(image,cv2.COLOR_BGR2LAB)
    hist = np.stack([np.bincount((u[free]//16).astype(int),minlength=16) for u in lab.transpose(2,0,1)])
    total = hist.sum()
    return descriptors,usable,np.sqrt(hist/max(total,1)).reshape(-1).astype('f')


def extract():
    raw_folder = json.loads((ROOT/'outputs/animal_sam_ablation/LynxID2025/segmentation_manifest.json').read_text())['root']
    folder = Path(raw_folder)
    records = {int(r['image_id']):r for r in json.loads((folder/'records.json').read_text())}
    ids = META.index[META.dataset.eq('LynxID2025')]
    def process(key):
        rec = records[key]
        if rec['status'] != 'sam_mask':
            return np.zeros((HEIGHT,WIDTH,64),'f'),np.zeros((HEIGHT,WIDTH),bool),np.zeros(48,'f')
        image = cv2.imread(str(DATA/META.at[key,'path']),cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        mask = cv2.imread(str(folder/rec['mask_path']),cv2.IMREAD_GRAYSCALE)>0
        assert image.shape[:2] == mask.shape == (rec['height'],rec['width'])
        return block_image(image,mask)
    with ThreadPoolExecutor(max_workers=8) as pool:
        result = list(pool.map(process,ids))
    desc,valid,lab = [np.stack(x) for x in zip(*result,strict=True)]
    np.savez(DEST/'background.npz',ids=ids,descriptors=desc.astype('float16'),valid=valid,color=lab.astype('float16'))
    pd.DataFrame({'image_id':ids,'usable_cells':valid.sum(axis=(1,2)),'mask':[records[x]['status']=='sam_mask' for x in ids]}).to_csv(DEST/'coverage.csv',index=False)
    print('segmented',sum(records[x]['status']=='sam_mask' for x in ids),'of',len(ids),'with at least eight cells',int((valid.sum(axis=(1,2))>=8).sum()),flush=True)
    fur = np.full((len(ids),len(ids)),np.nan,dtype='float16')
    for side in ('left','right'):
        positions = pd.read_csv(FUR/f'{side}_tokens.csv').set_index('image_id')
        encoded = np.load(FUR/f'{side}_matches.npy',mmap_mode='r')
        loc = ids.get_indexer(positions.index)
        assert loc.min()>=0 and positions.end.max()==len(encoded)
        good = (positions.end-positions.start).to_numpy()>=8
        directed = np.full((len(loc),len(loc)),np.nan,dtype='f')
        for i,(start,end) in enumerate(positions.itertuples(index=False,name=None)):
            if not good[i]:
                continue
            k = min(12,end-start)
            values = np.partition(encoded[start:end],-k,axis=0)[-k:].mean(axis=0)/127.5-1
            directed[i,good] = values[good]
        fur[np.ix_(loc,loc)] = np.minimum(directed,directed.T).astype('float16')
    np.save(DEST/'fur.npy',fur)
    print('ready',flush=True)


def appearance():
    folder = Path(json.loads((ROOT/'outputs/animal_sam_ablation/LynxID2025/segmentation_manifest.json').read_text())['root'])
    records = {int(r['image_id']):r for r in json.loads((folder/'records.json').read_text())}
    ids = META.index[META.dataset.eq('LynxID2025')]
    def one(key):
        image = cv2.imread(str(DATA/META.at[key,'path']),cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        rec = records[key]
        if rec['status'] != 'sam_mask':
            return np.zeros(50,'f'),np.zeros(256,'f'),[np.nan]*4
        mask = cv2.imread(str(folder/rec['mask_path']),0)>0
        small = cv2.resize(image,(160,128),interpolation=cv2.INTER_AREA)
        a = cv2.resize(mask.astype('f'),(160,128),interpolation=cv2.INTER_AREA)
        interior = cv2.erode((a>=.999).astype('uint8'),np.ones((5,5),np.uint8))>0
        exterior = cv2.dilate((a>0).astype('uint8'),np.ones((7,7),np.uint8))==0
        outside = small[exterior].max(axis=1)
        dark = np.mean(outside<=10) if len(outside) else np.nan
        # Tone statistics see no spatial arrangement and use only eroded body pixels.
        shape = cv2.resize(mask.astype('f'),(16,16),interpolation=cv2.INTER_AREA).flatten()
        if interior.sum()<16:
            return np.zeros(50,'f'),shape,[dark,np.nan,exterior.mean(),interior.mean()]
        pixels = cv2.GaussianBlur(small,(5,5),.9)
        lab = cv2.cvtColor(pixels,cv2.COLOR_BGR2LAB)[interior]
        values = [np.bincount(lab[:,0]//16,minlength=16)]
        for plane in lab[:,1:].T:
            values.append(np.bincount(np.clip((plane.astype(int)-96)//4,0,15),minlength=16))
        ir = np.ptp(pixels[interior].astype(int),axis=1)<=4
        values.append(np.bincount(ir.astype(int),minlength=2))
        tones = np.sqrt(np.concatenate(values)/(4*len(lab))).astype('f')
        return tones,shape,[dark,ir.mean(),exterior.mean(),interior.mean()]
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(one,ids))
    tone,shape,diagnostic = [np.stack(x) for x in zip(*results,strict=True)]
    np.savez(DEST/'appearance.npz',ids=ids,tone=tone,shape=shape)
    stats = pd.DataFrame(diagnostic,columns=['dark_fraction','near_gray_body','exterior_area','body_area'],index=ids)
    stats.to_csv(DEST/'image_appearance.csv')
    print(stats.describe().round(4).to_string(),flush=True)


def matrices():
    import torch

    with np.load(DEST/'background.npz') as raw:
        ids = pd.Index(raw['ids'])
        dev = 'cuda' if torch.cuda.is_available() else 'cpu'
        desc = torch.as_tensor(raw['descriptors'], device=dev).float()
        mask = torch.as_tensor(raw['valid'], device=dev).float()
        color = torch.as_tensor(raw['color'], device=dev).float()
    def compare(i,j):
        left,right = desc[:,i,j],desc
        other_i = slice(None) if i==slice(None) else slice(1,None)
        other_j = slice(None) if j==slice(None) else slice(1,None)
        right=right[:,other_i,other_j]
        weights=(mask[:,i,j].flatten(1)@mask[:,other_i,other_j].flatten(1).T)
        sim = left.flatten(1)@right.flatten(1).T / weights.clamp_min(1)
        return torch.where(weights>=8,sim,torch.nan)
    aligned = compare(slice(None),slice(None))
    horizontal = compare(slice(None),slice(None,-1))
    vertical = compare(slice(None,-1),slice(None))
    shifts = torch.stack([horizontal,horizontal.T,vertical,vertical.T])
    # Require support for all four shifted comparisons.
    benefit = aligned - torch.amax(shifts,dim=0)
    colors = color@color.T
    with np.load(DEST/'appearance.npz') as data:
        assert np.array_equal(data['ids'],ids)
        tone = torch.as_tensor(data['tone'], device=dev)
        shape = torch.as_tensor(data['shape'], device=dev)
    mass = shape.square().sum(axis=1)
    overlap=shape@shape.T
    jaccard = overlap/(mass[:,None]+mass[None,:]-overlap).clamp_min(.01)
    tone_valid = tone.square().sum(axis=1)>.99
    both = tone_valid[:,None]&tone_valid[None,:]
    return ids,{'aligned':aligned.cpu().numpy(),'advantage':benefit.cpu().numpy(),'color':colors.cpu().numpy(),
                'tone':torch.where(both,tone@tone.T,torch.nan).cpu().numpy(),
                'shape':torch.where(both,jaccard,torch.nan).cpu().numpy(),
                'fur':np.load(DEST/'fur.npy',mmap_mode='r')}


if __name__ == '__main__':
    args = argparse.ArgumentParser()
    args.add_argument('stage',choices=['background','appearance'],default='background',nargs='?')
    cv2.setNumThreads(1)
    appearance() if args.parse_args().stage=='appearance' else extract()
