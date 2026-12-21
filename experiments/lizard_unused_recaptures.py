"""Rebuild two deployment-sized panels for the frozen lizard rules using unused captures."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from io import BytesIO
import json
from pathlib import Path
from zlib import crc32

import cv2
import numpy as np
import pandas as pd
import torch

from experiments.hsu_lizard_matching import CONFIDENCE, COUNT_CONFIDENCE, OUTPUT, score, square_image
from experiments import lizard_alignment_features as alignment
from experiments import lizard_population_geometry as geometry
from experiments import lizard_population_spots as spots
from experiments import lizard_registered_texture as texture
from experiments.lizard_recapture_data import CACHE, OUT, archive_members, catalog, crop, fetch, panel_rows
from experiments.lizard_recapture_matches import load_image

DEST = OUT/'176_lizard_unused_recaptures'
ROLES = ('natural176','texas176')
RESERVE = 'other176'


def inventory():
    raw = fetch(params={'datasetVersionNumber':4,'filename':'curt_metadata.csv'}).content
    expected = json.loads((DEST/'source.json').read_text())['metadata_crc32']
    assert f'{crc32(raw):08x}' == expected
    metadata = pd.read_csv(BytesIO(raw))
    selected = metadata.id.str.fullmatch(r'C\d+')
    assert len(metadata) == 4619 and selected.sum() == 4531 and metadata.id.nunique() == 1009
    reserved = metadata.loc[~selected].groupby('id').agg(photos=('path','size'), dates=('date','nunique'))
    reserved['upper_case_also_present'] = [name != name.upper() and name.upper() in set(metadata.id) for name in reserved.index]
    used = pd.concat([pd.read_csv(x) for x in [OUT/'90_lizard_recaptures/photos.csv',OUT/'91_lizard_supervised_lora/training_photos.csv',
                                               OUT/'130_lizard_new_recaptures/photos.csv']])
    reserved['casefold_matches_in_prior_experiments'] = [int(used.identity.str.casefold().eq(k.casefold()).sum()) for k in reserved.index]
    reserved['other_casefold_equivalents_in_full_catalog'] = [int(metadata.loc[metadata.id.str.casefold().eq(k.casefold()),'id'].nunique()-1)
                                                            for k in reserved.index]
    assert not reserved.casefold_matches_in_prior_experiments.any() and not reserved.other_casefold_equivalents_in_full_catalog.any()
    reserved.to_csv(DEST/'excluded_codes.csv')
    print('raw metadata',len(metadata),'excluded labels',len(reserved),'excluded photos',int(reserved.photos.sum()),flush=True)


def reserve():
    members = archive_members()
    raw = fetch(params={'datasetVersionNumber':4,'filename':'curt_metadata.csv'}).content
    assert crc32(raw) == members['curt_metadata.csv'].CRC
    meta = pd.read_csv(BytesIO(raw)).rename(columns={'id':'identity'})
    other = meta.loc[~meta.identity.str.fullmatch(r'C\d+')].copy()
    other['source'] = other.path.map(lambda p: str(Path('images-segmented').joinpath(*Path(p).parts[-2:]).with_suffix('.png')))
    rows = panel_rows(RESERVE,other.sample(frac=1,random_state=176),members)
    rows['origin'] = np.where(rows.identity.str.lower().str.startswith('unknown'),'unknown_code','other_code')
    assert len(rows)==88 and rows.identity.nunique()==20 and not rows.duplicated(['identity','date']).any()
    main = pd.read_csv(DEST/'photos.csv',dtype={'crc32':str})
    main = main.loc[main.role != RESERVE]
    past = pd.concat([pd.read_csv(x,dtype={'crc32':str}) for x in
                      [OUT/'90_lizard_recaptures/photos.csv', OUT/'91_lizard_supervised_lora/training_photos.csv',
                       OUT/'130_lizard_new_recaptures/photos.csv']] + [main])
    assert rows.crc32.is_unique and set(rows.crc32).isdisjoint(past.crc32)
    assert set(rows.source).isdisjoint(past.source) and set(rows.identity).isdisjoint(past.identity)
    with ThreadPoolExecutor(max_workers=8) as pool:
        for _ in pool.map(crop,rows.itertuples(index=False)):
            pass
    for key in rows.image_id:
        assert cv2.imread(str(CACHE/(key+'.png')),cv2.IMREAD_UNCHANGED).shape == (512,512,4)
    tmp = DEST/'photos.tmp'
    pd.concat([main,rows],ignore_index=True).to_csv(tmp,index=False)
    tmp.replace(DEST/'photos.csv')
    print('independently labelled reserve',len(rows),rows.identity.nunique(),flush=True)


def check_pixels():
    files = [OUT/'90_lizard_recaptures/photos.csv',OUT/'91_lizard_supervised_lora/training_photos.csv',
             OUT/'130_lizard_new_recaptures/photos.csv']
    past = pd.concat([pd.read_csv(f) for f in files],ignore_index=True)
    samples = pd.read_csv(DEST/'photos.csv')
    new = samples[samples.role.isin([ROLES[0],RESERVE])]
    photos = pd.concat([past.assign(current=False),new.assign(current=True)],ignore_index=True)
    assert photos.image_id.is_unique and len(photos) == 1842
    def fingerprint(key):
        image = cv2.imread(str(CACHE/(key+'.png')),cv2.IMREAD_UNCHANGED)
        assert image.shape == (512,512,4)
        return hashlib.sha256(image.tobytes()).hexdigest()
    with ThreadPoolExecutor(max_workers=4) as pool:
        photos['decoded_bgra_sha256'] = list(pool.map(fingerprint,photos.image_id))
    cols = ['role','identity','image_id','source','current','decoded_bgra_sha256']
    photos[cols].to_csv(DEST/'crop_audit.csv',index=False)
    duplicates = photos.decoded_bgra_sha256.duplicated(keep=False)
    print('new',int(photos.current.sum()),'prior',int((~photos.current).sum()),
          'new pixel-identical to any other capture',int((photos.current & duplicates).sum()),flush=True)
    assert not (photos.current & duplicates).any()


def data():
    archive, members = catalog()
    used = pd.concat([pd.read_csv(OUT/'90_lizard_recaptures/photos.csv'), pd.read_csv(OUT/'91_lizard_supervised_lora/training_photos.csv'),
                      pd.read_csv(OUT/'130_lizard_new_recaptures/photos.csv')], ignore_index=True)
    assert len(used) == 1480 and used.identity.nunique() == 916
    fresh = archive[~archive.identity.isin(used.identity)]
    days = fresh.groupby('identity').date.nunique()
    assert len(fresh) == 271 and len(days) == 73 and (days >= 2).sum() == 47
    rng = np.random.default_rng(176)
    indices = []
    for size, number in ((4,5), (3,12), (2,30), (1,26)):
        chosen = rng.choice(days.index[days >= size], number, replace=False)
        days = days.drop(chosen)
        for animal in chosen:
            options = fresh[fresh.identity == animal]
            for day in rng.choice(options.date.unique(), size, replace=False):
                indices.append(rng.choice(options.index[options.date == day]))
    core = panel_rows('new176', fresh.loc[rng.permutation(indices)], members)
    core['origin'] = 'new_identity'
    development = used[used.role.isin(['fit91','cal'])].identity
    donors = archive[archive.identity.isin(used.identity) & ~archive.identity.isin(development)]
    donors = donors[~pd.MultiIndex.from_frame(donors[['identity','date']]).isin(pd.MultiIndex.from_frame(used[['identity','date']]))]
    external = donors.groupby('identity').sample(n=1, random_state=176).sample(n=132, random_state=176)
    extra = panel_rows('donor176', external, members)
    extra['origin'] = extra.identity.map(used.drop_duplicates('identity').set_index('identity').role)
    known = pd.concat([core, extra], ignore_index=True)
    assert len(core) == 142 and core.identity.nunique() == 73
    assert len(known) == 274 and known.identity.nunique() == 205 and not known.duplicated(['identity','date']).any()
    assert set(known.source).isdisjoint(used.source) and set(known.crc32).isdisjoint(used.crc32)
    assert known.crc32.is_unique and set(known.identity).isdisjoint(development)
    counts = known.groupby('identity').size()
    assert counts.value_counts().to_dict() == {1:158,2:30,3:12,4:5}
    with np.load(OUTPUT/'sift_matches.npz') as raw:
        contest = rng.choice(raw['image_ids'],132,replace=False)
    texas = pd.DataFrame({'image_id':['tex176_'+k for k in contest], 'source':contest, 'origin':'competition'})
    combined = pd.concat([core, texas], ignore_index=True)
    layout = pd.concat([p.iloc[rng.permutation(len(p))].assign(role=role) for role,p in zip(ROLES,(known,combined),strict=True)])
    layout.to_csv(DEST/'photos.csv',index=False)
    record = dict(dataset='roberalcaraz/baleariclizard',version=4,metadata_crc32=f"{members['curt_metadata.csv'].CRC:08x}",
                  catalog_files=len(archive),catalog_animals=archive.identity.nunique(),previous_files=len(used),
                  previous_animals=used.identity.nunique(),unused_identity_files=len(fresh),unused_animals=fresh.identity.nunique(),
                  unused_by_days={str(n):int((fresh.groupby('identity').date.nunique()>=n).sum()) for n in (1,2,3,4)},
                  donor_candidates=donors.identity.nunique(), donor_labels=extra.origin.value_counts().to_dict())
    (DEST/'source.json').write_text(json.dumps(record,indent=2)+'\n')
    print(record,flush=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        for i,_ in enumerate(pool.map(crop,known.itertuples(index=False)),1):
            if i%50==0:
                print('prepared',i,flush=True)
    for row in texas.itertuples(index=False):
        rgb = square_image(OUTPUT/'crops/body'/(row.source+'.png'))
        alpha = square_image(OUTPUT/'crops/body_mask'/(row.source+'.png'), mask=True)
        assert np.array_equal(alpha>0, alpha>127)
        rgba = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGRA)
        rgba[:,:,3] = alpha
        assert cv2.imwrite(str(CACHE/(row.image_id+'.png')),rgba)
        assert np.array_equal(load_image(row.image_id),rgb)
    for key in layout.image_id.unique():
        assert cv2.imread(str(CACHE/(key+'.png')),cv2.IMREAD_UNCHANGED).shape == (512,512,4)
    print('checked distinct crops',layout.image_id.nunique(),flush=True)


def process(role,stage):
    photos = pd.read_csv(DEST/'photos.csv').set_index('image_id')
    ids = photos[photos.role == role].index
    assert len(ids) == (88 if role == RESERVE else 274) and ids.is_unique
    folder = DEST/role
    folder.mkdir(exist_ok=True)
    pop = DEST/'population'
    pop.mkdir(exist_ok=True)
    if stage == 'matches':
        pairs = np.column_stack(np.triu_indices(len(ids),1))
        signature = hashlib.sha256()
        for key in ids:
            signature.update((CACHE/(key+'.png')).read_bytes())
        for name in ('aliked','sift'):
            score(ids.tolist(), pairs, signature.hexdigest(), name, destination=folder, image_loader=load_image,
                  check_pairs=[(ids[a],ids[b]) for a,b in pairs[[0,len(pairs)//2,-1]]],
                  decision_thresholds=((COUNT_CONFIDENCE,False),(CONFIDENCE,True)))
            torch.cuda.empty_cache()
    elif stage == 'spots':
        spots.prepare(role,pop,ids)
    elif stage == 'votes':
        spots.votes(role,pop)
        geometry.run(role,pop)
    elif stage == 'features':
        alignment.run(role,population_folder=pop,match_folder=folder,destination=DEST)
        rank = DEST/'rank132'
        rank.mkdir(exist_ok=True)
        texture.run(role,fresh_source=DEST,destination=rank)


if __name__ == '__main__':
    args = argparse.ArgumentParser()
    args.add_argument('stage',choices=['data','inventory','reserve','check_pixels','matches','spots','votes','features'])
    args.add_argument('role',choices=[*ROLES,RESERVE],nargs='?')
    cmd = args.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    if cmd.stage == 'data':
        data()
    elif cmd.stage == 'inventory':
        inventory()
    elif cmd.stage == 'reserve':
        reserve()
    elif cmd.stage == 'check_pixels':
        check_pixels()
    else:
        process(cmd.role,cmd.stage)
