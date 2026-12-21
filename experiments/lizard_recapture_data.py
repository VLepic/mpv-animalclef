"""Prepare two identity-disjoint panels of genuine BalearicLizard recaptures."""
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from io import BytesIO
from pathlib import Path
import struct
from tempfile import TemporaryFile
from time import sleep
from zipfile import ZipFile
from zlib import crc32, decompress

import cv2
import numpy as np
import pandas as pd
import requests
from PIL import Image

from experiments.graphs import OUT, ROOT

DEST = OUT / '90_lizard_recaptures'
CACHE = ROOT / 'outputs/external/baleariclizard_v4'
SOURCE = 'https://api.kaggle.com/v1/datasets/download/roberalcaraz/baleariclizard'


def fetch(url=SOURCE, **kwargs):
    for attempt in range(6):
        try:
            response = requests.get(url, timeout=(12, 65), **kwargs)
            response.raise_for_status()
            return response
        except requests.RequestException:
            if attempt == 5:
                raise RuntimeError('Could not fetch the requested public dataset file after six attempts') from None
            sleep(2 ** attempt)


@lru_cache(maxsize=1)
def archive_url():
    response = fetch(params={'datasetVersionNumber': 4}, allow_redirects=False)
    if not response.is_redirect:
        raise ValueError('Expected the cloud download location of the public dataset')
    return response.headers['Location']


def archive_members():
    response = fetch(archive_url(), headers={'Range': 'bytes=-2000000'})
    if response.status_code != 206:
        raise ValueError('Expected a partial archive with the central directory')
    size = int(response.headers['Content-Range'].split('/')[-1])
    with TemporaryFile() as sparse:
        sparse.seek(size - len(response.content))
        sparse.write(response.content)
        with ZipFile(sparse) as archive:
            return {member.filename: member for member in archive.infolist()}


def catalog():
    members = archive_members()
    content = fetch(params={'datasetVersionNumber': 4, 'filename': 'curt_metadata.csv'}).content
    assert crc32(content) == members['curt_metadata.csv'].CRC
    data = pd.read_csv(BytesIO(content)).rename(columns={'id': 'identity'})
    data = data[data.identity.str.fullmatch(r'C\d+')].copy()
    data['source'] = data.path.map(lambda p: str(Path('images-segmented').joinpath(
        *Path(p).parts[-2:]).with_suffix('.png')))
    data = data[data.source.isin(members)].sort_values('source')
    return data, members


def panel_rows(role, data, members):
    subset = data[['identity', 'source', 'date']].copy()
    subset['role'] = role
    subset['image_id'] = [f'{role}_{i:03d}' for i in range(len(subset))]
    subset['crc32'] = [f'{members[name].CRC:08x}' for name in subset.source]
    subset['archive_offset'] = [members[name].header_offset for name in subset.source]
    subset['compressed_size'] = [members[name].compress_size for name in subset.source]
    return subset


def panels():
    data, members = catalog()
    rng = np.random.default_rng(90)
    available = data.groupby('identity').date.nunique()
    chosen = {'cal': [], 'holdout': []}
    for size, count in [(4, 5), (3, 12), (2, 30), (1, 158)]:
        pool = available.index[available.ge(size)]
        draw = rng.choice(pool, count * 2, replace=False)
        available = available.drop(draw)
        for role, ids in zip(chosen, np.split(draw, 2), strict=True):
            for identity in ids:
                animal = data[data.identity.eq(identity)]
                dates = rng.choice(animal.date.unique(), size, replace=False)
                chosen[role].extend(rng.choice(animal.index[animal.date.eq(date)]) for date in dates)
    frames = []
    for role, indices in chosen.items():
        subset = panel_rows(role, data.loc[rng.permutation(indices)], members)
        assert len(subset) == 274 and not subset.duplicated(['identity', 'date']).any()
        frames.append(subset)
    assert set(frames[0].identity).isdisjoint(frames[1].identity)
    return pd.concat(frames, ignore_index=True)


def crop(row):
    path = CACHE / (row.image_id + '.png')
    if path.exists():
        return
    start = row.archive_offset
    end = start + row.compressed_size + 4095
    response = fetch(archive_url(), headers={'Range': f'bytes={start}-{end}'})
    raw = response.content
    if response.status_code != 206 or raw[:4] != b'PK\x03\x04':
        raise ValueError(f'Unexpected ZIP range for {row.source}')
    filename_length, extra_length = struct.unpack_from('<HH', raw, 26)
    if raw[30:30+filename_length].decode('utf-8') != row.source:
        raise ValueError(f'Wrong ZIP member for {row.source}')
    payload = 30 + filename_length + extra_length
    method = struct.unpack_from('<H', raw, 8)[0]
    packed = raw[payload:payload+row.compressed_size]
    if len(packed) != row.compressed_size or method not in (0, 8):
        raise ValueError(f'Unexpected ZIP compression or length for {row.source}')
    content = decompress(packed, -15) if method == 8 else packed
    if crc32(content) != int(row.crc32, 16):
        raise ValueError(f'Archive checksum mismatch for {row.source}')
    with Image.open(BytesIO(content)) as image:
        rgba = np.asarray(image.convert('RGBA'))
    alpha = rgba[:, :, 3]
    if alpha.min() == 255:
        alpha = (rgba[:, :, :3].max(axis=2) > 0).astype('uint8') * 255
    y, x = np.where(alpha > 127)
    if not len(x):
        raise ValueError(f'Missing body mask for {row.source}')
    bounds = np.s_[y.min():y.max()+1, x.min():x.max()+1]
    alpha = alpha[bounds]
    rgb = rgba[bounds][:, :, :3].copy()
    rgb[alpha <= 127] = 0
    body = Image.fromarray(rgb)
    mask = Image.fromarray(alpha)
    side = max(body.size)
    left, top = ((side - length) // 2 for length in body.size)
    output = Image.new('RGB', (side, side))
    output.paste(body, (left, top))
    matte = Image.new('L', (side, side))
    matte.paste(mask, (left, top))
    output = output.resize((512, 512), Image.Resampling.BILINEAR)
    output.putalpha(matte.resize((512, 512), Image.Resampling.NEAREST))
    tmp = path.with_suffix('.tmp')
    output.save(tmp, format='PNG')
    tmp.replace(path)


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    manifest = panels()
    manifest.to_csv(DEST / 'photos.csv', index=False)
    with ThreadPoolExecutor(max_workers=6) as pool:
        for index, _ in enumerate(pool.map(crop, manifest.itertuples(index=False)), start=1):
            if index % 25 == 0:
                print('prepared', index, '/', len(manifest), flush=True)
    for key in manifest.image_id:
        image = cv2.imread(str(CACHE / (key + '.png')), cv2.IMREAD_UNCHANGED)
        assert image.shape == (512, 512, 4)
    print('verified', len(manifest), 'images', flush=True)


if __name__ == '__main__':
    main()
