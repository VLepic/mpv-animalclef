"""Read the original, uncropped JPEG header of every capture in the evaluation panels."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import json
import re
import struct
import threading
import time
import zlib

import numpy as np
import pandas as pd
from PIL import Image, IptcImagePlugin
import requests

from experiments.lizard_recapture_data import archive_members, archive_url, fetch

DEST = Path(__file__).resolve().parent
OUT = DEST.parent
DATA = Path('/data/animal-clef-26-zcu-fav')
SESSION = threading.local()


def jpeg_header(raw):
    if raw[:2] != b'\xff\xd8':
        raise ValueError('Original source is not a JPEG')
    index = 2
    exifs, xmp, iptc = [], [], []
    while index + 4 <= len(raw):
        if raw[index] != 255:
            raise ValueError('Unexpected JPEG tag')
        code = raw[index + 1]
        if code == 255:
            index += 1
            continue
        if code == 218:
            return exifs, xmp, iptc, index
        size = int.from_bytes(raw[index + 2:index + 4], 'big')
        if index + 2 + size > len(raw):
            break
        value = raw[index + 4:index + 2 + size]
        if code == 225 and value.startswith(b'Exif\x00\x00'):
            exifs.append(value)
        elif code == 225 and b'xmp' in value[:256].lower():
            xmp.append(value)
        elif code == 237:
            iptc.append(value)
        index += 2 + size
    raise EOFError('Need more of the JPEG header')


def number(value):
    try:
        v = float(value)
    except (ValueError,TypeError,ZeroDivisionError):
        return np.nan
    return v if np.isfinite(v) else np.nan


def dms(gps, tag, allowed, limit):
    ref = gps.get(tag)
    if isinstance(ref, bytes):
        ref = ref.decode(errors='replace')
    if ref not in allowed or not isinstance(gps.get(tag+1), tuple) or len(gps[tag+1])!=3:
        return np.nan, None
    a,b,c = gps[tag+1]
    deg, mins, secs = map(number,(a,b,c))
    if not (0<=deg<=limit and 0<=mins<60 and 0<=secs<60 and deg+mins/60+secs/3600<=limit):
        return np.nan, None
    return ((-1 if ref in ('S','W') else 1)*(deg+mins/60+secs/3600), str(getattr(c,'denominator',1)))


def fields(raw):
    app1, xmp, iptc, header = jpeg_header(raw)
    assert len(app1)<=1
    exif = Image.Exif()
    if app1:
        exif.load(app1[0])
    gps = exif.get_ifd(34853)
    details = exif.get_ifd(34665)
    lat, lat_denom = dms(gps, 1, ('N','S'), 90)
    lon, lon_denom = dms(gps, 3, ('E','W'), 180)
    if not np.isfinite(lat+lon):
        status = 'invalid' if gps else 'missing'
    elif lat==0 and lon==0:
        status = 'zero'
    else:
        status = 'valid'
    xbytes=b' '.join(xmp)
    # XMP names must have a nonempty attribute or element value.
    tags=sorted({m.group(1).decode() for m in re.finditer(rb'((?:GPSLatitude|GPSLongitude|LocationCreated|LocationShown|Sublocation|City))(?:(?:="[^"]+")|(?:>[^<]+<))',xbytes,re.I)})
    return dict(model=exif.get(272), software=exif.get(305), exif=bool(app1), gps_keys=' '.join(map(str,sorted(gps))),
                coordinate_status=status, latitude=lat, longitude=lon, latitude_sec_denominator=lat_denom,
                longitude_sec_denominator=lon_denom, error_m=number(gps.get(31)),
                capture_time=details.get(36867), timezone=details.get(36881), subsec=details.get(37521),
                exif_time=exif.get(306), gps_date=gps.get(29), gps_utc=str(gps.get(7,'')),
                xmp=bool(xmp),xmp_location_fields=' '.join(tags),iptc_present=bool(iptc),
                header_length=header,header_sha256=sha256(raw[:header]).hexdigest())


def read_local():
    meta=pd.read_csv(DATA/'metadata.csv').query("dataset=='TexasHornedLizards'")
    out=[]
    for r in meta.itertuples():
        p=DATA/r.path
        with p.open('rb') as f:
            raw=f.read(512*1024)
        record=fields(raw)
        # Cross-check against the same JPEG opened by an independent complete-header reader.
        with Image.open(p) as im:
            gps=im.getexif().get_ifd(34853)
            assert set(gps)==set(map(int,record['gps_keys'].split()))
            iptc=IptcImagePlugin.getiptcinfo(im) or {}
            record['iptc_tags']=' '.join(f'{a}.{b}' for a,b in sorted(iptc))
            record['iptc_location']=any((2,k) in iptc for k in (26,27,90,92,95,100,101))
        out.append(dict(image_id=str(r.image_id),catalog_date=r.date,**record))
    pd.DataFrame(out).to_csv(DEST/'texas_headers.csv',index=False)


def ranged(url,start,end):
    if not hasattr(SESSION,'client'):
        SESSION.client=requests.Session()
    for attempt in range(5):
        try:
            response=SESSION.client.get(url,headers={'Range':f'bytes={start}-{end}'},timeout=(12,45))
            response.raise_for_status()
            assert response.status_code==206 and response.headers['Content-Range'].startswith(f'bytes {start}-{end}/')
            return response.content
        except requests.RequestException:
            if attempt==4:
                raise
            time.sleep(1+attempt)


def source_fields(row,members,url):
    entry=members[row.jpeg]
    for request_size in (5500,70000,270000,1060000,entry.compress_size+4096):
        size=min(request_size,entry.compress_size+4096)
        raw=ranged(url,entry.header_offset,entry.header_offset+size-1)
        assert raw[:4]==b'PK\x03\x04'
        name_size,extra_len=struct.unpack_from('<HH',raw,26)
        assert raw[30:30+name_size].decode()==entry.filename
        offset=30+name_size+extra_len
        packed=raw[offset:offset+entry.compress_size]
        content=packed if entry.compress_type==0 else zlib.decompressobj(-15).decompress(packed)
        try:
            record=fields(content)
        except EOFError:
            continue
        if len(packed)==entry.compress_size:
            assert zlib.crc32(content)==entry.CRC
        return dict(image_id=row.image_id,source=row.jpeg,archive_crc32=f'{entry.CRC:08x}',
                    identity=row.identity,catalog_date=row.date,**record)
    raise ValueError('No complete header in '+row.jpeg)


def read_external():
    members=archive_members(); url=archive_url()
    raw=fetch(params={'datasetVersionNumber':4,'filename':'curt_metadata.csv'}).content
    assert zlib.crc32(raw)==members['curt_metadata.csv'].CRC==0x2a0f0019
    catalog=pd.read_csv(BytesIO(raw))
    assert list(catalog.columns)==['date','path','id','name'] and len(catalog)==4619
    catalog['jpeg']=catalog.path.map(lambda p:p.removeprefix('data/'))
    catalog['source']=catalog.jpeg.map(lambda p:str(Path(p.replace('images/','images-segmented/',1)).with_suffix('.png')))
    assert catalog.source.is_unique
    panels=pd.concat([pd.read_csv(x/'photos.csv',dtype=str) for x in (OUT/'90_lizard_recaptures',OUT/'130_lizard_new_recaptures',OUT/'176_lizard_unused_recaptures')],ignore_index=True)
    panels=panels[panels.identity.notna()].copy()
    records=panels.merge(catalog[['source','jpeg','id','date']],on='source',validate='many_to_one',suffixes=('','_orig'))
    assert len(records)==len(panels) and records.date.eq(records.date_orig).all() and records.identity.eq(records.id).all()
    records[['role','image_id','identity','jpeg','date']].to_csv(DEST/'panel_captures.csv',index=False)
    unique=records.drop_duplicates('image_id'); assert unique.jpeg.is_unique
    cache=DEST/'balearic_headers.csv'
    old=pd.read_csv(cache,dtype=str) if cache.exists() else pd.DataFrame(columns=['image_id','source','archive_crc32'])
    assert old.image_id.is_unique and set(old.image_id)<=set(unique.image_id)
    for r in old.itertuples():
        assert members[r.source].CRC==int(r.archive_crc32,16)
    todo=unique[~unique.image_id.isin(old.image_id)].itertuples(index=False)
    new=[]
    def save():
        frame=pd.concat([old,pd.DataFrame(new)],ignore_index=True)
        tmp=cache.with_suffix('.tmp'); frame.to_csv(tmp,index=False); tmp.replace(cache)
    with ThreadPoolExecutor(max_workers=12) as pool:
        for row in pool.map(lambda r:source_fields(r,members,url),todo):
            new.append(row)
            if len(new)%80==0:
                save(); print('completed',len(old)+len(new), '/',len(unique),flush=True)
    save()
    print('completed',len(old)+len(new), '/',len(unique),flush=True)


if __name__=='__main__':
    read_local()
    read_external()
