"""Evaluate complete HSU partitions, recording missing-location abstentions and Texas diagnostics."""
from pathlib import Path
import json
import networkx as nx
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

DEST=Path(__file__).resolve().parent
OUT=DEST.parent
ROLES=('cal','holdout','fresh130a','fresh130b','natural176','texas176','other176','test')
KEYS=['a','b']; REMOTES=('natural176','texas176','other176')


def headers():
    p=pd.read_csv(DEST/'balearic_headers.csv',dtype={'image_id':str,'archive_crc32':str})
    t=pd.read_csv(DEST/'texas_headers.csv',dtype={'image_id':str})
    frames=[p.assign(domain='balearic'),t.assign(domain='texas')]
    photos=pd.concat(frames,ignore_index=True).set_index('image_id')
    assert photos.index.is_unique and len(photos)==1458+274
    photos['wall']=pd.to_datetime(photos.capture_time,format='%Y:%m:%d %H:%M:%S',errors='coerce')
    def mins(tz):
        if pd.isna(tz): return np.nan
        sign=-1 if tz[0]=='-' else 1
        return sign*(int(tz[1:3])*60+int(tz[-2:]))
    photos['offset_minutes']=photos.timezone.map(mins)
    photos['date_conflict']=photos.wall.notna()&photos.catalog_date.notna()&photos.wall.dt.strftime('%Y-%m-%d').ne(photos.catalog_date)
    return photos


def geographic(photos,ids):
    i,j=np.triu_indices(len(ids),1)
    keys=pd.Index([k.removeprefix('tex176_') for k in ids]); meta=photos.loc[keys]
    lat=np.radians(meta.latitude.to_numpy(float)); lon=np.radians(meta.longitude.to_numpy(float)); ok=meta.coordinate_status.eq('valid').to_numpy()
    h=np.sin((lat[i]-lat[j])/2)**2+np.cos(lat[i])*np.cos(lat[j])*np.sin((lon[i]-lon[j])/2)**2
    dist=np.where(ok[i]&ok[j],12742000*np.arcsin(np.sqrt(np.clip(h,0,1))),np.nan)
    wall=meta.wall.to_numpy(); offset=meta.offset_minutes.to_numpy(float); offset_ok=np.isfinite(offset[i]+offset[j]); err=meta.error_m.to_numpy(float)
    dt=(wall[i]-wall[j])/np.timedelta64(1,'D'); dt=np.abs(np.where(offset_ok,dt-(offset[i]-offset[j])/1440,dt))
    return pd.DataFrame(dict(i=i,j=j,a=ids[i],b=ids[j],distance_m=dist,sum_error_m=err[i]+err[j],elapsed_days=dt,
                             wall_time_only=np.isfinite(dt)&~offset_ok)), meta


def archived(role):
    root=OUT/('176_lizard_unused_recaptures' if role in REMOTES else '130_lizard_new_recaptures')
    return pd.read_csv(root/f'{role}_predictions.csv',dtype={'image_id':str}).set_index('image_id').before


def area_statistics(photos):
    forms=[]; dup=[]; repeated=[]
    for tag,group in photos.groupby('domain'):
        p=group[group.coordinate_status.eq('valid')].copy(); p['day']=p.wall.dt.date
        for i,rs in enumerate(p.groupby(['latitude','longitude'],sort=False)):
            _,f=rs
            if len(f)>1:
                dup.append(dict(domain=tag,count=len(f),ids=' '.join(f.index),days=f.day.nunique(),devices=f.model.nunique(),time_gap_seconds=(f.wall.max()-f.wall.min()).total_seconds()))
        for (model,state),f in group.groupby(['model','coordinate_status'],dropna=False):
            forms.append(dict(domain=tag,model=model,coordinate_status=state,photos=len(f),states=len(f.drop_duplicates(['latitude','longitude'])) if state=='valid' else 0,
                              with_error=f.error_m.notna().sum(),err_min=f.error_m.min(),err_median=f.error_m.median(),err_max=f.error_m.max(),
                              capture_time=f.wall.notna().sum(),with_timezone=f.offset_minutes.notna().sum(),date_conflicts=f.date_conflict.sum(),xmp_coordinates=f.xmp_location_fields.notna().sum(),iptc=f.iptc_present.sum()))
        if len(p):
            pairs,_=geographic(photos,p.index.to_numpy()); pairs['different_years']=[p.wall.at[a].year!=p.wall.at[b].year for a,b in zip(pairs.a,pairs.b)]
            for tol in (0,1,5):
                matched=pairs[pairs.distance_m.le(tol)]
                repeated.append(dict(domain=tag,tolerance_m=tol,pairs=len(matched),within_1min=matched.elapsed_days.le(1/1440).sum(),at_least_one_day=matched.elapsed_days.ge(1).sum(),different_years=matched.different_years.sum()))
    pd.DataFrame(forms).to_csv(DEST/'camera_coverage.csv',index=False); pd.DataFrame(dup).to_csv(DEST/'exact_repeats.csv',index=False); pd.DataFrame(repeated).to_csv(DEST/'nearby_repeats.csv',index=False)


def visual_table():
    visual=pd.read_csv(DEST/'hsu_visual.csv',dtype={'a':str,'b':str}).merge(pd.read_csv(DEST/'independent_registrations.csv',dtype={'a':str,'b':str}),on=['role','a','b'],validate='one_to_one')
    cuts=json.loads((OUT/'180_lizard_hsu_bridges/cuts.json').read_text()); visual['weak_180']=visual.p129.lt(cuts['p129']['quarter'])&visual.p132.lt(cuts['p132']['quarter'])
    visual['weak_floor']=visual.p129.lt(cuts['p129']['floor'])&visual.p132.lt(cuts['p132']['floor'])
    visual['two_registered']=visual.common_hull_sites.ge(4)&visual.warp_difference_p90.le(8)
    visual['four_contrary']=True;visual['four_shifted_better']=True
    for det in ('aliked','sift'):
        visual['two_registered']&=visual[f'{det}_sites'].ge(30)&visual[f'{det}_contrasts'].ge(100)
        visual['four_contrary']&=(2*visual[f'{det}_mean_agreement']-visual[f'{det}_weak_agreement']).lt(0)
        visual['four_shifted_better']&=(2*visual[f'{det}_mean_advantage']-visual[f'{det}_weak_advantage']).lt(0)
    old=pd.read_csv(OUT.parent/'experiments/lizard_gps/pairs.csv',dtype={'left':str,'right':str}).query('article_pair').rename(columns={'left':'a','right':'b'})
    assert len(old)==100
    cols=['aliked_spot_cosine','sift_spot_cosine','meters']; old=old[KEYS+cols].rename(columns={'meters':'archive_m'})
    old2=old.copy(); old2[['a','b']]='tex176_'+old2[['a','b']]; old3=old2.copy(); old3[['a','b']]=old2[['b','a']].to_numpy()
    old=pd.concat([old,old2,old3]); assert not old.duplicated(KEYS).any()
    return visual.merge(old,on=KEYS,how='left',validate='many_to_one')


def references(role,pairs):
    # Within-population consistency only. Exclude every photo from the target HSU component.
    positive=pairs.direct & pairs.aliked_spot_cosine.ge(.5) & pairs.sift_spot_cosine.ge(.5)
    cols=['reference_n','reference_groups','comparable_n','comparable_groups','max_m','max_plus_errors','max_comparable_plus_errors']
    stats=[]
    for r in pairs.itertuples():
        pool=pairs[positive & pairs.distance_m.notna() & pairs.group.ne(r.group)]
        okay=pool.dropna(subset=['sum_error_m','elapsed_days'])
        comp=okay[(1+okay.elapsed_days).between((1+r.elapsed_days)/2,2*(1+r.elapsed_days))]
        stats.append([len(pool),pool.group.nunique(),len(comp),comp.group.nunique(),pool.distance_m.max(),(okay.distance_m+okay.sum_error_m).max(),(comp.distance_m+comp.sum_error_m).max()])
    for field,values in zip(cols,zip(*stats),strict=True): pairs[field]=values
    pairs['strict_positive']=positive
    pairs['distance_minus_errors']=(pairs.distance_m-pairs.sum_error_m).clip(lower=0)
    pairs['beyond_reference']=pairs.distance_minus_errors.gt(pairs.max_plus_errors)&pairs.distance_minus_errors.gt(pairs.max_comparable_plus_errors)
    return pairs


def metrics(role,base,truth,graph,pairs,rule,flag,*,leaveout=True):
    direct=pairs[pairs.direct&flag]; changed=graph.copy(); changed.remove_edges_from(zip(direct.a,direct.b))
    groups={v:i for i,vs in enumerate(nx.connected_components(changed)) for v in vs}; pred=pd.Series(groups).loc[base.index]
    lost=pairs[~pred.loc[pairs.a].reset_index(drop=True).eq(pred.loc[pairs.b].reset_index(drop=True)).to_numpy()]
    labelled=truth.notna().to_numpy(); groups0=base.to_numpy()[labelled]; y=truth.to_numpy()[labelled];groups1=pred.to_numpy()[labelled]; true_lost=wrong_lost=0
    for r in lost.itertuples():
        a,b=truth.loc[[r.a,r.b]]
        if pd.notna(a) and pd.notna(b):
            true_lost+=int(a==b); wrong_lost+=int(a!=b)
    if len(y):
        ari0=adjusted_rand_score(y,groups0); ari1=adjusted_rand_score(y,groups1)
        loo=[]
        if leaveout:
            for animal in pd.unique(y):
                mask=y!=animal; loo.append(adjusted_rand_score(y[mask],groups1[mask])-adjusted_rand_score(y[mask],groups0[mask]) if len(lost) else 0.)
        else:
            loo=[np.nan]
    else:
        ari0=ari1=np.nan; loo=[np.nan]
    return dict(role=role,method=rule,photos=len(base),labelled=labelled.sum(),direct_removed=len(direct),relations_removed=len(lost),loses_true=true_lost if len(y) else np.nan,
                fixes_wrong=wrong_lost if len(y) else np.nan,base_ari=ari0,ari=ari1,delta=ari1-ari0,min_leave_one_identity_out=min(loo),max_leave_one_identity_out=max(loo)), lost[['a','b']].assign(role=role,method=rule)


def main():
    photos=headers(); area_statistics(photos); visual=visual_table(); all_rows=[]; coverage=[]; evals=[]; changed=[]; isolated=[]
    geotagged=photos[photos.coordinate_status.eq('valid') & photos.identity.notna()]
    # There is no labelled geographic validation population in either domain.
    # If new source records appear, they require a separate train/holdout fit.
    repeated=geotagged.groupby(['domain','identity']).size().gt(1)
    assert not repeated.any()
    for role in ROLES:
        base=archived(role); ids=base.index.to_numpy(); geo,meta=geographic(photos,ids); truth=pd.Series(meta.identity.to_numpy(),index=ids); v=visual[visual.role.eq(role)].copy()
        full=geo.merge(v,on=['i','j','a','b'],how='left',validate='one_to_one'); h=base.to_numpy()[geo.i]==base.to_numpy()[geo.j]
        assert np.array_equal(h,full.direct.notna())
        d=references(role,full.loc[h].copy().reset_index(drop=True).astype({'direct':bool,'bridge':bool})); good=truth.fillna('').to_numpy(); kp=meta.identity.notna().to_numpy(); i,j=geo.i,geo.j; known=kp[i]&kp[j]; true=(good[i]==good[j])&known
        backed=geo.distance_m.notna(); both_error=geo.sum_error_m.notna()&backed; gps_t=backed&geo.elapsed_days.notna()
        coverage.append(dict(role=role,photos=len(meta),labelled=kp.sum(),valid_gps=meta.coordinate_status.eq('valid').sum(),horizontal_error=meta.error_m.notna().sum(),capture_time=meta.wall.notna().sum(),catalog_date=meta.catalog_date.notna().sum(),capture_catalog_conflicts=meta.date_conflict.sum(),
                        true_pairs=true.sum() if kp.any() else np.nan,true_gps=(true&backed).sum(),hsu_pairs=h.sum(),hsu_direct=d.direct.sum(),hsu_known_errors=(h&known&~true).sum() if kp.any() else np.nan,
                        hsu_measurable=(h&known).sum(),all_gps=backed.sum(),hsu_gps=(h&backed).sum(),direct_gps=(d.direct&d.distance_m.notna()).sum(),hsu_gps_error=(h&both_error).sum(),hsu_gps_time=(h&gps_t).sum(),
                        pigment47_measured=d.aliked_spot_cosine.notna().sum(),
                        strong_pairs=d.strict_positive.sum() if d.aliked_spot_cosine.notna().any() else np.nan,
                        strong_gps=(d.strict_positive&d.distance_m.notna()).sum() if d.aliked_spot_cosine.notna().any() else np.nan,
                        strong_gps_error=(d.strict_positive&d.sum_error_m.notna()&d.distance_m.notna()).sum() if d.aliked_spot_cosine.notna().any() else np.nan))
        if role=='test': np.testing.assert_allclose(d.archive_m,d.distance_m,rtol=0,atol=.000001,equal_nan=True)
        d['known_a']=truth.loc[d.a].to_numpy();d['known_b']=truth.loc[d.b].to_numpy(); d['same_label']=np.where(d.known_a.notna()&d.known_b.notna(),d.known_a==d.known_b,None)
        all_rows.append(d); graph=nx.Graph();graph.add_nodes_from(ids);graph.add_edges_from(zip(d.loc[d.direct,'a'],d.loc[d.direct,'b']))
        # The transfer rule requires observable positive/negative geotagged repeats in the holdout of the species, unavailable here.
        hard=d.weak_180 & d.two_registered & d.four_contrary
        flags={'validated_geo_image':d.beyond_reference&hard&repeated.any(),'descriptive_geo_weak180':d.beyond_reference&d.weak_180,'descriptive_geo_four_directions':d.beyond_reference&hard,
               'control_image_weak180':d.weak_180,'control_image_floor':d.weak_floor,'control_image_four_directions':hard,'control_image_better_shift':d.two_registered&d.four_shifted_better}
        for rule,flag in flags.items():
            row,lost=metrics(role,base,truth,graph,d,rule,flag);evals.append(row);changed.append(lost)
        active=pd.DataFrame(flags,index=d.index)
        for ix in d.index[d.direct & active.any(axis=1)]:
            row,_=metrics(role,base,truth,graph,d,'single_edge',d.index==ix,leaveout=False)
            for key in ('method','min_leave_one_identity_out','max_leave_one_identity_out'):
                del row[key]
            isolated.append(dict(**row,a=d.at[ix,'a'],b=d.at[ix,'b'],methods=' '.join(active.columns[active.loc[ix]])))
    cov=pd.DataFrame(coverage); assert cov.true_gps.eq(0).all() and cov.loc[cov.role.eq('test'),'hsu_pairs'].iloc[0]==100
    out=pd.concat(all_rows,ignore_index=True);out.to_csv(DEST/'hsu_capture_pairs.csv',index=False)
    cov.to_csv(DEST/'coverage.csv',index=False);pd.DataFrame(evals).to_csv(DEST/'evaluation.csv',index=False);pd.concat(changed,ignore_index=True).to_csv(DEST/'changes.csv',index=False)
    pd.DataFrame(isolated).to_csv(DEST/'single_edge_ari.csv',index=False)
    test=out[out.role.eq('test')]; controls=test[test.strict_positive&test.distance_m.notna()].sort_values('distance_m',ascending=False)
    controls[['a','b','group','distance_m','sum_error_m','elapsed_days','aliked_spot_cosine','sift_spot_cosine','two_registered','four_shifted_better']].to_csv(DEST/'texas_visual_references.csv',index=False)
    print(cov.to_string(index=False));print(pd.DataFrame(evals).query("role=='test'")[['method','relations_removed']].to_string(index=False))


if __name__=='__main__':
    main()
