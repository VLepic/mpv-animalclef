"""Explain gold partitions in actual mixed groups and the competition's unguarded cuts."""

from itertools import combinations, product

import numpy as np
import pandas as pd
from evaluate import photos
from study import BODY, DEST, FACE, gaps, head, local, matrix, transfer


def run():
    meta, parents, _ = local.parents_and_rows()
    banks = [head.inputs(), transfer.banks()]
    coef = pd.read_csv(DEST / "models.csv")
    cases = pd.read_csv(DEST / "populations.csv.gz", dtype={"group": str, "base": str})
    p = pd.read_csv(DEST / "proposals.csv.gz", dtype={"group": str, "base": str})
    geom = pd.read_csv(DEST / "geometry.csv.gz")
    edges = {
        tuple(v)
        for v in geom.query("anchors>=4 and scutes>=2 and advantage>0")[
            ["a", "b"]
        ].to_numpy()
    }
    records = []
    previous = {}
    for name, file, column in [
        ("96", "96_turtle_cross_year_split/test_predictions.csv", "before_lora"),
        ("97", "97_turtle_small_cross_year/test_predictions.csv", "small"),
        (
            "171",
            "171_turtle_year_cut_transfer/test_after_season_predictions.csv",
            "all",
        ),
    ]:
        previous[name] = pd.read_csv(DEST.parent / file).set_index("image_id")[column]
    for panel, frame in parents.items():
        rows = []
        if panel == "test":
            for r in p.query("panel=='test' and method=='head_body'").itertuples():
                rows.append(
                    (r.base, r.group, photos(r.left), photos(r.right), "test_head_body")
                )
        else:
            sub = cases[
                (cases.panel == panel)
                & cases.base.isin(["75", "172"])
                & cases.usable
                & cases.pure_shape
                & (cases.n == cases.known)
            ]
            for r in sub.itertuples():
                t = meta.identity.loc[photos(r.ids)]
                by = t.groupby(t).groups
                one, two = by.values()
                rows.append((r.base, r.group, list(one), list(two), "natural_truth"))
        if not rows:
            continue
        bank = banks[int(panel in ("animals_a", "animals_b", "mixed_a", "mixed_b"))]
        keys, f = head.data_for(frame.index, *bank)
        pose = bank[2].loc[keys, ["left", "right"]]
        scores = []
        for name, features in [("body", BODY), ("head", FACE)]:
            z = coef[coef["view"] == name].set_index("feature").loc[features]
            score = (
                (f[features].to_numpy() - z["mean"].to_numpy()) / z.scale.to_numpy()
            ) @ z.coefficient.to_numpy() + z.intercept.iloc[0]
            scores.append(matrix(len(keys), score))
        for base, group, x, y, kind in rows:
            ids = x + y
            ix = keys.get_indexer(ids)
            assert (ix >= 0).all()
            b, h = [s[np.ix_(ix, ix)] for s in scores]
            first = np.arange(len(ids)) < len(x)
            same = (first[:, None] == first[None, :])[None]
            gb, ib = gaps(same, b)
            gh, _ih = gaps(same, h)
            _, joint = gaps(same, np.minimum(b, h))
            left = pose.loc[x].max().to_numpy()
            right = pose.loc[y].max().to_numpy()
            pmax = np.minimum(left, right).max()
            cross = [tuple(sorted(a)) for a in product(x, y)]
            cut_shape = "+".join(map(str, sorted((len(x), len(y)))))
            d1 = set(meta.date.loc[x])
            d2 = set(meta.date.loc[y])
            geometry_a = len(edges & set(combinations(sorted(x), 2)))
            geometry_b = len(edges & set(combinations(sorted(y), 2)))
            bridge = len(edges & set(cross))
            year_checks = (
                {
                    f"separated_{name}": sum(pred.at[i] != pred.at[j] for i, j in cross)
                    for name, pred in previous.items()
                }
                if panel == "test"
                else {}
            )
            records.append(
                dict(
                    **year_checks,
                    panel=panel,
                    base=base,
                    group=group,
                    classification=kind,
                    left=" ".join(map(str, x)),
                    right=" ".join(map(str, y)),
                    shape=cut_shape,
                    same_day=len(d1 | d2) == 1,
                    shared_days=len(d1 & d2),
                    days_a=len(d1),
                    days_b=len(d2),
                    body_gap=gb[0],
                    head_gap=gh[0],
                    joint_support=joint[0],
                    common_lateral=pmax,
                    max_left_a=left[0],
                    max_right_a=left[1],
                    max_left_b=right[0],
                    max_right_b=right[1],
                    geom_a=geometry_a,
                    geom_b=geometry_b,
                    geom_cross=bridge,
                    good_body=gb[0] > 0 and ib[0] >= 0,
                    good_body_head=min(gb[0], gh[0]) > 0 and joint[0] >= 0,
                    good_guarded=min(gb[0], gh[0]) > 0
                    and joint[0] >= 0
                    and pmax >= 0.65
                    and bridge == 0,
                )
            )
    pd.DataFrame(records).to_csv(DEST / "natural_and_test_cut_audit.csv", index=False)
    # Verify that labels used for synthetic replay and natural holdout never occur in fit or calibration.
    _, _, panels = local.parents_and_rows()
    fit = set(meta.identity.loc[panels["fit"]])
    cal = set(meta.identity.loc[panels["cal"]])
    assert fit.isdisjoint(cal)
    gallery = set(
        pd.read_csv(
            DEST.parent / "123_turtle_historical_head_lora/historical_photos.csv"
        ).identity
    )
    roles = []
    for panel, keys in panels.items():
        t = meta.identity.loc[keys].dropna()
        ident = set(t)
        roles.append(
            {
                "panel": panel,
                "photos": len(keys),
                "labelled": len(t),
                "identities": len(ident),
                "overlap_fit": len(ident & fit),
                "overlap_cal": len(ident & cal),
                "overlap_gallery": len(ident & gallery),
            }
        )
        if panel not in ("fit", "cal"):
            assert not (ident & (fit | cal | gallery))
    pd.DataFrame(roles).to_csv(DEST / "identity_audit.csv", index=False)


if __name__ == "__main__":
    run()
