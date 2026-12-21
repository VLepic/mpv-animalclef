"""Soft geographic shortlist followed by image-only spot verification on new lizard pairs."""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

from experiments.hsu_lizard_matching import competition_rows, crop_signature
from experiments.lizard_context.run import DATA, GRAPH, ROOT, angle
from experiments.run_hsu_lizard import (
    METHODS,
    SCORE_CUTOFF,
    hybrid_partition,
    load_matches,
    pair_membership,
    verify_edges,
)
from tools.run_lizard_local import PRIMARY_THRESHOLD

OUT = Path(__file__).resolve().parent
SCALE_M = 50.0
BONUS = 0.30


def gps_distance(rows, pairs):
    coords = np.full((len(rows), 2), np.nan)
    for i, path in enumerate(rows.path):
        with Image.open(DATA / path) as im:
            g = im.getexif().get_ifd(34853)
            if {1, 2, 3, 4} <= g.keys():
                coords[i] = angle(g[2], g[1]), angle(g[4], g[3])
    coords[(coords == 0).all(axis=1)] = np.nan
    lat, lon = coords.T
    a, b = pairs.T
    hav = (
        np.sin((lat[a] - lat[b]) / 2) ** 2
        + np.cos(lat[a]) * np.cos(lat[b]) * np.sin((lon[a] - lon[b]) / 2) ** 2
    )
    return 12742000 * np.arcsin(np.sqrt(hav)), int(np.isfinite(lat).sum())


def main():
    cv2.setNumThreads(1)
    cv2.setRNGSeed(47)
    _, sample, rows = competition_rows()
    ids = rows.image_id.tolist()
    pairs = np.column_stack(np.triu_indices(len(ids), 1))
    images = np.array(ids, dtype=int)
    frame = pd.read_csv(
        GRAPH / "pair_scores.csv",
        usecols=[
            "left",
            "right",
            "article_pair",
            "article_edge",
            "aliked_matches",
            "sift_matches",
        ],
    )
    assert np.array_equal(frame[["left", "right"]], images[pairs])
    signature = crop_signature(ids)
    matches = {m: load_matches(m, ids, pairs, signature)[0] for m in METHODS}
    a = frame.aliked_matches.to_numpy()
    s = frame.sift_matches.to_numpy()
    body = np.maximum.reduce(
        [np.minimum(a / 50, s / 20), np.minimum(a / 45, s / 35), s / 85]
    )
    assert np.array_equal(body >= 1, frame.article_edge)
    distances, valid = gps_distance(rows, pairs)
    bonus = BONUS * np.exp(-np.nan_to_num(distances, nan=np.inf) / SCALE_M)
    old = frame.article_pair.to_numpy()
    # Verify all candidates reachable with the maximum possible bonus, plus a
    # baseline control that measures how often this verifier accepts existing pairs.
    pool = ~old & (body >= 1 - BONUS)
    gps = pool & (body + bonus >= 1)
    tied = np.lexsort((pairs[:, 1], pairs[:, 0], -body))
    control = np.zeros(len(pairs), bool)
    control[tied[pool[tied]][: gps.sum()]] = True
    nearby = ~old & (distances <= SCALE_M)
    wide_control = np.zeros(len(pairs), bool)
    wide_control[tied[~old[tied]][: nearby.sum()]] = True
    # Pairs below the inlier minimum in both matchers cannot pass the verifier.
    aliked_control = np.zeros(len(pairs), bool)
    ordered = np.lexsort((pairs[:, 1], pairs[:, 0], -a))
    aliked_control[ordered[~old[ordered]][: nearby.sum()]] = True
    checked = (
        (np.maximum(a, s) >= PRIMARY_THRESHOLD)
        | pool
        | old
        | nearby
        | wide_control
        | aliked_control
    )
    local = verify_edges(frame, pairs, checked, matches, ids)
    confirms = local >= SCORE_CUTOFF

    def summary(mask):
        verified = mask & confirms
        labels = hybrid_partition(old, np.where(mask, local, 0))
        membership = pair_membership(labels, pairs)
        assert membership[old].all()
        return {
            "shortlisted": int(mask.sum()),
            "geometrically_verified": int(verified.sum()),
            "new_coassigned_pairs": int((membership & ~old).sum()),
            "groups": int(np.unique(labels).size),
        }

    results = {
        "images": len(ids),
        "valid_gps": valid,
        "baseline_pairs": int(old.sum()),
        "baseline_groups": int(pd.read_csv(GRAPH / "clusters.csv").hsu.nunique()),
        "passes_on_baseline": int((old & confirms).sum()),
        "spot_cutoff": SCORE_CUTOFF,
        "gps": summary(gps),
        "all_within_50m": summary(nearby),
        "body_only_wide_budget": summary(wide_control),
        "aliked_only_wide_budget": summary(aliked_control),
        "all_new_pairs": summary(~old),
        "wide_common_candidates": int((nearby & wide_control).sum()),
        "body_only_same_budget": summary(control),
        "relaxed_body_only_all": summary(pool),
        "common_candidates": int((gps & control).sum()),
        "gps_only_candidates": int((gps & ~control).sum()),
        "gps_only_verified": int((gps & ~control & confirms).sum()),
        "body_only_verified": int((control & ~gps & confirms).sum()),
    }
    for name, values in (
        ("meters", distances),
        ("body_score", body),
        ("gps_bonus", bonus),
        ("gps_selected", gps),
        ("within_50m_new", nearby),
        ("wide_body_selected", wide_control),
        ("aliked_only_selected", aliked_control),
        ("body_selected", control),
        ("spot_cosine", local),
        ("verified", confirms),
    ):
        frame[name] = values
    # Keep the original cluster names except where the new partition merges groups.
    best = (
        ROOT / "experiments/salamander_order/submission_salamander_metadata_order_v2.csv"
    )
    assert (
        hashlib.sha256(best.read_bytes()).hexdigest()
        == "c8d7293445ee6bbd660d02a5b260e4a651f59625adbe104f3a4b66b1b973ccc5"
    )
    base = pd.read_csv(best, dtype=str)
    clusters = base.set_index("image_id").loc[ids, "cluster"].to_numpy()
    assert np.array_equal(pair_membership(clusters, pairs), old)
    proposed = hybrid_partition(old, np.where(nearby, local, 0))
    out = base.copy()
    for label in np.unique(proposed):
        names, counts = np.unique(clusters[proposed == label], return_counts=True)
        if len(names) > 1:
            out.loc[
                out.image_id.isin(rows.loc[proposed == label, "image_id"]), "cluster"
            ] = names[counts.argmax()]
    assert (
        out.image_id.tolist() == sample.image_id.tolist()
        and out.image_id.is_unique
        and out.notna().all().all()
    )
    assert base[~base.image_id.isin(ids)].equals(out[~out.image_id.isin(ids)])
    new = out.set_index("image_id").loc[ids, "cluster"].to_numpy()
    assert np.array_equal(pair_membership(new, pairs), pair_membership(proposed, pairs))
    export = OUT / "submission_lizard_gps.csv"
    out.to_csv(export, index=False)
    assert pd.read_csv(export, dtype=str).equals(out)
    results["changed_rows"] = int((base.cluster != out.cluster).sum())
    results["sha256"] = hashlib.sha256(export.read_bytes()).hexdigest()
    frame.loc[
        pool | old | nearby | wide_control | aliked_control | confirms
    ].sort_values(
        ["gps_selected", "spot_cosine", "body_score"], ascending=False
    ).to_csv(OUT / "pairs.csv", index=False)
    (OUT / "metrics.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
