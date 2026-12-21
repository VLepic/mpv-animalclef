"""Measure coarse-to-fine same-view salamander retrieval against the training gallery."""

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy.optimize import linear_sum_assignment

from experiments.hsu_reproduction.data import OUTPUT, SALAMANDER
from experiments.hsu_reproduction.features import Miew, embed
from experiments.hsu_reproduction.stage_a import embeddings
from experiments.spot_segmentation.matching import D_ARCHIVE, D_SCORES, archive_rows
from experiments.spot_segmentation.patches import (
    average_top_three,
    correspondences,
    few_patches,
    mask_spots,
    single_patches,
)
from experiments.spot_segmentation.pilot import ABLATION, HERE, LONG_EDGE
from baseline.features import write_json

OUT = HERE / "runs" / "gallery_cascade"
VIEWS = ("top", "right")
WEIGHTS = (0, 0.25, 0.5, 0.75, 1.0)
SHORTLIST = 20
FINALISTS = 5


def masks(rows):
    processed = Path(
        json.loads((ABLATION / "segmentation_manifest.json").read_text())["root"]
    )
    qc = pd.read_csv(ABLATION / "mask_qc.csv", dtype={"image_id": str}).set_index(
        "image_id"
    )
    spots = []
    for ident in rows.image_id:
        with Image.open(processed / qc.loc[ident, "spot_path"]) as image:
            width, height = image.size
            shape = (
                round(width * LONG_EDGE / max(width, height)),
                round(height * LONG_EDGE / max(width, height)),
            )
            values = cv2.resize(
                np.asarray(image.convert("L")), shape, interpolation=cv2.INTER_NEAREST
            )
        spots.append(mask_spots(values, values > 0))
    return spots


def shortlist(data, gallery, query, dot_products):
    truth = data.identity.to_numpy()
    views = data.orientation.to_numpy()
    candidates, diagnostics = [], []
    for row, cosine in zip(query, dot_products, strict=True):
        raw = np.argsort(-cosine, kind="stable")
        global_correct = truth[gallery[raw[0]]] == truth[row]
        known = (truth[gallery] == truth[row]).any()
        same_view = raw[views[gallery[raw]] == views[row]]
        available = (truth[gallery[same_view]] == truth[row]).any()
        route = (
            "same_view_known" if available else "opposite_view_only" if known else "new"
        )
        keep = same_view[:SHORTLIST] if views[row] in VIEWS else []
        diagnostics.append(
            {
                "query": row,
                "image_id": data.image_id[row],
                "identity": truth[row],
                "role": data.role[row],
                "view": views[row],
                "route": route,
                "global_all_views_correct": bool(global_correct),
                **{
                    f"correct_in_top{k}": bool(
                        views[row] in VIEWS
                        and (truth[gallery[same_view[:k]]] == truth[row]).any()
                    )
                    for k in (20, 50, 80)
                },
            }
        )
        for rank, local in enumerate(keep, start=1):
            candidate = gallery[local]
            candidates.append(
                {
                    "query": row,
                    "candidate": candidate,
                    "global_rank": rank,
                    "query_id": data.image_id[row],
                    "gallery_id": data.image_id[candidate],
                    "identity": truth[row],
                    "gallery_identity": truth[candidate],
                    "role": data.role[row],
                    "view": views[row],
                    "global": float(cosine[local]),
                    "truth": truth[candidate] == truth[row],
                }
            )
    return pd.DataFrame(candidates), pd.DataFrame(diagnostics)


def features(data, gallery, query):
    model = Miew().cuda().eval()
    weights = torch.load(OUTPUT / "weights" / f"{SALAMANDER}.pt", weights_only=True)
    checkpoint = model.load_state_dict(weights, strict=False)
    if checkpoint.unexpected_keys:
        raise ValueError("Unexpected MiewID parameters")
    values = []
    for indices, role in ((gallery, "gallery"), (query, "queries")):
        frame = data.loc[indices]
        destination = OUTPUT if role == "gallery" else OUT
        if role != "gallery":
            embed(
                "miew_ft", model, frame, SALAMANDER, role, 512, destination=destination
            )
        values.append(
            embeddings(SALAMANDER, role, "miew_ft", frame, destination=destination)
        )
    return values[1] @ values[0].T


def scale_negative_scores(frame, field):
    negative = frame[field].to_numpy()[frame.role.eq("tuning") & ~frame.truth]
    median, tail = np.quantile(negative, [0.50, 0.99])
    return (frame[field] - median) / max(tail - median, 1e-6)


def best_rows(frame, score):
    return frame.sort_values(
        [score, "global_rank"], ascending=[False, True]
    ).drop_duplicates("query")


def rank_1_tuning(frame, score):
    winners = best_rows(frame[frame.role.eq("tuning")], score)
    return int(winners.truth.sum())


def blend_weights(frame, original, local, *, by_view):
    result = pd.Series(index=frame.index, dtype=float)
    choices = {}
    groups = frame.groupby("view") if by_view else [("pooled", frame)]
    for view, group in groups:
        candidates = group.copy()
        n_correct, chosen = -1, 0
        for weight in WEIGHTS:
            candidates["blended"] = (1 - weight) * candidates[
                original
            ] + weight * candidates[local]
            correct = rank_1_tuning(candidates, "blended")
            if correct > n_correct:
                n_correct, chosen = correct, weight
        result.loc[group.index] = (1 - chosen) * group[original] + chosen * group[local]
        choices[view] = {"local_weight": chosen, "correct_tuning_rank1": n_correct}
    return result, choices


def inner_spot_score(left, right, la, rb, matches):
    if not matches:
        return 0.0
    scores = []
    for context_score, i, j, va, vb in matches[:3]:
        ai = sorted(left.members[i][va])
        bi = sorted(right.members[j][vb])
        ia = cv2.invertAffineTransform(left.transforms[i, va])
        ib = cv2.invertAffineTransform(right.transforms[j, vb])
        pa = la.points[ai] @ ia[:, :2].T + ia[:, 2]
        pb = rb.points[bi] @ ib[:, :2].T + ib[:, 2]
        distances = np.linalg.norm(pa[:, None] - pb[None, :], axis=-1)
        a, b = linear_sum_assignment(
            np.where(distances <= 3, distances, distances + 100)
        )
        ok = distances[a, b] <= 3
        if ok.sum() < 3:
            continue
        # Check the size-normalized outlines only after matching their positions.
        agreement = sum(
            float((la.descriptors[ai[l]] @ rb.descriptors[bi[r]].T).max())
            for l, r in zip(a[ok], b[ok], strict=True)
        )
        scores.append(context_score * agreement / max(len(ai), len(bi)))
    return sum(sorted(scores, reverse=True)[:2]) / 2


def refine(frame, contact, references, singles):
    frame = frame.sort_values(
        ["by_view", "global_rank"], ascending=[False, True]
    ).copy()
    finalists = frame.groupby("query", sort=False).head(FINALISTS).copy()
    finalists["spots"] = [
        inner_spot_score(
            references[row.query],
            references[row.candidate],
            singles[row.query],
            singles[row.candidate],
            contact[row.Index],
        )
        for row in finalists.itertuples()
    ]
    for _, group in finalists.groupby("view"):
        finalists.loc[group.index, "scaled_spots"] = scale_negative_scores(
            group, "spots"
        )
    score, choices = blend_weights(finalists, "by_view", "scaled_spots", by_view=True)
    # Stage three only changes ordering within the five finalists. Scores used
    # for rejection come from this same calibrated finalist ranking.
    finalists["cascade"] = score
    frame["spots"] = finalists.spots
    frame["cascade"] = finalists.cascade
    return frame, choices


def acceptance(winners, score):
    """Calibrate rejection separately by view from tuning queries from novel animals."""
    thresholds = {}
    for view, group in winners.groupby("view"):
        negative = group.loc[
            group.role.eq("tuning") & group.route.eq("new"), score
        ].to_numpy()
        if not len(negative):
            raise ValueError(f"No novel tuning queries for {view}")
        budget = len(negative) // 20
        # With >= as the acceptance rule, move beyond a tied boundary.
        boundary = np.sort(negative)[::-1][budget]
        thresholds[view] = float(np.nextafter(boundary, np.inf))
    return winners[score] >= winners.view.map(thresholds), thresholds


def evaluate(frame, routes, score):
    eligible = frame.loc[frame[score].notna()]
    winners = best_rows(eligible, score).merge(
        routes[["query", "route"]], on="query", validate="one_to_one"
    )
    winners["accepted"], thresholds = acceptance(winners, score)
    report = {}
    for name, group in [("all", winners), *winners.groupby("view")]:
        hold = group[group.role.eq("holdout")]
        known, novel = hold.route.eq("same_view_known"), hold.route.eq("new")
        report[name] = {
            "same_view_known_queries": int(known.sum()),
            "correct_rank1": int((known & hold.truth).sum()),
            "correct_rank1_accepted": int((known & hold.truth & hold.accepted).sum()),
            "novel_queries": int(novel.sum()),
            "novel_false_accept": int((novel & hold.accepted).sum()),
        }
    return report, thresholds, winners


def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    OUT.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(ABLATION / "input_rows.csv", dtype=str).fillna("")
    gallery = data.index[data.role.eq("gallery")].to_numpy()
    query = data.index[data.role.isin(["tuning", "holdout"])].to_numpy()
    if len(gallery) != 560 or len(query) != 828 or not data.image_id.is_unique:
        raise ValueError("Unexpected training gallery or evaluation split")
    frame, routes = shortlist(data, gallery, query, features(data, gallery, query))
    _, indices = archive_rows(D_ARCHIVE, data)
    counts = np.load(D_SCORES / "scores.npy", mmap_mode="r")
    frame["method_d"] = counts[indices[frame["query"]], indices[frame["candidate"]]]
    if not np.isfinite(frame.method_d).all():
        raise ValueError("Method D coverage differs from chosen shortlist")
    orientations = data.orientation.to_numpy()
    identities = data.identity.to_numpy()
    full_d_correct = []
    for row in routes.itertuples():
        options = gallery[orientations[gallery] == row.view]
        local = counts[indices[row.query], indices[options]]
        full_d_correct.append(
            bool(
                len(local)
                and local.max() > 0
                and identities[options[local.argmax()]] == row.identity
            )
        )
    routes["d_full_correct"] = full_d_correct
    routes.to_csv(OUT / "queries.csv", index=False)

    active = np.union1d(frame["query"], frame["candidate"])
    spots = masks(data.loc[active])
    spatial = {i: few_patches(s) for i, s in zip(active, spots, strict=True)}
    isolated = {i: single_patches(s) for i, s in zip(active, spots, strict=True)}
    del spots
    print(f"MOTIFS {len(active)} photos; {len(frame)} candidate pairs", flush=True)
    contact = {
        row.Index: correspondences(spatial[row.query], spatial[row.candidate])
        for row in frame.itertuples()
    }
    frame["patch"] = [average_top_three(contact[row]) for row in frame.index]
    for _, group in frame.groupby("view"):
        for raw in ("global", "patch", "method_d"):
            frame.loc[group.index, f"scaled_{raw}"] = scale_negative_scores(group, raw)
    frame["pooled"], pooled = blend_weights(
        frame, "scaled_global", "scaled_patch", by_view=False
    )
    frame["by_view"], by_view = blend_weights(
        frame, "scaled_global", "scaled_patch", by_view=True
    )
    frame["method_d_with_patches"], d_fusion = blend_weights(
        frame, "scaled_method_d", "scaled_patch", by_view=True
    )
    frame, last = refine(frame, contact, spatial, isolated)
    holdout = routes[routes.role.eq("holdout")]
    report = {
        "shortlist": {
            route: {
                "queries": len(group),
                "rank1_correct_global_all_views": int(
                    group.global_all_views_correct.sum()
                ),
                "rank1_correct_d_full_same_view": int(
                    group.d_full_correct.eq(True).sum()
                ),
                **{
                    f"with_true_reference_in_same_view_top{k}": int(
                        group[f"correct_in_top{k}"].sum()
                    )
                    for k in (20, 50, 80)
                },
            }
            for route, group in holdout.groupby("route")
        },
        "weights": {
            "pooled": pooled,
            "by_view": by_view,
            "spots": last,
            "d_with_patches": d_fusion,
        },
        "evaluation": {},
    }
    for score in (
        "global",
        "method_d",
        "pooled",
        "by_view",
        "cascade",
        "method_d_with_patches",
    ):
        metrics, thresholds, winners = evaluate(frame, routes, score)
        report["evaluation"][score] = {
            "holdout": metrics,
            "rejection_thresholds": thresholds,
        }
        winners.to_csv(OUT / f"winners_{score}.csv", index=False)
        print(score, metrics["all"], flush=True)
    frame.to_csv(OUT / "candidate_scores.csv", index=False)
    write_json(OUT / "metrics.json", report)


if __name__ == "__main__":
    main()
