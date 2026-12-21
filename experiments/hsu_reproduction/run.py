"""Rebuild all six stages and validate them on a fixed gallery-disjoint holdout."""

from __future__ import annotations

import argparse
import fcntl
import json
import time

import cv2
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import adjusted_rand_score

from experiments.hsu_reproduction.data import (
    LIZARD,
    LYNX,
    OUTPUT,
    ROOT,
    SALAMANDER,
    SPECIES,
    TURTLE,
    atomic_npz,
    splits,
)
from experiments.hsu_reproduction.local import POINTS, LocalEvidence, calibration_rows
from experiments.hsu_reproduction.refine import (
    flip_similarity,
    lizard_evidence,
    stage_b,
    stage_c_lizard,
    stage_c_salamander,
    stage_c_turtle,
    stage_d_lizard,
    stage_f_turtle,
)
from experiments.hsu_reproduction.regions import fit_region_rule, region_features, stage_e
from experiments.hsu_reproduction.stage_a import (
    cosine,
    embeddings,
    fit_calibrations,
    stage_a,
)
from baseline.evaluation import make_submission
from baseline.features import write_json
from lynx_experiments.local import file_hash

DEFAULT_SHORTLIST = 80
STAGES = ("A_HDBSCAN", "A", "B", "C", "D", "E", "F")
VARIANT_DATASET = {
    "turtle_guard": TURTLE,
    "turtle_no_a_merge": TURTLE,
    "lizard_spots": LIZARD,
}
BASELINES = {
    LYNX: ROOT / "experiments/results/03_reciprocal_neighbors/holdout.csv",
    SALAMANDER: ROOT / "outputs/salamander_ablation/D_spots_local_holdout.csv",
    TURTLE: ROOT / "outputs/baseline/holdout_predictions.csv",
}


def csv_atomic(frame, path):
    temporary = path.with_suffix(".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def get_models(kind, gallery, args):
    if kind == LIZARD:
        return None, None
    sample = calibration_rows(gallery)
    calibration = LocalEvidence(kind, "gallery", sample, args.points)
    calibrators = fit_calibrations(kind, gallery, calibration)
    if kind != SALAMANDER:
        return calibrators, None
    regions = region_features(sample, "gallery")
    archive = pd.Series(np.arange(len(gallery)), index=gallery.image_id)
    raw = embeddings(kind, "gallery", "miew", gallery)[
        archive.loc[sample.image_id].to_numpy()
    ]
    classifier = fit_region_rule(sample, cosine(raw), regions)
    return calibrators, classifier


def route(kind, split, rows, local, calibrators, classifier, args):
    rerank = args.variant == "reciprocal" or (
        args.variant == "combined" and kind in (LYNX, SALAMANDER)
    )
    initial, a, _ = stage_a(
        kind,
        split,
        rows,
        local,
        calibrators,
        args.shortlist,
        reciprocal_weight=0.25 if rerank else 0.0,
        local_support_only=args.variant == "local_support",
        skip_representatives=kind == TURTLE
        and args.variant in ("turtle_no_a_merge", "combined"),
    )
    b, c, d, e, f = a, a, a, a, a
    if kind == LYNX:
        primary = embeddings(kind, split, "miew_ft", rows)
        mirror = LocalEvidence(kind, split, rows, args.points, flip=True)
        b = stage_b(rows, a, primary, local, mirror, args.shortlist)
        c, d, e, f = b, b, b, b
    elif kind == SALAMANDER:
        miew = embeddings(kind, split, "miew", rows)
        c = stage_c_salamander(rows, b, miew, local)
        d = c
        e = stage_e(rows, d, cosine(miew), region_features(rows, split), classifier)
        f = e
    elif kind == TURTLE:
        original = embeddings(kind, split, "miew_ft", rows)
        flipped = embeddings(kind, split, "miew_ft_flip", rows)
        similar = flip_similarity(original, flipped)
        c = stage_c_turtle(b, original, similar, local)
        d, e = c, c
        f = stage_f_turtle(
            rows, e, similar, local, selective_split=args.variant == "turtle_guard"
        )
    else:
        pairs, aliked, sift = lizard_evidence(rows)
        c = stage_c_lizard(b, pairs, aliked, sift)
        d = stage_d_lizard(
            rows, pairs, aliked, sift, spot_variant=args.variant == "lizard_spots"
        )
        e, f = d, d
    return dict(zip(STAGES, (initial, a, b, c, d, e, f), strict=True))


def stage_metrics(kind, split, rows, phase, labels):
    counts = np.bincount(labels)
    return {
        "dataset": kind,
        "split": split,
        "stage": phase,
        "images": len(rows),
        "clusters": int(np.count_nonzero(counts)),
        "singletons": int(np.count_nonzero(counts == 1)),
        "largest_cluster": int(counts.max()),
        "pairs": int((counts * (counts - 1) // 2).sum()),
        "ari": float(adjusted_rand_score(rows.identity, labels))
        if split == "holdout"
        else None,
    }


def load_partition(path, rows):
    with np.load(path, allow_pickle=False) as archive:
        if archive["image_ids"].tolist() != rows.image_id.tolist():
            raise ValueError(f"Outdated partition for {path}")
        return {name: archive[name] for name in STAGES}


def validate_baselines(views):
    results = []
    details = []
    for kind, path in BASELINES.items():
        rows = views[kind]["holdout"]
        old = pd.read_csv(path, dtype="string").set_index("image_id")
        matched = old.loc[rows.image_id]
        if matched.identity.tolist() != rows.identity.tolist():
            raise ValueError(f"Local baseline identity mismatch for {kind}")
        labels = matched.cluster.to_numpy()
        results.append(
            {"dataset": kind, "ari": float(adjusted_rand_score(rows.identity, labels))}
        )
        details.append(
            pd.DataFrame({"identity": rows.identity, "cluster": labels, "kind": kind})
        )
    joined = pd.concat(details, ignore_index=True)
    overall = adjusted_rand_score(joined.identity, joined.kind + "_" + joined.cluster)
    return results, float(overall)


def run(args, dest):
    metadata, sample, views = splits()
    requested = ("holdout", "test") if args.split == "both" else (args.split,)
    trials = []
    for kind in SPECIES:
        stages = {}
        to_run = [split for split in requested if len(views[kind][split])]
        paths = {split: dest / "partitions" / f"{kind}_{split}.npz" for split in to_run}
        ref = OUTPUT / f"reference_k{args.shortlist}_p{args.points}" / "partitions"
        reused = {
            split: ref / path.name
            for split, path in paths.items()
            if args.variant in VARIANT_DATASET
            and VARIANT_DATASET[args.variant] != kind
            and (ref / path.name).exists()
        }
        if any(
            not path.exists() and split not in reused for split, path in paths.items()
        ):
            calibrators, classifier = get_models(kind, views[kind]["gallery"], args)
        for split in to_run:
            rows = views[kind][split]
            path = paths[split]
            if path.exists():
                stages[split] = load_partition(path, rows)
            elif split in reused:
                stages[split] = load_partition(reused[split], rows)
                atomic_npz(
                    path,
                    image_ids=np.asarray(rows.image_id, dtype=str),
                    **stages[split],
                )
            else:
                print(f"ROUTE {args.variant} {kind} {split}", flush=True)
                local = LocalEvidence(kind, split, rows, args.points)
                stages[split] = route(
                    kind, split, rows, local, calibrators, classifier, args
                )
                atomic_npz(
                    path,
                    image_ids=np.asarray(rows.image_id, dtype=str),
                    **stages[split],
                )
                del local
                torch.cuda.empty_cache()
            for name, labels in stages[split].items():
                trials.append(stage_metrics(kind, split, rows, name, labels))
            after = trials[-1]
            print(
                f"DONE {kind} {split} clusters={after['clusters']} ari={after['ari']}",
                flush=True,
            )
    reference_metrics, combined_baseline = validate_baselines(views)
    combined = {}
    out_files = {}
    for split in requested:
        tables = []
        for kind in SPECIES:
            rows = views[kind][split]
            if len(rows):
                labels = load_partition(
                    dest / "partitions" / f"{kind}_{split}.npz", rows
                )
                table = rows[["image_id", "identity"]].copy()
                for name, ids in labels.items():
                    table[name] = [f"cluster_{kind}_hsu_{value}" for value in ids]
                tables.append(table)
        table = pd.concat(tables, ignore_index=True)
        if split == "test":
            csv = make_submission(
                metadata,
                sample,
                table[["image_id", "F"]].rename(columns={"F": "cluster"}),
            )
            path = dest / f"submission_hsu_{args.variant}.csv"
            csv_atomic(csv, path)
            out_files["submission"] = {
                "path": str(path.relative_to(ROOT)),
                "sha256": file_hash(path),
            }
        else:
            csv_atomic(table, dest / "holdout.csv")
            for name in STAGES:
                combined[name] = float(adjusted_rand_score(table.identity, table[name]))
    report = {
        "variant": args.variant,
        "shortlist": args.shortlist,
        "points": args.points,
        "stage_metrics": trials,
        "combined_holdout_ari": combined,
        "current_pipeline_holdout_at_same_ids": reference_metrics,
        "current_pipeline_combined_ari": combined_baseline,
        "exports": out_files,
    }
    first = dest / "metrics.json"
    if first.exists():
        old = json.loads(first.read_text())
        other = [
            record
            for record in old["stage_metrics"]
            if record["split"] not in requested
        ]
        report["stage_metrics"] = other + trials
        report["combined_holdout_ari"] = old["combined_holdout_ari"] | combined
        report["exports"] = old["exports"] | out_files
    write_json(first, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("holdout", "test", "both"), default="both")
    parser.add_argument(
        "--variant",
        choices=(
            "reference",
            "reciprocal",
            "local_support",
            "turtle_guard",
            "turtle_no_a_merge",
            "lizard_spots",
            "combined",
        ),
        default="reference",
    )
    parser.add_argument("--shortlist", type=int, default=DEFAULT_SHORTLIST)
    parser.add_argument("--points", type=int, default=POINTS)
    args = parser.parse_args()
    if args.shortlist < 1 or args.points < 128:
        parser.error("shortlist must be positive and points must be at least 128")
    cv2.setNumThreads(1)
    cv2.setRNGSeed(2026)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    dest = OUTPUT / f"{args.variant}_k{args.shortlist}_p{args.points}"
    dest.mkdir(exist_ok=True, parents=True)
    start = time.monotonic()
    with (OUTPUT / "run.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args, dest)
    print(f"COMPLETED {args.variant} {time.monotonic() - start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
