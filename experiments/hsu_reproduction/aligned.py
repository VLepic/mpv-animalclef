"""Evaluate the published HSU settings with recomputed evidence and weights."""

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
    ALIGNED,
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
from experiments.hsu_reproduction.features import Miew, embed
from experiments.hsu_reproduction.local import LocalEvidence, calibration_rows
from experiments.hsu_reproduction.refine import (
    flip_similarity,
    lizard_evidence,
    stage_b_published,
    stage_c_lizard,
    stage_c_salamander,
    stage_c_turtle,
    stage_d_lizard,
    stage_f_turtle,
)
from experiments.hsu_reproduction.run import (
    STAGES,
    csv_atomic,
    load_partition,
    stage_metrics,
    validate_baselines,
)
from experiments.hsu_reproduction.stage_a import (
    embeddings,
    fit_calibrations,
    neighbor_mask,
    stage_a,
)
from baseline.evaluation import make_submission
from baseline.features import write_json
from lynx_experiments.local import file_hash

POINTS = 1024
SHORTLIST = 300
CALIBRATION_IMAGES = 200


class ShortlistEvidence:
    """The published SeaTurtle C/F matcher cache covers a B=50 shortlist."""

    def __init__(self, engine, similarity, size):
        self.engine = engine
        top = neighbor_mask(similarity, size)
        self.allowed = top | top.T

    def counts(self, pairs):
        left, right = pairs.T
        keep = self.allowed[left, right]
        result = np.zeros(len(pairs), dtype=np.int16)
        result[keep] = self.engine.counts(pairs[keep])
        return result


def lynx_mirror(rows, split):
    path = OUTPUT / "embeddings" / LYNX / f"{split}_miew_flip.npz"
    if not path.exists():
        with torch.inference_mode():
            embed("miew_flip", Miew().cuda().eval(), rows, LYNX, split, 512, flip=True)
    return embeddings(LYNX, split, "miew_flip", rows)


def run_species(kind, split, rows, calibration, primary_root, shortlist):
    local = LocalEvidence(kind, split, rows, POINTS)
    first, a, _ = stage_a(
        kind,
        split,
        rows,
        local,
        calibration,
        shortlist,
        primary_root=primary_root,
        centroid_shortlist=None,
    )
    b, c, d, e, f = a, a, a, a, a
    if kind == LYNX:
        raw = embeddings(kind, split, "miew", rows)
        mirror = LocalEvidence(kind, split, rows, POINTS, flip=True)
        b = stage_b_published(rows, a, raw, lynx_mirror(rows, split), local, mirror)
        c, d, e, f = b, b, b, b
    elif kind == SALAMANDER:
        miew = embeddings(kind, split, "miew", rows)
        precise = LocalEvidence(kind, split, rows, 2048, side=768)
        c = stage_c_salamander(rows, b, miew, precise, published=True)
        # The release's entry point passes the Stage E input through.
        d, e, f = c, c, c
    elif kind == TURTLE:
        original = embeddings(kind, split, "miew_ft", rows)
        flipped = embeddings(kind, split, "miew_ft_flip", rows)
        sim = flip_similarity(original, flipped)
        precise = ShortlistEvidence(
            LocalEvidence(kind, split, rows, 1024, side=1024), sim, 50
        )
        c = stage_c_turtle(b, original, sim, precise)
        d, e = c, c
        f = stage_f_turtle(rows, e, sim, precise)
    else:
        pairs, aliked, sift = lizard_evidence(rows)
        c = stage_c_lizard(b, pairs, aliked, sift)
        d = stage_d_lizard(rows, pairs, aliked, sift)
        e, f = d, d
    return dict(zip(STAGES, (first, a, b, c, d, e, f), strict=True))


def calibrators(kind, gallery, root):
    sample = calibration_rows(gallery, CALIBRATION_IMAGES)
    local = LocalEvidence(kind, "gallery200", sample, POINTS)
    return fit_calibrations(
        kind, gallery, local, sample=sample, full_global=True, primary_root=root
    )


def summarize(metadata, sample, views, dest, training, shortlist):
    report = {
        "training": training,
        "points": POINTS,
        "shortlist": shortlist,
        "calibration_images": CALIBRATION_IMAGES,
        "stage_metrics": [],
        "combined_holdout_ari": {},
        "exports": {},
    }
    (
        report["pre_hsu_pipeline_holdout_at_same_ids"],
        report["pre_hsu_pipeline_combined_ari"],
    ) = validate_baselines(views)
    submitted = json.loads((OUTPUT / "combined_k80_p512" / "metrics.json").read_text())
    report["submission_58532464_combined_holdout_ari"] = submitted[
        "combined_holdout_ari"
    ]["F"]
    report["submission_58532464_by_species"] = {
        row["dataset"]: row["ari"]
        for row in submitted["stage_metrics"]
        if row["split"] == "holdout" and row["stage"] == "F"
    }
    for split in ("holdout", "test"):
        pieces = []
        expected = [kind for kind in SPECIES if len(views[kind][split])]
        for kind in expected:
            source = dest / "partitions" / f"{kind}_{split}.npz"
            if not source.exists():
                continue
            rows = views[kind][split]
            table = rows[["image_id", "identity"]].copy()
            for phase, labels in load_partition(source, rows).items():
                report["stage_metrics"].append(
                    stage_metrics(kind, split, rows, phase, labels)
                )
                table[phase] = [
                    f"cluster_{kind}_hsu_aligned_{label}" for label in labels
                ]
            pieces.append(table)
        if len(pieces) != len(expected):
            continue
        table = pd.concat(pieces, ignore_index=True)
        if split == "holdout":
            csv_atomic(table, dest / "holdout.csv")
            report["combined_holdout_ari"] = {
                name: float(adjusted_rand_score(table.identity, table[name]))
                for name in STAGES
            }
        else:
            prediction = table[["image_id", "F"]].rename(columns={"F": "cluster"})
            submission = make_submission(metadata, sample, prediction)
            path = dest / f"submission_hsu_aligned_{training}.csv"
            csv_atomic(submission, path)
            report["exports"]["submission"] = {
                "path": str(path.relative_to(ROOT)),
                "sha256": file_hash(path),
            }
    write_json(dest / "metrics.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", choices=("short", "long"), default="long")
    parser.add_argument(
        "--split", choices=("holdout", "test", "both"), default="holdout"
    )
    parser.add_argument("--shortlist", type=int, default=SHORTLIST)
    args = parser.parse_args()
    if args.shortlist < 1:
        parser.error("shortlist must be positive")
    cv2.setNumThreads(1)
    cv2.setRNGSeed(2026)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    metadata, sample, views = splits()
    requested = ("holdout", "test") if args.split == "both" else (args.split,)
    dest = ALIGNED / f"{args.training}_k{args.shortlist}_p{POINTS}"
    dest.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / "run.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for kind in SPECIES:
            root = (
                ALIGNED
                if args.training == "long" and kind in (LYNX, SALAMANDER)
                else OUTPUT
            )
            calibration = None
            for split in requested:
                rows = views[kind][split]
                path = dest / "partitions" / f"{kind}_{split}.npz"
                if not len(rows) or path.exists():
                    continue
                # Turtle and lizard embeddings are shared between training variants.
                previous = (
                    ALIGNED
                    / f"short_k{args.shortlist}_p{POINTS}"
                    / "partitions"
                    / path.name
                )
                started = time.monotonic()
                if (
                    args.training == "long"
                    and kind in (TURTLE, LIZARD)
                    and previous.exists()
                ):
                    result = load_partition(previous, rows)
                else:
                    if kind != LIZARD and calibration is None:
                        calibration = calibrators(kind, views[kind]["gallery"], root)
                    result = run_species(
                        kind, split, rows, calibration, root, args.shortlist
                    )
                atomic_npz(
                    path, image_ids=np.asarray(rows.image_id, dtype=str), **result
                )
                summarize(metadata, sample, views, dest, args.training, args.shortlist)
                stats = stage_metrics(kind, split, rows, "F", result["F"])
                print(
                    f"ALIGNED {args.training} {kind} {split} ari={stats['ari']} clusters={stats['clusters']} {time.monotonic() - started:.1f}s",
                    flush=True,
                )
                torch.cuda.empty_cache()
        summarize(metadata, sample, views, dest, args.training, args.shortlist)


if __name__ == "__main__":
    main()
