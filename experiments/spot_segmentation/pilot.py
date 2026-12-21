"""Prepare an identity-disjoint spot-matching pilot on the tuning partition."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw
from sklearn.metrics import adjusted_rand_score

from experiments.hsu_reproduction.data import DATA, LYNX, OUTPUT, ROOT, SALAMANDER, SEED
from experiments.hsu_reproduction.features import Miew, embed
from experiments.hsu_reproduction.stage_a import embeddings
from baseline.features import write_json

HERE = Path(__file__).resolve().parent
ABLATION = ROOT / "outputs/salamander_ablation"
REFERENCE = OUTPUT / "combined_k80_p512"
VIEWS = {SALAMANDER: ("top", "right"), LYNX: ("left", "right")}
LONG_EDGE = 384


def reference_checks():
    receipt = json.loads((REFERENCE / "kaggle_result.json").read_text())
    digest = hashlib.sha256(
        (REFERENCE / "submission_hsu_combined.csv").read_bytes()
    ).hexdigest()
    if digest != receipt["submission_sha256"]:
        raise ValueError("Unexpected submission checksum")
    hold = pd.read_csv(REFERENCE / "holdout.csv", dtype=str).set_index("image_id")
    d = pd.read_csv(ABLATION / "D_spots_local_holdout.csv", dtype=str).set_index(
        "image_id"
    )
    m = hold.loc[hold.index.intersection(d.index)]
    d = d.loc[m.index]
    if len(hold) != 1152 or len(m) != 384 or not m.identity.equals(d.identity):
        raise ValueError("Unexpected reference IDs or labels")
    i, j = np.triu_indices(len(m), 1)

    def same(values):
        a = values.to_numpy()
        return a[i] == a[j]

    truth, hsu, spots = same(m.identity), same(m.F), same(d.cluster)
    concordant = [int((hsu & spots & t).sum()) for t in (truth, ~truth)]
    hsu_only = [int((hsu & ~spots & t).sum()) for t in (truth, ~truth)]
    if concordant != [120, 1] or hsu_only != [50, 146]:
        raise ValueError("Pair-count control failed")
    ari = {"combined": adjusted_rand_score(hold.identity, hold.F)}
    for kind in VIEWS:
        subset = hold[hold.identity.str.startswith(kind)]
        ari[kind] = adjusted_rand_score(subset.identity, subset.F)
    return {
        "sha256": digest,
        "ari": ari,
        "pairs_both": concordant,
        "pairs_hsu_only": hsu_only,
    }


def select_rows(kind, data):
    rng = np.random.default_rng(SEED)
    subset = data[data.dataset.eq(kind)]
    gallery = set(subset.loc[subset.role.eq("gallery"), "identity"])
    tuning = subset[subset.role.eq("tuning") & ~subset.identity.isin(gallery)]
    tuning = tuning[tuning.orientation.isin(VIEWS[kind])].copy()
    tuning["source_sha256"] = [
        hashlib.sha256((DATA / relative).read_bytes()).hexdigest()
        for relative in tuning.path
    ]
    collisions = tuning.groupby("source_sha256").identity.transform("nunique").gt(1)
    tuning = tuning.loc[~collisions].drop_duplicates("source_sha256")
    identities = sorted(tuning.identity.unique())
    repeat = (
        tuning.groupby(["orientation", "identity"]).size().unstack(fill_value=0) >= 2
    )
    per_view = 6 if kind == SALAMANDER else 3
    for _ in range(2048):
        shuffled = list(rng.permutation(identities))
        folds = (shuffled[::2], shuffled[1::2])
        if all((repeat[fold].sum(axis=1) >= per_view).all() for fold in folds):
            break
    else:
        raise ValueError(f"Cannot balance repeat views for {kind}")
    rows = []
    for fold, candidates in zip(("selection", "evaluation"), folds):
        used = set()
        for view in VIEWS[kind]:
            pool = tuning[tuning.orientation.eq(view)]
            groups = {k: part for k, part in pool.groupby("identity", sort=False)}
            available = [
                k for k in candidates if k not in used and len(groups.get(k, [])) >= 2
            ]
            if len(available) < per_view:
                available += [
                    k for k in candidates if k in used and len(groups.get(k, [])) >= 2
                ]
            if len(available) < per_view:
                raise ValueError(f"Not enough repeat views for {kind} {fold} {view}")
            for name in available[:per_view]:
                group = groups[name].sample(frac=1, random_state=SEED)
                dates = (
                    group.drop_duplicates("date") if group.date.ne("").any() else group
                )
                group = pd.concat([dates, group.drop(index=dates.index)]).head(
                    4 if kind == SALAMANDER else 5
                )
                rows.append(group.assign(fold=fold))
                used.add(name)
    selected = (
        pd.concat(rows, ignore_index=True)
        .sort_values("image_id")
        .reset_index(drop=True)
    )
    selected["annotation_id"] = [f"{i:03d}" for i in range(1, len(selected) + 1)]
    if selected.groupby("identity").fold.nunique().max() != 1:
        raise ValueError("Identity spans both folds")
    return selected


def candidate_pairs(rows, vectors):
    records = []
    similarity = vectors @ vectors.T
    for (fold, view), group in rows.groupby(["fold", "orientation"]):
        indices = group.index.to_numpy()
        cross = rows.identity.to_numpy()
        candidates = set()
        for i in indices:
            others = indices[cross[indices] != cross[i]]
            near = others[np.argsort(-similarity[i, others], kind="stable")[:12]]
            candidates.update(tuple(sorted((i, j))) for j in near)
        for offset, i in enumerate(indices):
            for j in indices[offset + 1 :]:
                if cross[i] == cross[j]:
                    candidates.add((i, j))
        for i, j in sorted(candidates):
            records.append(
                {
                    "left": int(i),
                    "right": int(j),
                    "fold": fold,
                    "view": view,
                    "left_id": rows.image_id[i],
                    "right_id": rows.image_id[j],
                    "same_identity": bool(cross[i] == cross[j]),
                    "cosine": float(similarity[i, j]),
                }
            )
    return pd.DataFrame(records)


def crop_salamander(image_id, root, qc):
    row = qc.loc[image_id]
    rgb = np.asarray(Image.open(root / row.rgb_path).convert("RGB"))
    mask = np.asarray(Image.open(root / row.mask_path).convert("L")) > 0
    left, top, right, bottom = json.loads(row.crop_box)
    mask = mask[top:bottom, left:right]
    spots = np.asarray(Image.open(root / row.spot_path).convert("L")) > 0
    if (
        mask.shape != rgb.shape[:2]
        or spots.shape != mask.shape
        or (spots & ~mask).any()
    ):
        raise ValueError(f"Crop geometry mismatch for {image_id}")
    return rgb, mask, spots


def pilot_images(kind, rows, destination):
    source = destination / "annotation_inputs"
    source.mkdir(exist_ok=True)
    root = Path(
        json.loads((ABLATION / "segmentation_manifest.json").read_text())["root"]
    )
    qc = pd.read_csv(ABLATION / "mask_qc.csv", dtype={"image_id": str}).set_index(
        "image_id"
    )
    for row in rows.itertuples(index=False):
        if kind == SALAMANDER:
            rgb, body, spots = crop_salamander(row.image_id, root, qc)
        else:
            rgb = np.asarray(Image.open(DATA / row.path).convert("RGB"))
            body = rgb.max(axis=2) > 5
            spots = np.zeros_like(body)
        height, width = body.shape
        size = (
            round(width * LONG_EDGE / max(width, height)),
            round(height * LONG_EDGE / max(width, height)),
        )
        path = source / row.annotation_id
        Image.fromarray(cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)).save(
            path.with_suffix(".png")
        )
        for name, mask in (("body", body), ("spots", spots)):
            resized = cv2.resize(
                mask.astype("uint8"), size, interpolation=cv2.INTER_NEAREST
            )
            Image.fromarray(resized * 255).save(
                path.with_name(f"{path.name}_{name}.png")
            )
    montage(kind, rows, destination)


def montage(kind, rows, destination):
    """Make ID-only annotation sheets at the exact coordinate scale of the PNGs."""
    source = destination / "annotation_inputs"
    columns = 2
    panel = 400
    height = 416
    for k in range(0, len(rows), 6 if kind == LYNX else 8):
        count = 6 if kind == LYNX else 8
        annotations = rows.annotation_id.iloc[k : k + count]
        sheet = Image.new(
            "RGB",
            (panel * columns, height * ((len(annotations) + 1) // 2)),
            (24, 24, 24),
        )
        draw = ImageDraw.Draw(sheet)
        for n, ident in enumerate(annotations):
            x, y = n % columns * panel, n // columns * height
            rgb = Image.open(source / f"{ident}.png").convert("RGB")
            draw.text(
                (x + 5, y + 2),
                f"#{ident}  RGB {rgb.width} × {rgb.height}",
                fill="white",
            )
            sheet.paste(rgb, (x + 5, y + 18))
            if kind == SALAMANDER:
                spots = Image.open(source / f"{ident}_spots.png").convert("L")
                thumb = rgb.copy()
                thumb.thumbnail((210, 105))
                alpha = spots.resize(thumb.size, Image.Resampling.NEAREST).point(
                    lambda p: p // 2
                )
                tinted = Image.composite(
                    Image.new("RGB", thumb.size, (0, 215, 255)), thumb, alpha
                )
                yy = y + 20 + rgb.height
                if yy + thumb.height < y + height:
                    sheet.paste(tinted, (x + 5, yy))
        sheet.save(destination / f"sheet_{k // count + 1:02d}.png")


def prepare(kind):
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision("high")
    destination = HERE / "runs" / kind
    destination.mkdir(parents=True, exist_ok=True)
    checks = reference_checks()
    write_json(HERE / "runs" / "reference.json", checks)
    metadata = pd.read_csv(
        ROOT / "outputs/baseline/split_manifest.csv", dtype=str
    ).fillna("")
    rows = select_rows(kind, metadata)
    cache = destination / "embeddings" / kind / "pilot_miew_ft.npz"
    if not cache.exists():
        model = Miew().cuda().eval()
        weights = torch.load(OUTPUT / "weights" / f"{kind}.pt", weights_only=True)
        if model.load_state_dict(weights, strict=False).unexpected_keys:
            raise ValueError("Unexpected fine-tuned weights")
        embed("miew_ft", model, rows, kind, "pilot", 512, destination=destination)
    vectors = embeddings(kind, "pilot", "miew_ft", rows, destination=destination)
    pairs = candidate_pairs(rows, vectors)
    rows.to_csv(destination / "splits.csv", index=False)
    pairs.to_csv(destination / "pairs.csv", index=False)
    pilot_images(kind, rows, destination)
    print(pairs.groupby(["fold", "view", "same_identity"]).size(), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("species", choices=("salamander", "lynx"))
    args = p.parse_args()
    prepare({"salamander": SALAMANDER, "lynx": LYNX}[args.species])


if __name__ == "__main__":
    main()
