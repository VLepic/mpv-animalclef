"""Freeze archived local merge proposals and produce anonymized pair and context panels."""

from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageFont, ImageOps

from experiments.hsu_reproduction.data import DATA, LIZARD, LYNX, ROOT, SALAMANDER, TURTLE

OUT = Path(__file__).resolve().parent
EXPERIMENTS = ROOT / "experiments"
PREV = EXPERIMENTS / "salamander_astra_checks"
META = pd.read_csv(DATA / "metadata.csv").set_index("image_id")
BEST = (
    pd.read_csv(EXPERIMENTS / "salamander_unordered/submission_unordered_spots.csv")
    .set_index("image_id")
    .cluster
)
CROPS = {
    s: next((ROOT / "outputs/animal_sam_ablation" / s / "processed").glob("*/rgb"))
    for s in (LYNX, TURTLE)
}
CROPS[LIZARD] = EXPERIMENTS / "results/07_lizard_hsu_graph/crops/body"
FONT = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 21)


def photo(i):
    s = META.at[i, "dataset"]
    if s in CROPS:
        with Image.open(CROPS[s] / f"{i}.png") as im:
            return im.convert("RGB")
    from experiments.salamander_gland.local import HEAD, RECORDS

    with Image.open(DATA / META.at[i, "path"]) as im:
        body = im.crop(RECORDS[i]["crop_box"]).convert("RGB")
    head = body.crop(HEAD[str(i)]["box_in_body"])
    output = Image.new("RGB", (680, 280))
    for img, x, w in [(body, 0, 370), (head, 370, 310)]:
        img = ImageOps.contain(img, (w, 280))
        output.paste(img, (x + (w - img.width) // 2, (280 - img.height) // 2))
    return output


def additional(base, a, b):
    others = base.index[(base == base.at[a]) & (base.index != a)]

    def quality(i):
        with Image.open(CROPS[META.at[i, "dataset"]] / f"{i}.png") as img:
            w, h = img.size
        return (META.at[i, "orientation"] == META.at[b, "orientation"], min(w, h), -i)

    return max(others, key=quality) if len(others) else None


def draw(case, photos, folder):
    w, h = 512, 370
    canvas = Image.new("RGB", (w * 2, h * ((len(photos) + 1) // 2)), (27, 27, 27))
    d = ImageDraw.Draw(canvas)
    for idx, (tag, i) in enumerate(photos):
        if pd.isna(i):
            continue
        x, y = idx % 2 * w, idx // 2 * h
        d.text((x + 7, y + 2), f"{case:02}  {tag}", font=FONT)
        tile = ImageOps.contain(photo(int(i)), (w - 5, h - 30))
        canvas.paste(
            tile, (x + (w - tile.width) // 2, y + 29 + (h - 30 - tile.height) // 2)
        )
    folder.mkdir(exist_ok=True)
    canvas.save(folder / f"{case:02}.jpg", quality=92)


def main():
    cases, groups = [], []

    def record(s, role, a, b, base=None):
        a, b = int(a), int(b)
        xa = xb = None
        if base is not None:
            assert base.at[a] != base.at[b]
            xa, xb = additional(base, a, b), additional(base, b, a)
        cases.append(
            {"species": s, "role": role, "a": a, "b": b, "extra_a": xa, "extra_b": xb}
        )

    def save_base(s, role, base):
        groups.append(
            pd.DataFrame(
                {
                    "species": s,
                    "role": role,
                    "image_id": base.index,
                    "base": base.astype(str).to_numpy(),
                }
            )
        )

    def controls(s, frame, key):
        # Balanced stress sample, distinct animals across examples, no natural-queue individuals if feasible.
        used = set()
        for truth in (False, True):
            count = 0
            for r in frame.sort_values(
                key, ascending=False, kind="stable"
            ).itertuples():
                a, b = int(r.image_a), int(r.image_b)
                u, v = META.at[a, "identity"], META.at[b, "identity"]
                if (u == v) != truth or {u, v} & used:
                    continue
                used.update((u, v))
                record(s, "control", a, b)
                count += 1
                if count == 4:
                    break
            assert count == 4

    for s in (LYNX, TURTLE, LIZARD, SALAMANDER):
        test = BEST.loc[META.index[(META.dataset == s) & (META.split == "test")]]
        if s == LYNX:
            src = EXPERIMENTS / "lynx_pair_verifier"
            pairs = pd.read_csv(src / "pairs.csv")
            hold = pd.read_csv(src / "predictions.csv").set_index("image_id").base
            nodes = set()
            for r in pairs[pairs.cosine_merge].itertuples():
                record(s, "holdout", r.image_a, r.image_b, hold)
                nodes.update(
                    (META.at[r.image_a, "identity"], META.at[r.image_b, "identity"])
                )
            candidates = pairs[
                (pairs.image_a.map(hold) != pairs.image_b.map(hold))
                & ~pairs.image_a.map(META.identity).isin(nodes)
                & ~pairs.image_b.map(META.identity).isin(nodes)
            ]
            controls(s, candidates, "cosine_score")
            for r in (
                pd.read_csv(src / "test_merges.csv")
                .query("method=='cosine'")
                .itertuples()
            ):
                record(s, "test", r.image_a, r.image_b, test)
            save_base(s, "holdout", hold)
        elif s == TURTLE:
            src = EXPERIMENTS / "post40/turtles"
            for role in ("test", "holdout"):
                base = (
                    pd.read_csv(src / f"{role}_groups.csv").set_index("image_id").base
                )
                frame = pd.read_csv(
                    EXPERIMENTS / "pair_mlp/run/SeaTurtleID2022" / role / "scores.csv"
                )
                aa, bb = frame.image_a.map(base), frame.image_b.map(base)
                nodes = set()
                for r in pd.read_csv(src / f"{role}_hardnet_merges.csv").itertuples():
                    hits = frame[
                        ((aa == r.a) & (bb == r.b)) | ((aa == r.b) & (bb == r.a))
                    ]
                    edge = hits.sort_values(
                        "patch6", ascending=False, kind="stable"
                    ).iloc[0]
                    assert edge.patch6 == r.strength
                    record(s, role, edge.image_a, edge.image_b, base)
                    nodes.update(
                        (
                            META.at[edge.image_a, "identity"],
                            META.at[edge.image_b, "identity"],
                        )
                    )
                if role == "holdout":
                    controls(
                        s,
                        frame[
                            (aa != bb)
                            & ~frame.image_a.map(META.identity).isin(nodes)
                            & ~frame.image_b.map(META.identity).isin(nodes)
                        ],
                        "score_LR_B",
                    )
                    save_base(s, role, base)
                else:
                    test = base
        elif s == LIZARD:
            frame = pd.read_csv(EXPERIMENTS / "lizard_gps/pairs.csv")
            for r in frame.query("verified and not article_pair").itertuples():
                record(s, "test", r.left, r.right, test)
        else:
            for role, folder in (("test", "test"), ("holdout", "updated")):
                for r in (
                    pd.read_csv(PREV / folder / "proposals.csv")
                    .query("rank<=3")
                    .itertuples()
                ):
                    cases.append(
                        {
                            "species": s,
                            "role": role,
                            "a": r.top,
                            "b": r.right,
                            "extra_a": r.extra_a,
                            "extra_b": r.extra_b,
                            "archive": folder,
                            "old_case": r.case,
                        }
                    )
            save_base(
                s,
                "holdout",
                pd.read_csv(EXPERIMENTS / "salamander_gland/clusters.csv")
                .set_index("image_id")
                .base,
            )
            cal = (
                pd.read_csv(EXPERIMENTS / "salamander_gland/pairs.csv")
                .query("role=='cal' and candidate")
                .rename(columns={"top": "image_a", "right": "image_b"})
            )
            controls(s, cal, "weighted")
        save_base(s, "test", test)
    table = pd.DataFrame(cases).sample(frac=1, random_state=55).reset_index(drop=True)
    table["case"] = table.index + 1
    table.to_csv(OUT / "queue.csv", index=False)
    pd.concat(groups).to_csv(OUT / "bases.csv", index=False)
    for r in table[table.archive.isna()].itertuples():
        main_pair = [("A", r.a), ("B", r.b)]
        draw(r.case, main_pair, OUT / "pair")
        if pd.notna(r.extra_a) or pd.notna(r.extra_b):
            draw(
                r.case,
                main_pair + [("A2", r.extra_a), ("B2", r.extra_b)],
                OUT / "context",
            )
    print(table.groupby(["species", "role"]).size())


if __name__ == "__main__":
    main()
