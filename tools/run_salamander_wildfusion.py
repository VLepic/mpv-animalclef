"""Compare WildFusion with the existing yellow-spot method on the frozen split."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from baseline.features import write_json
from lynx_experiments.fusion import (
    PROBABILITY_THRESHOLDS,
    CachedPipeline,
    fit_score_calibrations,
)
from salamander.data import frozen_salamanders, required_pairs
from salamander.evaluation import evaluate, tune, tune_thresholds

LOCAL = "spots_local"
RAW = "spots_raw"
FUSIONS = ("wildfusion_original", "wildfusion_sam")
VARIANTS = {
    RAW: "D · žlutý vzor + SuperPoint/LightGlue",
    LOCAL: "D · kalibrované lokální shody",
    "original_mega": "Kalibrovaný MegaDescriptor · původní RGB",
    "sam_mega": "Kalibrovaný MegaDescriptor · SAM RGB",
    FUSIONS[0]: "WildFusion · původní RGB + D",
    FUSIONS[1]: "WildFusion · SAM RGB + D",
}


def load_scores(data, source, split_hash):
    original = json.loads((source / "metrics.json").read_text())
    cached_rows = pd.read_csv(source / "input_rows.csv", dtype="string").fillna("")
    if original["split_sha256"] != split_hash or not cached_rows.equals(data.astype("string")):
        raise ValueError("The original salamander scores use a different split or row order")

    pairs = required_pairs(data)
    pair_hash = hashlib.sha256(pairs.tobytes()).hexdigest()
    recorded = original["model_provenance"]["D_spots_local"]["matching"]
    local_dir = source / "pair_scores" / Path(recorded["root"]).name
    manifest = json.loads((local_dir / "manifest.json").read_text())
    if (
        manifest["status"] != "complete"
        or manifest["signature"] != recorded["signature"]
        or manifest["pairs"] != len(pairs)
        or manifest["config"]["pairs_sha256"] != pair_hash
    ):
        raise ValueError("The yellow-spot scores do not cover the required validation pairs")

    paths = {
        LOCAL: local_dir / "scores.npy",
        "original_mega": source / "A_original_mega_scores.npy",
        "sam_mega": source / "B_sam_mega_scores.npy",
    }
    matrices, hashes = {}, {}
    left, right = pairs.T
    for name, path in paths.items():
        matrix = np.load(path, mmap_mode="r", allow_pickle=False)
        if matrix.shape != (len(data), len(data)):
            raise ValueError(f"Invalid cache shape for {name}")
        requested = matrix[left, right]
        if not np.isfinite(requested).all() or not np.allclose(requested, matrix[right, left], rtol=0, atol=1e-6):
            raise ValueError(f"Incomplete or asymmetric validation scores for {name}")
        matrices[name] = matrix
        with path.open("rb") as source_file:
            hashes[name] = hashlib.file_digest(source_file, "sha256").hexdigest()
    return matrices, hashes, original


def build_scores(data, raw_scores, calibrators):
    from wildlife_tools.similarity.wildfusion import WildFusion

    pipelines = {
        name: CachedPipeline(scores, calibrators[name])
        for name, scores in raw_scores.items()
    }
    scorers = {
        **pipelines,
        FUSIONS[0]: WildFusion([pipelines["original_mega"], pipelines[LOCAL]]),
        FUSIONS[1]: WildFusion([pipelines["sam_mega"], pipelines[LOCAL]]),
    }
    gallery = data.index[data.role.eq("gallery")].to_numpy()
    outputs = {RAW: raw_scores[LOCAL]}
    for name, scorer in scorers.items():
        scores = np.full((len(data), len(data)), np.nan)
        for role in ("tuning", "holdout"):
            query = data.index[data.role.eq(role)].to_numpy()
            lookup = scorer(query, gallery)
            discovery = scorer(query, query)
            if not np.isfinite(lookup).all() or not np.isfinite(discovery).all():
                raise ValueError(f"Missing {role} scores in {name}")
            scores[np.ix_(query, gallery)] = lookup
            scores[np.ix_(gallery, query)] = lookup.T
            scores[np.ix_(query, query)] = (discovery + discovery.T) / 2
        outputs[name] = scores
    return outputs


def record_experiment(metrics):
    date = metrics["finished_utc"][:10]
    selected = metrics["selected_wildfusion_by_tuning"]
    variants = metrics["variants"]
    baseline = variants[RAW]["holdout"]["ari"]
    delta = variants[selected]["holdout"]["ari"] - baseline
    decision = (
        "Pro další soutěžní ověření má smysl kandidát vybraný na ladicí sadě."
        if delta > 0
        else "Pro soutěžní predikci má podle tohoto měření přednost současná varianta D."
    )
    partition_ari = metrics["holdout_partition_ari_fusion_vs_calibrated_local"]
    agreement = (
        "Vybraná fúze i samotné kalibrované lokální shody seskupily snímky holdoutu stejně."
        if partition_ari == 1.0
        else f"Shoda seskupení mezi vybranou fúzí a kalibrovanými lokálními shodami má na holdoutu ARI {partition_ari:.6f}."
    )
    rows = []
    for entry in variants.values():
        holdout = entry["holdout"]
        parameters = holdout["parameters"]
        rows.append(
            f'| {entry["label"]} | {entry["tuning"]["ari"]:.6f} | {holdout["ari"]:.6f} '
            f'| {holdout["unknown_clustering_ari"]:.6f} | {holdout["known_top1_accuracy"]:.2%} '
            f'| {holdout["known_recall_at5_images"]:.2%} | {parameters["known"]:g} / {parameters["cluster"]:g} |'
        )
    calibration = metrics["calibration"][LOCAL]
    comparison = "\n".join(rows)
    method_name = "19_mloci_wildfusion.md"
    doc = f"""# 19 – Mloci a WildFusion

Experiment dokončen {date} na původním validačním rozdělení mloků.

WildFusion průměruje dvě izotonicky kalibrovaná skóre. Globální větev používá předtrénovaný MegaDescriptor-L-384 na původním RGB nebo na SAM 3.1 výřezu na černém pozadí. Lokální větev přebírá počet shod SuperPoint/LightGlue na žlutém vzoru z metody D. Používá nejvýše 256 bodů, delší stranu 1024 px a confidence alespoň 0.65. Lokální shody pokrývají všech {metrics['local_pairs']:,} potřebných párů. [Metoda D](05_D_spots_superpoint_lightglue.md)

Kalibrace bez spline interpolace používá pouze {calibration['pairs']:,} párů tuning–galerie a tuning–tuning, z toho {calibration['positive_pairs']:,} se stejnou identitou. Pro všechny varianty se používá 1-NN a average-link. Oba prahy se vybírají podle ARI na tuning. Kontroly s jednotlivými kalibrovanými větvemi ukazují vliv kalibrace a přidání globálního skóre. U samotné lokální větve se pro retrieval počítají jen kandidáti s alespoň jednou shodou.

Stejná galerie má 560 referencí, tuning 438 snímků a holdout 390 snímků (113 známých a 277 nových dotazů). SHA256 rozdělení je `{metrics['split_sha256']}`. Holdout je opakovaně používaný a výsledky mají průzkumný charakter.

| Varianta | Tuning ARI | Holdout ARI | ARI nových jedinců na holdoutu | 1-NN známých | Recall@5 známých | Prahy známý / clustering |
|---|---:|---:|---:|---:|---:|---:|
{comparison}

Prahy původní D jsou počty shod. U kalibrovaných variant jde o skóre na pravděpodobnostní škále.

Tuning vybral **{VARIANTS[selected]}** mezi dvěma fúzemi. Na holdoutu má ARI **{variants[selected]['holdout']['ari']:.6f}**, změna vůči D **{delta:+.6f}**. {agreement} {decision} Kaggle výsledek je nezměřený.

Běh zopakuje `python tools/run_salamander_wildfusion.py`. [Metriky a kalibrace](../../outputs/salamander_wildfusion/metrics.json) · [Porovnání](../../outputs/salamander_wildfusion/comparison.csv) · [Ladění prahů](../../outputs/salamander_wildfusion/tuning_trials.csv)

"""
    methods = ROOT / "docs/methods"
    (methods / method_name).write_text(doc.rstrip() + "\n", encoding="utf-8")

    index = methods / "README.md"
    index_lines = index.read_text(encoding="utf-8").splitlines()
    link = f"[19 – Mloci a WildFusion]({method_name})"
    new_row = (
        f"| {link} | Mloci | Holdout ARI **{variants[selected]['holdout']['ari']:.4f}** "
        f"pro fúzi vybranou na tuning ({delta:+.4f} proti D) |"
    )
    if any(method_name in line for line in index_lines):
        index_lines = [new_row if method_name in line else line for line in index_lines]
    else:
        previous = next(i for i, line in enumerate(index_lines) if "(18_rysi_lightglue_finetune.md)" in line)
        index_lines.insert(previous + 1, new_row)
    index.write_text("\n".join(index_lines) + "\n", encoding="utf-8")

    overview = ROOT / "docs/METHODS_AND_RESULTS.md"
    start = "<!-- salamander-wildfusion-start -->"
    end = "<!-- salamander-wildfusion-end -->"
    section = (
        f"{start}\n## 15. WildFusion pro mloky\n\n"
        f"Fúze vybraná na ladicí sadě dosáhla na stejném holdoutu ARI "
        f"**{variants[selected]['holdout']['ari']:.6f}** proti **{baseline:.6f}** "
        f"u původní varianty D. {decision} "
        f"[Záznam metody 19](methods/{method_name}).\n{end}"
    )
    contents = overview.read_text(encoding="utf-8")
    if start in contents:
        before, _, rest = contents.partition(start)
        _, _, after = rest.partition(end)
        contents = before + section + after
    else:
        contents = contents.rstrip() + "\n\n" + section + "\n"
    overview.write_text(contents, encoding="utf-8")


def run(data_root):
    output = ROOT / "outputs/salamander_wildfusion"
    data, split_hash = frozen_salamanders(data_root, ROOT / "outputs/baseline")
    raw_scores, hashes, original = load_scores(
        data, ROOT / "outputs/salamander_ablation", split_hash,
    )
    calibrators, calibration = fit_score_calibrations(data, raw_scores)
    scored = build_scores(data, raw_scores, calibrators)
    trials, selected_thresholds = [], {}
    for name in VARIANTS:
        if name == RAW:
            parameters, tuning_trials = tune(data, scored[name], "matches")
        else:
            parameters, tuning_trials = tune_thresholds(
                data, scored[name], [0.0, *PROBABILITY_THRESHOLDS, 1.01],
                PROBABILITY_THRESHOLDS, 1.0,
            )
        selected_thresholds[name] = parameters
        trials.append(tuning_trials.assign(variant=name))

    output.mkdir(parents=True, exist_ok=True)
    variants, partitions = {}, {}
    for name, label in VARIANTS.items():
        kind = "matches" if name == RAW else "probability"
        match_counts = raw_scores[LOCAL] if name == LOCAL else None
        results = {}
        for role in ("tuning", "holdout"):
            results[role], predictions = evaluate(
                data, scored[name], selected_thresholds[name],
                kind=kind, role=role, match_counts=match_counts,
            )
            if role == "holdout":
                partitions[name] = predictions["cluster"].to_numpy()
                predictions.to_csv(output / f"{name}_holdout.csv", index=False)
        variants[name] = {"label": label, **results}

    for metric in ("ari", "known_top1_accuracy", "known_recall_at5_images"):
        expected = original["variants"]["D_spots_local"][metric]
        if not np.isclose(variants[RAW]["holdout"][metric], expected, rtol=0, atol=1e-12):
            raise AssertionError(f"The original variant D does not reproduce {metric}")

    chosen = max(FUSIONS, key=lambda name: variants[name]["tuning"]["ari"])
    comparison = pd.DataFrame([
        {
            "variant": name,
            "label": entry["label"],
            "tuning_ari": entry["tuning"]["ari"],
            "holdout_ari": entry["holdout"]["ari"],
            "holdout_ari_delta_vs_d": entry["holdout"]["ari"] - variants[RAW]["holdout"]["ari"],
            "holdout_unknown_ari": entry["holdout"]["unknown_clustering_ari"],
            "known_top1_accuracy": entry["holdout"]["known_top1_accuracy"],
            "known_recall_at5_images": entry["holdout"]["known_recall_at5_images"],
            "known_threshold": entry["holdout"]["parameters"]["known"],
            "cluster_threshold": entry["holdout"]["parameters"]["cluster"],
        }
        for name, entry in variants.items()
    ])
    comparison.to_csv(output / "comparison.csv", index=False)
    pd.concat(trials, ignore_index=True).to_csv(output / "tuning_trials.csv", index=False)
    metrics = {
        "status": "complete",
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "split_sha256": split_hash,
        "split_counts": data.role.value_counts().to_dict(),
        "source_score_sha256": hashes,
        "local_pairs": original["local_pairs_per_variant"],
        "wildlife_tools_version": version("wildlife-tools"),
        "calibration": calibration,
        "probability_threshold_grid": PROBABILITY_THRESHOLDS,
        "selected_wildfusion_by_tuning": chosen,
        "holdout_partition_ari_fusion_vs_calibrated_local": adjusted_rand_score(
            partitions[chosen], partitions[LOCAL],
        ),
        "kaggle_score": None,
        "variants": variants,
    }
    write_json(output / "metrics.json", metrics)
    record_experiment(metrics)
    print(comparison.to_string(index=False))
    print(f"Selected WildFusion on tuning: {chosen}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("/data/animal-clef-26-zcu-fav"))
    run(parser.parse_args().data_root)
