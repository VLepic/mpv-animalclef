"""Record measured SAM results and execute new notebook cells, preserving history."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from baseline.features import write_json  # noqa: E402

METHODS = {
    "LynxID2025": ("12_rysi_sam31_megadescriptor.md", "12 – Rysi: SAM 3.1 + MegaDescriptor", "rysi"),
    "SeaTurtleID2022": ("13_zelvy_sam31_megadescriptor.md", "13 – Želvy: SAM 3.1 + MegaDescriptor", "mořské želvy"),
}


def record_methods(root, output):
    measured = json.loads((output / "metrics.json").read_text())
    if measured["status"] != "complete" or set(measured["datasets"]) != set(METHODS):
        raise ValueError("Both completed dataset comparisons are required")
    docs = root / "docs"
    method_dir = docs / "methods"
    method_dir.mkdir(parents=True, exist_ok=True)
    index_lines = (method_dir / "README.md").read_text(encoding="utf-8").splitlines()
    index_lines = [line for line in index_lines if not line.startswith(("| [12 –", "| [13 –"))]
    new_index_rows, summary_rows = [], []
    for dataset, (filename, title, animal) in METHODS.items():
        result = measured["datasets"][dataset]
        original = result["variants"]["original_baseline"]
        fixed = result["variants"]["sam_fixed_parameters"]
        tuned = result["variants"]["sam_tuned_parameters"]
        parameters = tuned["parameters"]
        counts = result["split_counts"]
        lines = [f"# {title}", "", f"**Datum:** {result['finished_utc'][:10]}. **Rozsah:** {animal}. **Stav:** změřeno.", "",
            "**Metoda:** SAM 3.1 tri-head detektor → RGB výřez na přesně černém pozadí, okraj 2.5 % → stejný MegaDescriptor-L-384 → cosine kNN a average-link clustering. Žádné dotrénování.",
            f"**Prompty:** `{result['segmentation']['config']['prompts']}`, confidence ≥ 0.25; SAM inference po jednom obrázku v BF16.",
            f"**Validace:** původních {counts['gallery']} referencí / {counts['tuning']} tuning / {counts['holdout']} holdout, z toho {tuned['known_queries']} známých a {tuned['unknown_queries']} nových dotazů. Split se nemění.",
            f"**Ladění:** pouze tuning, k ∈ {{1, 3, 5}} a původní grid prahů. Vybráno k={parameters['k']}, známá identita od cosine {parameters['known_min_cosine']:.2f}, clustering od {parameters['cluster_min_cosine']:.2f}.", "",
            "| Vstup / parametry | Holdout ARI | 1-NN známých | Recall@5 známých |", "|---|---:|---:|---:|"]
        for label, value in [("Původní RGB", original), ("SAM, původní parametry", fixed), ("SAM, laděné parametry", tuned)]:
            lines.append(f"| {label} | **{value['ari']:.6f}** | {100*value['known_top1_accuracy']:.2f} % | {100*value['known_recall_at5_images']:.2f} % |")
        lines += ["", f"**Výsledek:** změna ARI při novém ladění **{tuned['ari']-original['ari']:+.6f}**. Původní kontrola reprodukuje dřívější baseline. Odstranění pozadí a ořez se měří společně.",
            f"**Masky:** {result['segmentation']['completed_images']} snímků train i test, {result['segmentation']['fallbacks']} nenalezených masek s explicitním návratem k celému originálu; tyto snímky z metrik nevyřazujeme. Pixelová kontrola všech souborů prošla. Anotované masky ani IoU nemáme."]
        if dataset == "LynxID2025":
            lines += ["**Pozorování:** kontrolované originály už mají zvíře na černém pozadí v dodaných datech; tento pokus je znovu segmentuje a ořezává."]
        lines += ["**Omezení:** průzkumný experiment na již používaném holdout; samostatné Kaggle skóre neměřeno, dosavadní submission se nepřepisuje.",
            f"**Reprodukce:** `python tools/run_animal_ablation.py --datasets {dataset}`.",
            f"Zdroj: [metriky](../../outputs/animal_sam_ablation/{dataset}/metrics.json), [ukázky masek](../../outputs/animal_sam_ablation/{dataset}/mask_examples.png), [report](../../outputs/animal_sam_ablation/{dataset}/report.md).", ""]
        (method_dir / filename).write_text("\n".join(lines), encoding="utf-8")
        new_index_rows.append(f"| [{title}]({filename}) | {animal.capitalize()} | Původní ARI {original['ari']:.4f} → SAM **{tuned['ari']:.4f}** |")
        summary_rows.append(f"| {animal.capitalize()} | {original['ari']:.6f} | {fixed['ari']:.6f} | {tuned['ari']:.6f} | {tuned['ari']-original['ari']:+.6f} |")
    insert = next(i for i, line in enumerate(index_lines) if line.startswith("| [11 –")) + 1
    index_lines[insert:insert] = new_index_rows
    (method_dir / "README.md").write_text("\n".join(index_lines)+"\n", encoding="utf-8")
    marker = "<!-- animal-sam-comparison -->"
    target = docs / "METHODS_AND_RESULTS.md"
    text = target.read_text(encoding="utf-8").split(marker)[0].rstrip()
    section = [marker, "## 9. Rysi a želvy: SAM 3.1 na černém pozadí", "",
        "Stejný model i původní zmrazená validace. První SAM varianta zachovává původní parametry; druhá ladí k a prahy pouze na původním tuning.", "",
        "| Zvířata | Původní ARI | SAM, původní parametry | SAM, laděné parametry | Změna |", "|---|---:|---:|---:|---:|", *summary_rows, "",
        "U kontrolovaných originálů rysů už bylo černé pozadí součástí dodaných dat. SAM je znovu maskuje a ořezává. U obou druhů se současně mění maska a ořez s okrajem 2.5 %. Nenalezené masky se nahrazují celým původním snímkem a zůstávají ve skórování.", "",
        "Původní kontrola reprodukuje dřívější ARI. Pixelová kontrola všech zdrojů, masek a výřezů prošla; anotované segmentační IoU nemáme. Toto není nové Kaggle skóre. Holdout už byl používán, proto jde o průzkumné srovnání.", "",
        "Krátké záznamy: [rysi](methods/12_rysi_sam31_megadescriptor.md), [želvy](methods/13_zelvy_sam31_megadescriptor.md). Čísla i příklady jsou také ve vykonaném notebooku.", "",
        "```bash", "python tools/run_animal_ablation.py", "python tools/finalize_animal_ablation.py", "```", ""]
    target.write_text(text+"\n\n"+"\n".join(section), encoding="utf-8")
    return measured


def execute_notebook(root, output):
    import nbformat
    from nbclient import NotebookClient
    from update_animal_notebook import update

    path = root / "notebooks/01_megadescriptor_baseline.ipynb"
    before = nbformat.read(path, as_version=4)
    old_cells = {cell.id: copy.deepcopy(cell) for cell in before.cells if not cell.id.startswith("animal-sam-")}
    backup = path.parent / "backups" / ("01_before_animal_sam_"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")+".ipynb")
    backup.parent.mkdir(parents=True, exist_ok=True)
    backup.write_bytes(path.read_bytes())
    update(path)
    notebook = nbformat.read(path, as_version=4)
    # All existing cells only read completed artifacts with rerun=False. Execute
    # them to establish the kernel state, then keep their historical cells intact.
    NotebookClient(notebook, timeout=600, kernel_name="mpv", resources={"metadata": {"path": str(root)}}).execute()
    notebook.cells = [old_cells.get(cell.id, cell) for cell in notebook.cells]
    errors = [cell.id for cell in notebook.cells for value in cell.get("outputs", []) if value.get("output_type") == "error"]
    code = [cell for cell in notebook.cells if cell.cell_type == "code"]
    if errors or any(cell.execution_count is None for cell in code):
        raise AssertionError(f"Notebook has errors or unexecuted cells: {errors}")
    nbformat.validate(notebook)
    nbformat.write(notebook, path)
    verification = {"status": "passed", "executed_code_cells": len(code), "new_code_cells": sum(cell.id.startswith("animal-sam-") for cell in code),
        "historical_cells_preserved": all(cell == old_cells[cell.id] for cell in notebook.cells if cell.id in old_cells),
        "notebook_sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "backup": str(backup)}
    write_json(output / "notebook_verification.json", verification)
    print("ANIMAL_NOTEBOOK_VERIFIED", json.dumps(verification), flush=True)


def verify_artifacts(root, output):
    """Check real outputs, including the preservation of existing submissions."""
    import pandas as pd

    before = json.loads((output / "before_existing_files.json").read_text())
    preserved = {}
    for relative, expected in before.items():
        if relative.startswith("notebooks/"):
            continue
        checksum = hashlib.sha256((root / relative).read_bytes()).hexdigest()
        if checksum != expected:
            raise AssertionError(f"An existing submission or split changed: {relative}")
        preserved[relative] = checksum
    measured = json.loads((output / "metrics.json").read_text())
    table = pd.read_csv(output / "comparison.csv")
    for dataset, (filename, _, _) in METHODS.items():
        metrics = measured["datasets"][dataset]
        if metrics["mask_integrity"]["status"] != "passed" or metrics["segmentation"]["status"] != "complete":
            raise AssertionError("Mask integrity or segmentation is incomplete")
        inputs = pd.read_csv(output / dataset / "input_rows.csv", dtype="string")
        expected_ids = set(inputs.loc[inputs.role.eq("holdout"), "image_id"])
        for variant, values in metrics["variants"].items():
            row = table[table.dataset.eq(dataset) & table.variant.eq(variant)]
            if len(row) != 1 or abs(float(row.holdout_ari.iloc[0]) - values["ari"]) > 1e-12:
                raise AssertionError("CSV and JSON metrics disagree")
            predictions = pd.read_csv(output / dataset / f"{variant}_holdout.csv", dtype="string")
            if len(predictions) != values["queries"] or predictions.image_id.duplicated().any() or set(predictions.image_id) != expected_ids:
                raise AssertionError("Holdout prediction coverage differs")
        for name in ["mask_examples.png", "mask_qc_examples.png", "mask_diagnostics.png", "variant_comparison.png", "report.md"]:
            if not (output / dataset / name).is_file():
                raise AssertionError(f"Missing artifact: {dataset}/{name}")
        text = (root / "docs/methods" / filename).read_text(encoding="utf-8")
        for value in metrics["variants"].values():
            if f"{value['ari']:.6f}" not in text:
                raise AssertionError("Method record does not contain measured ARI")
    verification = {"status": "passed", "datasets": list(METHODS), "preserved_files": preserved,
        "csv_json_metrics_agree": True, "holdout_coverage_verified": True,
        "method_records_and_figures_present": True,
        "scope": "Local validation; no Kaggle score is inferred."}
    write_json(output / "verification.json", verification)
    print("ANIMAL_ARTIFACTS_VERIFIED", json.dumps(verification), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/workspace"))
    parser.add_argument("--output", type=Path, default=Path("/workspace/outputs/animal_sam_ablation"))
    parser.add_argument("--skip-notebook", action="store_true")
    args = parser.parse_args()
    record_methods(args.root, args.output)
    if not args.skip_notebook:
        execute_notebook(args.root, args.output)
    verify_artifacts(args.root, args.output)
