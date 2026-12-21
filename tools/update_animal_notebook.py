"""Append the lynx/turtle SAM comparison without clearing existing outputs."""

import json
from pathlib import Path


def update(path=None):
    path = Path(path) if path else Path(__file__).resolve().parents[1] / "notebooks/01_megadescriptor_baseline.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8"))
    previous = {cell.get("id"): cell for cell in notebook["cells"]}
    notebook["cells"] = [cell for cell in notebook["cells"] if not cell.get("id", "").startswith("animal-sam-")]
    extra = []

    def add(kind, text):
        cell = {"cell_type": kind, "id": f"animal-sam-{len(extra):02d}", "metadata": {}, "source": text.splitlines(keepends=True)}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        extra.append(cell)

    add("markdown", """# Rysi a želvy: SAM 3.1 na černém pozadí

Původní RGB porovnáváme se SAM výřezem při stejném modelu **MegaDescriptor-L-384** a přesně původní galerii, tuning a holdout. U SAM měříme původní parametry i parametry znovu naladěné výhradně na tuning. Model ani obrázky nedotrénováváme. SAM současně mění masku a ořez s okrajem 2.5 %.

**Kontrolované originály rysů už mají černé pozadí v dodaném datasetu.** Baseline je sama nesegmentovala; tento pokus je znovu segmentuje a ořezává. Želvy zahrnují i detailní záběry hlavy se zbytky vody a jiného okolí.

Níže uvedená skóre jsou **lokální ARI**, nikoli dílčí Kaggle skóre. Jde o další průzkumné použití stávajícího holdout.
""")
    add("code", """import hashlib

animal_output = Path('/workspace/outputs/animal_sam_ablation')
rerun_animal_ablation = False
if rerun_animal_ablation:
    from animal_ablation.pipeline import run as run_animal_ablation
    run_animal_ablation(data_root)
animal_metrics = json.loads((animal_output / 'metrics.json').read_text())
assert animal_metrics['status'] == 'complete'
assert hashlib.sha256((output / 'split_manifest.csv').read_bytes()).hexdigest() == animal_metrics['split_sha256']
animal_comparison = pd.read_csv(animal_output / 'comparison.csv')
display(animal_comparison[['dataset', 'label', 'holdout_ari', 'known_top1_accuracy', 'known_recall_at5_images', 'k', 'known_min_cosine', 'cluster_min_cosine']])
for dataset, result in animal_metrics['datasets'].items():
    print(dataset, 'split:', result['split_counts'])
    before = result['variants']['original_baseline']['ari']
    after = result['variants']['sam_tuned_parameters']['ari']
    print(f'ARI: {before:.6f} → {after:.6f}; rozdíl {after-before:+.6f}')
    display(Image(filename=str(animal_output / dataset / 'variant_comparison.png')))
""")
    add("markdown", """## Rysi: originál, maska a černé pozadí

Ukázky jsou vzorek galerie podle pohledu a příklady selhání, nikoli výběr podle úspěšnosti. Při nenalezení masky ponecháváme celý původní snímek a případ explicitně označíme. Zůstává ve vyhodnocení. Plná bílá maska s označením fallback není úspěšná segmentace.
""")
    add("code", """lynx_result = animal_metrics['datasets']['LynxID2025']
print('Masky:', lynx_result['segmentation']['completed_images'], 'fallback:', lynx_result['segmentation']['fallbacks'])
display(lynx_result['mask_integrity'])
display(Image(filename=str(animal_output / 'LynxID2025' / 'mask_examples.png')))
display(Image(filename=str(animal_output / 'LynxID2025' / 'mask_qc_examples.png')))
display(Image(filename=str(animal_output / 'LynxID2025' / 'mask_diagnostics.png')))
""")
    add("markdown", """## Želvy: originál, maska a černé pozadí

Prompty rozpoznávají želvu i viditelnou hlavu. Pixelová kontrola ověřuje zachování foregroundu a přesně černé pozadí. Bez ručně anotovaných masek neměříme segmentační IoU a modelová confidence není důkazem správné anatomické masky. QC ukázky zahrnují nejmenší masky a nejnižší confidence z galerie; u zakrytého těla může SAM zachovat jen část zvířete.
""")
    add("code", """turtle_result = animal_metrics['datasets']['SeaTurtleID2022']
print('Masky:', turtle_result['segmentation']['completed_images'], 'fallback:', turtle_result['segmentation']['fallbacks'])
display(turtle_result['mask_integrity'])
display(Image(filename=str(animal_output / 'SeaTurtleID2022' / 'mask_examples.png')))
display(Image(filename=str(animal_output / 'SeaTurtleID2022' / 'mask_qc_examples.png')))
display(Image(filename=str(animal_output / 'SeaTurtleID2022' / 'mask_diagnostics.png')))
""")
    add("markdown", """Krátké záznamy: [rysi](../docs/methods/12_rysi_sam31_megadescriptor.md), [želvy](../docs/methods/13_zelvy_sam31_megadescriptor.md).
Podrobné reporty: [LynxID2025](../outputs/animal_sam_ablation/LynxID2025/report.md), [SeaTurtleID2022](../outputs/animal_sam_ablation/SeaTurtleID2022/report.md).

```bash
python tools/run_animal_ablation.py
```

Masky a RGB výřezy se ukládají pro train i soutěžní test; testovací identity se nepoužívají. Stávající submission soubory tento experiment nepřepisuje.
""")
    for cell in extra:
        old = previous.get(cell["id"])
        if old and cell["cell_type"] == "code" and "".join(old["source"]) == "".join(cell["source"]):
            for key in ["execution_count", "outputs", "metadata"]:
                cell[key] = old[key]
    notebook["cells"].extend(extra)
    path.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(path)


if __name__ == "__main__":
    update()
