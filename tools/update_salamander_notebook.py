"""Append/replace only the SAM ablation cells; preserve original notebook outputs."""

import json
from pathlib import Path


def update(path=None):
    path = Path(path) if path else Path(__file__).resolve().parents[1]/"notebooks/01_megadescriptor_baseline.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8"))
    previous = {cell.get("id"): cell for cell in notebook["cells"]}
    notebook["cells"] = [cell for cell in notebook["cells"] if not cell.get("id", "").startswith("sam-ablation-")]
    for cell in notebook["cells"]:
        if cell["cell_type"] == "markdown":
            text = "".join(cell["source"]).replace("Soubor je připravený pro Kaggle, dosud nebyl odeslán.", "Soubor splňuje formát Kaggle.")
            cell["source"] = text.splitlines(keepends=True)
    extra = []

    def add(kind, text):
        cell = {"cell_type": kind, "id": f"sam-ablation-{len(extra):02d}", "metadata": {}, "source": text.splitlines(keepends=True)}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        extra.append(cell)

    add("markdown", """# Mlok: SAM 3.1 a porovnání čtyř variant

A: původní RGB + MegaDescriptor; B: SAM RGB na černé + MegaDescriptor; C: SAM RGB na černé + SuperPoint/LightGlue; D: žlutý vzor + SuperPoint/LightGlue.

Níže měříme pouze mloky na lokální validaci; tato čísla nejsou novým skóre Kaggle.

Všechny varianty sdílejí **původní split**, galerii a 1-NN pravidlo. Prahy jsou naladěné jen na tuning. Holdout je již používaný průzkumný benchmark; skutečné soutěžní skóre zde není dostupné.
""")
    add("code", """sam_output = Path('/workspace/outputs/salamander_ablation')
rerun_sam_ablation = False
if rerun_sam_ablation or not (sam_output / 'metrics.json').exists():
    from salamander.pipeline import run as run_sam_ablation
    run_sam_ablation(data_root, batch_size=32)
sam_metrics = json.loads((sam_output / 'metrics.json').read_text())
assert sam_metrics['status'] == 'complete'
from salamander.data import frozen_salamanders
_, current_split_hash = frozen_salamanders(data_root, output)
assert current_split_hash == sam_metrics['split_sha256']
print('SAM model:', sam_metrics['segmentation']['config']['model'])
print('Split SHA256:', sam_metrics['split_sha256'])
print('Rozdělení:', sam_metrics['split_counts'])
sam_comparison = pd.read_csv(sam_output / 'comparison.csv')
display(sam_comparison)
display(Image(filename=str(sam_output / 'variant_comparison.png')))
""")
    add("markdown", """## Ukázky skutečných masek a žlutého vzoru

První sloupec zachovává originál, další ukazují SAM masku, oříznuté RGB na černém pozadí a binární žlutý vzor. SAM 3.1 používá správný tri-head detektor a všechny váhy jsou striktně ověřené. Výsledky masek se ukládají pro všech 2077 mloků. Pixelové ground truth masky nemáme; confidence proto není naměřené IoU.
""")
    add("code", """print('Počet masek:', sam_metrics['segmentation']['completed_images'])
print('Selhání s explicitním návratem k původnímu rámci:', sam_metrics['segmentation']['fallbacks'])
integrity_path = sam_output / 'mask_integrity.json'
if integrity_path.exists():
    display(json.loads(integrity_path.read_text()))
display(Image(filename=str(sam_output / 'mask_examples.png')))
display(Image(filename=str(sam_output / 'mask_diagnostics.png')))
mask_qc = pd.read_csv(sam_output / 'mask_qc.csv')
display(mask_qc[['image_id', 'status', 'prompt', 'model_confidence', 'animal_fraction', 'spot_fraction_inside_animal']].head(12))
""")
    add("markdown", """## Lokální porovnávání a pohledy

SuperPoint: max. 256 bodů, delší strana 1024 px. LightGlue: všech 9 vrstev, shody s jistotou alespoň 0.65. Počítají se všechny potřebné páry proti celé galerii; není použit předvýběr globálním embeddingem. Padding neovlivňuje attention ani přiřazování. Nulové lokální skóre se nepovažuje za správnou náhodnou shodu.

U 42 ze 113 známých validačních dotazů není v galerii stejný pohled na stejného mloka. Níže uvádíme i diagnostiku podle pohledu; segmentace nedoplní neviditelné skvrny.
""")
    add("code", """view_rows = []
for name, result in sam_metrics['variants'].items():
    for view, values in result['per_view'].items():
        view_rows.append({'variant': name, 'view': view, **values})
display(pd.DataFrame(view_rows))
display(Image(filename=str(sam_output / 'local_match_examples.png')))
display(pd.DataFrame({name: result['parameters'] for name, result in sam_metrics['variants'].items()}).T)
""")
    add("markdown", """Podrobný report je v `outputs/salamander_ablation/report.md`. Pro nové spuštění nastav `rerun_sam_ablation = True`; uložené masky, embeddingy a lokální shody se využijí z cache. Originální obrázky a stará baseline zůstávají na svých místech. Scoring testu vyžaduje pravdivé identity nebo Kaggle.
""")
    extra[-1]["source"].extend("""
## Dokumentace a kombinovaný submission

[Souhrn metod a výsledků](../docs/METHODS_AND_RESULTS.md) vysvětluje také SuperPoint/LightGlue, metriky, omezení validace a reprodukční příkazy.
[Krátké záznamy jednotlivých metod](../docs/methods/README.md) obsahují i samostatný záznam každé varianty a kombinovaného submission.

[Nový submission.csv](../outputs/salamander_ablation/submission.csv) používá variantu D pro mloky a původní baseline pro ostatní datasety. Audit exportu je v [submission_manifest.json](../outputs/salamander_ablation/submission_manifest.json).

```bash
python tools/generate_salamander_submission.py --batch-size 32
```
""".splitlines(keepends=True))
    for cell in extra:
        old = previous.get(cell["id"])
        if old and cell["cell_type"] == "code" and "".join(old["source"]) == "".join(cell["source"]):
            cell["execution_count"] = old.get("execution_count")
            cell["outputs"] = old.get("outputs", [])
            cell["metadata"] = old.get("metadata", {})
    notebook["cells"].extend(extra)
    path.write_text(json.dumps(notebook, indent=1, ensure_ascii=False)+"\n", encoding="utf-8")
    print(path)


if __name__ == "__main__":
    update()
