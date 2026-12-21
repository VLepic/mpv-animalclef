"""Add fine-tuning results while retaining all previous notebook cells."""

import json
from pathlib import Path


def update(path=None):
    path = Path(path) if path else Path(__file__).resolve().parents[1] / "notebooks/01_megadescriptor_baseline.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8"))
    previous = {cell.get("id"): cell for cell in notebook["cells"]}
    notebook["cells"] = [cell for cell in notebook["cells"] if not cell.get("id", "").startswith("lynx-ft-")]
    extra = []

    def add(kind, text):
        cell = {"cell_type": kind, "id": f"lynx-ft-{len(extra):02d}", "metadata": {}, "source": text.splitlines(keepends=True)}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        extra.append(cell)

    add("markdown", """# Rysi: fine-tuning MegaDescriptoru

Dotrénujeme pouze poslední dva bloky Swin-L a finální normalizaci. Používáme ArcFace, malé learning rate, vyvážené identity a mírné augmentace. Vstupem jsou stejné SAM výřezy jako u předchozí nejlepší rysí varianty.

**Ve validačním běhu používají gradienty pouze 1 256 snímků / 47 identit původní galerie.** Původních 643 ladicích snímků slouží k výběru epochy, k a prahů. Holdout 1 058 snímků (388 známých / 670 nových) se vyhodnocuje až po výběru checkpointu. Soutěžní test nevstupuje do tréninku ani ladění.
""")
    add("code", """import hashlib

ft_output = Path('/workspace/outputs/lynx_finetune')
ft_metrics = json.loads((ft_output / 'metrics.json').read_text()) if (ft_output / 'metrics.json').exists() else None
if ft_metrics is None:
    print('Fine-tuning ještě nemá výsledky:', json.loads((ft_output / 'status.json').read_text()))
else:
    assert ft_metrics['status'] == 'complete'
    assert hashlib.sha256((output / 'split_manifest.csv').read_bytes()).hexdigest() == ft_metrics['split_sha256']
    assert ft_metrics['holdout_used_for_epoch_selection'] is False
    display(pd.read_csv(ft_output / 'comparison.csv'))
    display(Image(filename=str(ft_output / 'training_curves.png')))
    display(Image(filename=str(ft_output / 'variant_comparison.png')))
    print('Vybraná trénovaná epocha:', ft_metrics['best_epoch'])
    print('Volba mezi původním a trénovaným modelem podle tuning:', ft_metrics['selected_by_tuning'])
""")
    add("markdown", """## Průběh tréninku a kontroly

Checkpoint neobsahuje novou kopii celého základního modelu: ukládá dotrénované parametry nad přesně připnutou původní revision. ArcFace hlava je určena jen pro trénink; při inferenci používáme normalizované embeddingy, cosine kNN a average-link clustering.

Trénovací přesnost v historii není validační skóre. Křivka ARI vychází pouze z tuning. Tento experiment znovu používá již známý holdout a zůstává průzkumný.
""")
    add("code", """if ft_metrics is not None:
    display(pd.read_csv(ft_output / 'history.csv'))
    display(json.loads((ft_output / 'smoke_check.json').read_text()))
    print('Zamražené parametry zůstaly stejné:', ft_metrics['frozen_parameters_unchanged'])
    print('SHA256 checkpointu:', ft_metrics['checkpoint_sha256'])
    display(pd.DataFrame({name: {key: value.get(key) for key in ['ari', 'known_top1_accuracy', 'known_knn_accuracy', 'unknown_clustering_ari', 'known_correct_and_accepted']} for name, value in ft_metrics['variants'].items()}).T)
    if ft_metrics.get('final_fit'):
        print('Samostatný finální model na všech označených datech:')
        display(ft_metrics['final_fit'])
        display(pd.read_csv(ft_output / 'final_all_train' / 'history.csv'))
        print('Výše uvedené ARI patří validačnímu checkpointu; finální model už má původní holdout v tréninku.')
""")
    add("markdown", """## Ukázky shod a metody ostatních datasetů

Příklady ukazují změny nejbližší fotografie; jde o diagnostiku 1-NN, zatímco finální k se volí na tuning. Želvy ponecháváme u původního MegaDescriptoru, mloky u žlutého vzoru a SuperPoint/LightGlue. TexasHornedLizards zachovává původní fallback.
""")
    add("code", """if ft_metrics is not None:
    display(Image(filename=str(ft_output / 'retrieval_examples.png')))
    display(json.loads((ft_output / 'routing_manifest.json').read_text()))
""")
    add("markdown", """[Krátký záznam metody](../docs/methods/14_rysi_finetune_megadescriptor.md) · [Podrobný report](../outputs/lynx_finetune/report.md)

Spuštění nezávislé na SSH, včetně automatického vyhodnocení a doplnění notebooku:

```bash
python tools/run_lynx_finetune.py --detach
```

Průběh: `outputs/lynx_finetune/status.json`, `training.log`, `history.csv`. Běh lze obnovit z `last.pt`. Dosavadní submission soubory zůstávají zachované.

Po uzavření validace lze vybraný recept samostatně dotrénovat na všech označených rysech pomocí `python tools/run_lynx_finetune.py --final-all-train --detach`. Tento finální model nemá vlastní nezávislé holdout skóre; validační checkpoint zůstává oddělený.
""")
    for cell in extra:
        old = previous.get(cell["id"])
        if old and cell["cell_type"] == "code" and "".join(old["source"]) == "".join(cell["source"]):
            for key in ["execution_count", "outputs", "metadata"]:
                cell[key] = old[key]
    notebook["cells"].extend(extra)
    path.write_text(json.dumps(notebook, indent=1, ensure_ascii=False)+"\n", encoding="utf-8")
    print(path)


if __name__ == "__main__":
    update()
