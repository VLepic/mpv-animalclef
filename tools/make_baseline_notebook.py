"""Generate the baseline notebook without requiring nbformat on Windows."""

import json
from pathlib import Path


def main():
    cells = []

    def markdown(text):
        cells.append({"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)})

    def code(text):
        cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": text.splitlines(keepends=True)})

    markdown("""# MegaDescriptor + kNN: identifikace a discovery

Předtrénovaný **MegaDescriptor-L-384** z WildlifeDatasets, 1536rozměrné normalizované embeddingy, cosine kNN a shlukování neznámých jedinců. Model se v této baseline nedotrénovává.

Soutěžní test má skryté identity. Níže uvádíme **lokální holdout z označeného train**, který obsahuje známé i nové identity. `sample_submission.csv` není ground truth. Model byl předtrénován na veřejných wildlife datech; přesný překryv s obrázky této soutěže jsme neauditovali. Naměřené hodnoty proto nejsou testem generalizace na zcela neviděná předtrénovací data.

[Model card](https://huggingface.co/BVRA/MegaDescriptor-L-384) · [Oficiální inference](https://wildlifedatasets.github.io/wildlife-tools/megadescriptor/)
""")
    code("""import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from IPython.display import Image, Markdown, display

sys.path.insert(0, '/workspace')
from baseline.pipeline import run
from baseline.features import read_metadata

data_root = Path('/data/animal-clef-26-zcu-fav')
output = Path('/workspace/outputs/baseline')
# Změň na True pro nové ladění a přegenerování reportů. Embeddingy se vezmou z cache.
rerun_baseline = False
if rerun_baseline or not (output / 'metrics.json').exists():
    run(data_root, output)
metrics = json.loads((output / 'metrics.json').read_text())
metadata, sample = read_metadata(data_root)
print('Model:', metrics['model']['config'])
print('Test scoring:', metrics['competition_test']['status'])
print('Lokální globální holdout ARI:', metrics['holdout']['global_ari'])
""")
    markdown("""## Rozdělení bez použití testovacích identit

Nové identity tuning a holdout jsou oddělené od galerie i od sebe. U známých identit držíme datum setkání a přesné duplicity embeddingů v jedné části; při dostupném datu používáme pozdější setkání jako dotazy. U rysů datum chybí. Prahy i k se volí jen na tuning, holdout se vyhodnotí až poté.
""")
    code("""splits = pd.read_csv(output / 'split_manifest.csv', dtype={'image_id': 'string'})
display(splits.groupby(['dataset', 'role']).size().unstack(fill_value=0))
display(pd.DataFrame(metrics['parameters']['per_dataset']).T)
display(pd.DataFrame(metrics['holdout']['per_dataset']).T)
display(pd.read_csv(output / 'knn_comparison.csv'))
""")
    markdown("""## Základní analýza embeddingů

PCA je pouze projekce; nevyjadřuje sama o sobě úspěšnost identifikace. Histogramy srovnávají náhodné páry stejných a různých identit v každém datasetu. Neoznačený TexasHornedLizards nemá měřitelnou lokální úspěšnost; práh přenášíme jako medián z ostatních datasetů.
""")
    code("""display(pd.DataFrame(metrics['embedding_analysis']['per_dataset']).T)
for filename in ['embedding_pca.png', 'identity_pca.png', 'similarity_distributions.png', 'holdout_metrics.png']:
    display(Image(filename=str(output / filename)))
""")
    markdown("## Správné a chybné nejbližší shody na holdout")
    code("""display(Image(filename=str(output / 'nearest_neighbors.png')))
display(pd.read_csv(output / 'holdout_predictions.csv').head(10))
""")
    markdown("""## Testovací predikce a hodnocení

Pro test obnovujeme celou označenou trénovací galerii. Ověřujeme přesná ID a jejich původní pořadí i prefixy clusterů. Soubor splňuje formát Kaggle. Pro skutečné lokální skóre soutěžního testu potřebuješ samostatný soubor pravdivých identit.
""")
    code("""submission = pd.read_csv(output / 'submission.csv', dtype='string')
assert submission.image_id.equals(sample.image_id)
assert list(submission.columns) == ['image_id', 'cluster']
assert not submission.isna().any().any()
print('Submission řádků:', len(submission))
print(json.dumps(metrics['competition_test'], indent=2, ensure_ascii=False))
display(submission.head(10))
""")
    code("""# Nastav pouze při dostupnosti skutečných testovacích identit.
ground_truth_path = None  # např. Path('/workspace/test_ground_truth.csv')
if ground_truth_path is not None:
    from baseline.evaluation import score_submission
    print(json.dumps(score_submission(output / 'submission.csv', Path(ground_truth_path),
                                     metadata, sample, data_root), indent=2))
else:
    print('Skóre testu není dostupné: chybí pravdivé identity. sample_submission se k hodnocení nepoužívá.')
""")
    markdown("""Plný report: `outputs/baseline/report.md`. Opakování z terminálu:

```bash
cd /workspace
python tools/run_baseline.py run --data-root /data/animal-clef-26-zcu-fav
python tools/run_baseline.py score --predictions outputs/baseline/submission.csv --ground-truth /workspace/test_ground_truth.csv
```

Embedding cache závisí na metadatech, model revision a preprocessingu. Při výměně obrázků při zachování názvů je nutné cache smazat.
""")
    notebook = {
        "cells": cells, "nbformat": 4, "nbformat_minor": 5,
        "metadata": {"kernelspec": {"display_name": "Python (MPV CUDA)", "language": "python", "name": "mpv"}, "language_info": {"name": "python", "version": "3.12.3"}},
    }
    for index, cell in enumerate(cells):
        cell["id"] = f"baseline-{index:02d}"
    target = Path(__file__).resolve().parents[1] / "notebooks" / "01_megadescriptor_baseline.ipynb"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    from update_salamander_notebook import update

    update(target)
    from update_animal_notebook import update as update_animals

    update_animals(target)
    from update_lynx_finetune_notebook import update as update_finetune

    update_finetune(target)
    from update_lynx_experiments_notebook import update as update_experiments

    update_experiments(target)
    from update_lynx_lightglue_notebook import update as update_lightglue

    update_lightglue(target)


if __name__ == "__main__":
    main()
