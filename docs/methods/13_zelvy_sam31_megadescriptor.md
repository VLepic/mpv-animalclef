# 13 – Želvy: SAM 3.1 + MegaDescriptor

**Datum:** 2026-11-17. **Rozsah:** mořské želvy. **Stav:** změřeno.

**Metoda:** SAM 3.1 tri-head detektor → RGB výřez na přesně černém pozadí, okraj 2.5 % → stejný MegaDescriptor-L-384 → cosine kNN a average-link clustering. Žádné dotrénování.
**Prompty:** `['sea turtle', 'turtle', 'turtle head', 'animal']`, confidence ≥ 0.25; SAM inference po jednom obrázku v BF16.
**Validace:** původních 3066 referencí / 2915 tuning / 2748 holdout, z toho 1094 známých a 1654 nových dotazů. Split se nemění.
**Ladění:** pouze tuning, k ∈ {1, 3, 5} a původní grid prahů. Vybráno k=1, známá identita od cosine 1.01, clustering od 0.35.

| Vstup / parametry | Holdout ARI | 1-NN známých | Recall@5 známých |
|---|---:|---:|---:|
| Původní RGB | **0.825775** | 77.33 % | 81.63 % |
| SAM, původní parametry | **0.782537** | 75.05 % | 78.88 % |
| SAM, laděné parametry | **0.782537** | 75.05 % | 78.88 % |

**Výsledek:** změna ARI při novém ladění **-0.043238**. Původní kontrola reprodukuje dřívější baseline. Odstranění pozadí a ořez se měří společně.
**Masky:** 9229 snímků train i test, 777 nenalezených masek s explicitním návratem k celému originálu; tyto snímky z metrik nevyřazujeme. Pixelová kontrola všech souborů prošla. Anotované masky ani IoU nemáme.
**Omezení:** průzkumný experiment na již používaném holdout; samostatné Kaggle skóre neměřeno, dosavadní submission se nepřepisuje.
**Reprodukce:** `python tools/run_animal_ablation.py --datasets SeaTurtleID2022`.
Zdroj: `../../outputs/animal_sam_ablation/SeaTurtleID2022/metrics.json`, `../../outputs/animal_sam_ablation/SeaTurtleID2022/mask_examples.png`, report.
