# 12 – Rysi: SAM 3.1 + MegaDescriptor

**Datum:** 2026-11-17. **Rozsah:** rysi. **Stav:** změřeno.

**Metoda:** SAM 3.1 tri-head detektor → RGB výřez na přesně černém pozadí, okraj 2.5 % → stejný MegaDescriptor-L-384 → cosine kNN a average-link clustering. Žádné dotrénování.
**Prompty:** `['lynx', 'cat', 'animal']`, confidence ≥ 0.25; SAM inference po jednom obrázku v BF16.
**Validace:** původních 1256 referencí / 643 tuning / 1058 holdout, z toho 388 známých a 670 nových dotazů. Split se nemění.
**Ladění:** pouze tuning, k ∈ {1, 3, 5} a původní grid prahů. Vybráno k=5, známá identita od cosine 0.60, clustering od 0.35.

| Vstup / parametry | Holdout ARI | 1-NN známých | Recall@5 známých |
|---|---:|---:|---:|
| Původní RGB | **0.151330** | 57.99 % | 78.61 % |
| SAM, původní parametry | **0.154797** | 61.08 % | 80.15 % |
| SAM, laděné parametry | **0.163492** | 61.08 % | 80.15 % |

**Výsledek:** změna ARI při novém ladění **+0.012162**. Původní kontrola reprodukuje dřívější baseline. Odstranění pozadí a ořez se měří společně.
**Masky:** 3903 snímků train i test, 354 nenalezených masek s explicitním návratem k celému originálu; tyto snímky z metrik nevyřazujeme. Pixelová kontrola všech souborů prošla. Anotované masky ani IoU nemáme.
**Pozorování:** kontrolované originály už mají zvíře na černém pozadí v dodaných datech; tento pokus je znovu segmentuje a ořezává.
**Omezení:** průzkumný experiment na již používaném holdout; samostatné Kaggle skóre neměřeno, dosavadní submission se nepřepisuje.
**Reprodukce:** `python tools/run_animal_ablation.py --datasets LynxID2025`.
Zdroj: `../../outputs/animal_sam_ablation/LynxID2025/metrics.json`, `../../outputs/animal_sam_ablation/LynxID2025/mask_examples.png`, report.
