# Narovnání kresby mloka před porovnáním

**Výsledek na Kaggle** · Veřejné ARI 0.61034 · [Odevzdání 59704689](kaggle_result.json)

Oprava malých hřbetních skupin zvedla veřejné ARI **0,60979 → 0,61034**. Kaggle přijal odevzdání **59704689**. Liší se pouze mločí část. V 18 skupinách se rozdělilo 36 vztahů, počet predikovaných jedinců na 689 mločích fotkách vzrostl ze 413 na 435. [Potvrzení Kaggle](kaggle_result.json) · `autonomous.csv` · `manifest.json`

Na binární masce těla odhadneme středovou křivku mezi vzdálenými konci. Při hledání cesty mají body u okraje vyšší cenu. Podél křivky normalizujeme šířku těla a z měkké masky žlutých skvrn odebereme 40 řezů po 12 hodnotách. Porovnáme obě orientace osy s pevným zarovnáním i s dynamickým časovým borcením (DTW) v pásmu pěti řezů. K podobnostem MiewID, původního MegaDescriptoru a LoRA přidáme obě vzdálenosti a rozdíly v množství a kontrastu skvrn. Logistický model je samostatný pro hřbetní a pravé pohledy. Použitelné řezy vznikly pro 2 077 snímků. [Postup před vyhodnocením](protokol.md) · [Extrakce](../straighten_pattern.py) · [Porovnání](pattern_distance.cpp)

| Měření na 384 odložených fotkách | Jen embeddingy | Embeddingy a narovnaná kresba |
|---|---:|---:|
| Párové AP, pohled shora | 0,43475 | 0,55902 |
| Párové AP, pravý bok | 0,26439 | 0,27810 |
| ARI před opravami | 0,46382 | 0,46382 |
| ARI po dělení skupin | 0,46513 | 0,47645 |
| ARI po dělení a slučování | 0,46182 | 0,47306 |

Model se učil na 338 fotkách, prahy jsme vybrali na dalších 332 fotkách. Fit, kalibrace a holdout jsou oddělené podle identity. Při dělení podle kresby ubylo sedmi skupinám dohromady 19 chybných párů mezi 20 různými mloky. Všechny správné páry vydržely. Po přidání slučování vzniklo pět chybných párů. [Párová měření](pair_quality.csv) · [Výsledky všech variant](evaluation.csv) · `thresholds.json`

Rozsah soutěžní varianty jsme určili po vyhodnocení holdoutu. Všechny pozorované přínosy byly u hřbetních skupin o dvou až čtyřech fotkách. Odeslali jsme proto pouze dělení takových skupin. Žádný z 36 odstraněných soutěžních párů neměl ani 15 shod v dřívějším SuperPoint/LightGlue na skvrnách. Plná varianta dělení by odstranila 112 párů, z toho 51 při oddělení jediné fotky od 52členné skupiny. Pro takto velkou skupinu holdout neposkytl obdobný příklad. Veřejný výsledek hodnotí společný dopad změn. Správnost každého soutěžního páru z něj určit nelze. [Měření odeslané varianty](selected_metrics.csv) · `test_selected.csv`

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m experiments.straighten_pattern
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=4 python -m experiments.pattern_clusters
python -m experiments.pattern_export
```
