# 58 – Vzdálenost učená z rozdílů uvnitř jedince

| Druh | ARI na kalibraci | ARI na 384 fotkách holdoutu | Počet predikovaných shluků |
|---|---:|---:|---:|
| Rys | 0,64473 | 0,46021 | 43 |
| Mlok | 0,29351 | 0,28495 | 272 |

Z obrazových embeddingů sestavíme matici podobností. Pomocí odchylek jednotlivých galerijních snímků od průměru jejich identity potlačujeme směry, které se mění i u stejného jedince. Porovnáváme původní metriku a dvě síly regularizace, čtyři kombinace encoderů, nula až dva kroky rozšíření dotazu o osm sousedů a přímé skóre s volitelnou podporou známých identit. Volbu provádíme podle ARI na celé kalibrační sadě oddělené podle identity od holdoutu. Pro obě sady používáme shodnou označenou galerii. Kód využívá pouze obrazové příznaky. Holdout je opakovaně hodnocený.

U rysů vyhrála na kalibraci kombinace encoderů, regularizace 0,3, jeden krok rozšíření dotazu a podpora z galerie. U mloků vyhrál samotný MiewID s regularizací 0,3 bez dotazové expanze. Ani jedna z těchto konfigurací nedosahuje dosavadní nejlepší metody daného druhu. Rozdíl mezi kalibrací a holdoutem je největší u rysů, kde se liší četnost jedinců.

Reprodukce po extrakci z pokusu 57: `OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=2 python -m experiments.metric_graph`. [Kód](../metric_graph.py) · `lynx_metrics.json` · `salamander_metrics.json`
