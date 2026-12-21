# 57 – DINOv3 na těle a detailech

DINOv3 při stejném rozhodování jako v pokusu 56 posunulo rysy z 0,41809 na **0,42328** a mloky z 0,45679 na **0,44773**.

| Druh | Kalibrační ARI | Holdout ARI | Párové AP | Správně spojené | Chybně spojené | Chybně rozdělené |
|---|---:|---:|---:|---:|---:|---:|
| Rys | 0,63213 | 0,42328 | 0,77346 | 4 529 | 514 | 9 252 |
| Mlok | 0,47666 | 0,44773 | 0,35652 | 146 | 75 | 282 |

## Postup

Na RTX 5070 Ti jsme extrahovali zmrazené DINOv3 ViT-L/16 při 384 px, revize 30c1109559f65dea34316b0d4842d35c5771fe11. Rysí výřez popisujeme přímo i po zrcadlení. U mloků používáme tělo ze segmentace SAM a samostatný výřez hlavy. Přidáváme kosiny CLS tokenů, průměr příznaků popředí a histogram reziduí lokálních příznaků (VLAD, 32 center). Středy i průměry odhadujeme jen z galerie. U rysů průměrujeme oba směry. Párová kalibrace i 384 hodnocených fotek na druh jsou stejné jako v pokusu 56. Překryv zdrojových fotek s velkou předtrénovací sadou DINOv3 nebyl auditován.

Přidání těchto příznaků do párového klasifikátoru nepřekonalo archivované rysí ARI 0,51552 ani mločí výsledek 0,47353 z experimentu 55. Deskriptory a masky lokálních tokenů jsou uloženy pro další měření.

Reprodukce z kořene projektu vyžaduje postupně `python -m experiments.dense` a `OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=2 python -m experiments.dense_fusion`. [Popis modelu](https://huggingface.co/timm/vit_large_patch16_dinov3.lvd1689m) · [Extrakce](../dense.py) · [Vyhodnocení](../dense_fusion.py) · `lynx_metrics.json` · `salamander_metrics.json`
