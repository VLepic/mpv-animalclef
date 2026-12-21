# 56 – Společné skórování lokálních shod a galerie

Na pevném holdoutu stouplo mločí ARI proti třem globálním encoderům z 0,24273 na **0,45679**. U rysů kleslo z 0,51552 na **0,41809**. Starší mločí metoda z experimentu 55 měla 0,47353.

| Druh | Kalibrační ARI | Holdout ARI | Správně spojené páry | Chybně spojené | Chybně rozdělené |
|---|---:|---:|---:|---:|---:|
| Rys | 0,65348 | 0,41809 | 4 430 | 440 | 9 351 |
| Mlok | 0,47388 | 0,45679 | 148 | 69 | 280 |

## Postup

Ke kosinům MiewID, MegaDescriptoru a MegaDescriptor-DINOv2 přidáváme pro rysy dva galerijně dotrénované MegaDescriptory a počty lokálních shod ALIKED/LightGlue. U mloků přidáváme LightGlue na těle, žlutém vzoru a hlavě. Každý zdroj poskytuje přímé skóre, rozdíl proti čtvrtému sousedovi a podporu pro společnou identitu z označené galerie. Vstup zahrnuje orientaci a u mloků shodu kalendářního dne. Pořadí exportu a jméno souboru do modelu nevstupují.

Párový gradient boosting trénujeme na dvojicích ladicích snímků. Tři části jsou oddělené podle identity. Pro každý fold se učí ze dvojic s oběma konci mimo fold, způsob spojování a práh vybíráme podle průměrného ARI na třech odložených částech. Potom učíme na celé kalibraci a vyhodnocujeme archivovaný holdout 384 fotek každého druhu. Kalibrace má 417 rysích a 355 mločích fotek, identity kalibrace a holdoutu jsou disjunktní. Galerie může obsahovat jiné snímky známých jedinců. Jde o opakovaně hodnocený lokální holdout.

U rysů párové AP 0,76283 doprovází nízká úplnost výsledných shluků. U mloků obrazové shody a datum dohromady zlepšily výsledek proti globální větvi. Tento pokus neodděluje účinek jednotlivých příznaků.

Reprodukce z kořene projektu: `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=4 python -m experiments.fusion`. [Kód](../fusion.py) · `lynx_metrics.json` · `salamander_metrics.json`
