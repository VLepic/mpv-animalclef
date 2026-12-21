# Dvě různé geometrické shody při spojování skupin rysů

V soutěži se našly dvě nezávislé geometrické shody mezi jedinou dvojicí skupin. Jejich spojení by přidalo 15 párů. Přímé shody pokrývaly méně než polovinu alespoň jedné skupiny. Hlavní varianta s požadovaným pokrytím proto nezískala žádný soutěžní návrh. Neodeslali jsme žádné CSV. `proposals.csv` · `evaluation.csv`

| Podpora mezi dvěma skupinami | Vzájemné kalibrační návrhy před prahem | Správné / všechny navržené vztahy | Vzájemné soutěžní návrhy před prahem |
|---|---:|---:|---:|
| Jedna přímo ověřená dvojice | 7 | 44 / 62 | 6 |
| Dvě dvojice bez společné fotografie | 2 | 19 / 19 | 1 |
| Dvě takové dvojice a pokrytí alespoň poloviny každé skupiny | 1 | 4 / 4 | 0 |

Žádný práh nedosáhl požadované kalibrační přesnosti s přínosem pro tři různé rysy. Před prahováním nabídla varianta s pokrytím na smíšeném panelu jeden správný návrh o osmi vztazích. Stejná čtveřice a dvojice fotografií se našly u známých rysů i v panelu B. Všechny patřily jedinému rysovi. Pro vyhodnocení přijatých změn jsme ponechali původní skupiny na každé sadě. `calibration.json` · `decision.json`

Požadavek na dvě hrany bez společné fotografie jsme navíc porovnali s úplným výčtem dvojic hran na 250 náhodných malých grafech včetně remíz. Všechny varianty daly totožné skóre s příslušným úplným výčtem. [Protokol](protokol.md) · [Výpočet](../lynx_two_geometric_matches.py)

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python -m experiments.lynx_two_geometric_matches
```
