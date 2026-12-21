# 08 – MegaDescriptor a vážené kNN, k = 3

**Datum:** 17. 11. 2026. **Role:** doplňková diagnostika původní baseline.

**Metoda:** tři cosine nejbližší reference; vážené hlasování s teplotou 0.07.
Stejné původní embeddingy, galerie a holdout jako u baseline. V tomto
doplňkovém srovnání se všechny dotazy přiřadí známé identitě, bez odmítání nových.

| Dataset | kNN accuracy známých | ARI všech dotazů bez odmítání |
|---|---:|---:|
| LynxID2025 | 59.54 % | 0.2063 |
| SalamanderID2025 | 0.00 % | 0.0211 |
| SeaTurtleID2022 | 77.97 % | 0.5775 |

**Závěr:** větší k mírně pomohlo některým známým identitám, mlokům ne.
Toto ARI není stejné měření jako finální baseline s odmítáním a clusteringem.
Výběr původní baseline podle tuning preferoval k = 1. Samostatný Kaggle pokus není.
Zdroj: `../../outputs/baseline/knn_comparison.csv`.
