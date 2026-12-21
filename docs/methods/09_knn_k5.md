# 09 – MegaDescriptor a vážené kNN, k = 5

**Datum:** 17. 11. 2026. **Role:** doplňková diagnostika původní baseline.

**Metoda:** pět cosine nejbližších referencí; vážené hlasování s teplotou 0.07.
Původní embeddingy a uložený holdout. V tomto doplňkovém srovnání není
odmítání neznámých identit ani samostatný clustering nových jedinců.

| Dataset | kNN accuracy známých | ARI všech dotazů bez odmítání |
|---|---:|---:|
| LynxID2025 | 60.05 % | 0.2204 |
| SalamanderID2025 | 0.00 % | 0.0257 |
| SeaTurtleID2022 | 78.06 % | 0.5644 |

**Závěr:** drobné zlepšení identifikace známých rysů a želv; neřeší discovery.
Toto ARI nesrovnávej přímo s baseline s odmítáním a clusteringem. Metoda nebyla
vybrána pro původní submission; samostatné Kaggle skóre není k dispozici.
Zdroj: `../../outputs/baseline/knn_comparison.csv`.
