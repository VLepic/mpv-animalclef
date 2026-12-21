# 07 – PCA a analýza embeddingů

**Datum:** 17. 11. 2026. **Role:** průzkumná analýza, nikoli klasifikátor.

**Metoda:** PCA původních L2 normalizovaných embeddingů MegaDescriptoru;
randomized solver, seed 2026, 50 komponent. Doplňkově vzorkované páry stejných
a různých trénovacích identit a cosine silhouette na vzorku.

**Výsledky:** první 2 komponenty zachycují **8.67 %** rozptylu, prvních 50
**40.01 %**. Průměrné cosine podobnosti:

| Dataset | Stejný jedinec | Různí jedinci |
|---|---:|---:|
| LynxID2025 | 0.2962 | 0.1873 |
| SalamanderID2025 | 0.4195 | 0.3329 |
| SeaTurtleID2022 | 0.5076 | 0.0259 |

**Závěr:** želví identity se oddělují lépe; u mloků a rysů se distribuce silně
překrývají. Dvourozměrný graf nezachycuje většinu informace a není měřením accuracy.
Zdroje: `../../outputs/baseline/embedding_analysis.json`,
`../../outputs/baseline/embedding_pca.png`, `../../outputs/baseline/similarity_distributions.png`.
