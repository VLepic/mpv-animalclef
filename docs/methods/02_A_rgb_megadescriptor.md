# 02 – A: původní RGB + MegaDescriptor

**Datum:** 17. 11. 2026. **Rozsah:** mloci. **Role:** kontrola původní baseline.

**Metoda:** původní RGB bez segmentace → MegaDescriptor-L-384 → L2 normalizace
→ cosine 1-NN → odmítání známé identity a average-link clustering nových.
Vstup 384×384, mean/std 0.5, embedding 1536 rozměrů.

**Parametry:** známá identita od cosine 0.85, clustering od 0.75; vybrány na tuning.
**Validace:** 560 referencí, 438 tuning, 390 holdout; 113 známých dotazů.

| Holdout ARI | 1-NN známých | Recall@5 známých |
|---:|---:|---:|
| **0.0991** | **0.88 %** | **7.08 %** |

**Závěr:** reprodukuje původní výsledek mloků; globální embedding je zde slabý.
Samostatné Kaggle skóre pouze pro mloky není k dispozici.
Zdroj: `../../outputs/salamander_ablation/metrics.json`.
Srovnání: [společná validace](00_validace.md), `../../outputs/salamander_ablation/comparison.csv`.
