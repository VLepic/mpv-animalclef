# 01 – Původní MegaDescriptor baseline

**Datum:** 17. 11. 2026. **Rozsah:** všechny datasety. **Stav:** změřeno a exportováno.

**Metoda:** předtrénovaný MegaDescriptor-L-384; RGB 384×384, mean/std 0.5,
1536rozměrný L2 normalizovaný embedding, cosine kNN. Porovnáno k = 1/3/5;
tuning vybral k = 1. Odmítnuté nové jedince seskupuje average-link clustering.
Ještěři bez train používají přenesené prahy. Bez dotrénování vah.

| Dataset | Holdout ARI | 1-NN známých |
|---|---:|---:|
| LynxID2025 | 0.1513 | 57.99 % |
| SalamanderID2025 | 0.0991 | 0.88 % |
| SeaTurtleID2022 | 0.8258 | 77.33 % |

**Lokální globální ARI: 0.4778. Kaggle: 0.17398** (nahlášeno uživatelem).
Lokální validace má jiné poměry datasetů a neobsahuje ještěry; skóre nejsou
přímo srovnatelná. Revize modelu: `33b3c6f4ee0c386a4126cc3dcd23843920613fa1`.

Opakování: `python tools/run_baseline.py run` z `/workspace`.
Zdroje: `../../outputs/baseline/metrics.json`, `../../outputs/baseline/submission.csv`.
