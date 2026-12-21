# 03 – B: SAM RGB na černé + MegaDescriptor

**Datum:** 17. 11. 2026. **Rozsah:** mloci. **Stav:** změřeno.

**Metoda:** SAM 3.1 vyřízne mloka na černé pozadí, ořez má okraj 2.5 %.
Barevný výřez → MegaDescriptor-L-384 → cosine 1-NN a average-link clustering.
Embedding a jeho vstupní normalizace jsou stejné jako u A.

**Parametry:** známá identita od cosine 0.80, clustering od 0.70; tuning beze změny splitu.
**Validace:** stejných 560 referencí / 438 tuning / 390 holdout jako A.

| Holdout ARI | 1-NN známých | Recall@5 známých |
|---:|---:|---:|
| **0.1026** | **1.77 %** | **9.73 %** |

**Závěr:** odstranění pozadí spolu s ořezem pomohlo jen mírně; globální
reprezentace mloků zůstává slabá. Samostatné Kaggle skóre není měřeno.
Zdroj: `../../outputs/salamander_ablation/metrics.json`.
Ukázky: `../../outputs/salamander_ablation/mask_examples.png`.
