# 05 – D: žlutý vzor + SuperPoint/LightGlue

**Datum:** 17. 11. 2026. **Rozsah:** mloci. **Stav:** nejlepší ze čtyř lokálních variant.

**Metoda:** SAM 3.1 maska těla → žlutý vzor pomocí LAB/Otsu uvnitř masky
→ binární obraz → SuperPoint/LightGlue. Nejvýše 256 bodů, delší strana 1024 px,
podobnost = počet vzájemných shod s jistotou ≥0.65. Orientace se nenarovnává.

**Parametry:** přijetí známé identity ≥48 shod, average-link clustering ≥24 shod.
**Validace:** 560 referencí, 438 tuning, 390 holdout; shodná s A–C.

| Holdout ARI | 1-NN známých | Recall@5 známých |
|---:|---:|---:|
| **0.4891** | **38.94 %** | **39.82 %** |

Při dostupnosti reference stejného pohledu: 1-NN **61.97 %** na 71 dotazech.
**Závěr:** nejlepší lokální výsledek; omezením zůstává propojení pohledů.
Použita pro mloky v [kombinovaném submission](10_kombinovany_submission.md)
s Kaggle skóre **0.27383**; toto skóre zahrnuje i ostatní datasety.
Zdroj: `../../outputs/salamander_ablation/metrics.json`.
