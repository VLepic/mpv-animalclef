# 04 – C: SAM RGB + SuperPoint/LightGlue

**Datum:** 17. 11. 2026. **Rozsah:** mloci. **Stav:** změřeno.

**Metoda:** stejný barevný SAM výřez jako B. SuperPoint extrahuje nejvýše 256
bodů při delší straně 1024 px; LightGlue porovná jejich popisy. Podobnost je
počet vzájemných shod s jistotou ≥0.65. Počítána celá galerie a query–query páry.

**Parametry:** přijetí známé identity ≥257 shod, average-link clustering ≥24 shod.
Maximum je 256 shod, takže vybraný práh fakticky používá čistý clustering dotazů.
**Validace:** původních 560 referencí / 438 tuning / 390 holdout.

| Holdout ARI | Diagnostická 1-NN známých | Recall@5 známých |
|---:|---:|---:|
| **0.3927** | **32.74 %** | **38.05 %** |

**Závěr:** lokální shody jsou výrazně lepší než globální embedding. Uvedená
1-NN accuracy je samostatná diagnostika; finální clustering nepřijímá známé shody.
Zdroj: `../../outputs/salamander_ablation/metrics.json`.
Detaily: [SuperPoint/LightGlue](11_superpoint_lightglue.md).
