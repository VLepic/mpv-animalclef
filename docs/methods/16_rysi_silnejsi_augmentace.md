# 16 – Silnější augmentace pro rysy

**Datum:** 2026-11-17. **Rozsah:** rysi. **Stav:** změřeno.

**Metoda:** dotrénování stejných posledních dvou bloků MD + LayerNorm, stejný ArcFace, seed, LR, vyvážený sampler a předtrénovaná inicializace jako metoda 14. Mění se pouze augmentace; nejde o pokračování z dotrénovaného modelu.
**Silnější politika:** affine ±10° / 4 % / scale 0.9–1.1; jas/kontrast 25 %, sytost 15 %, grayscale 20 %; blur p=0.2, JPEG p=0.25 a kvalita 55–95, erase p=0.2 a plocha 1–8 %. Bez flipu; tuning a holdout bez augmentací.
**Trénink:** pouze 1256 snímků / 47 identit galerie, batch 8 × accumulation 2, max. 12 epoch a patience 4. Dokončeno 12 epoch, podle tuning vybraná epocha 12.
**Kontroly:** původní mírně augmentovaný fine-tuning i předtrénovaný MD zůstávají samostatné reference. Zamražené parametry jsou bitově stejné.
**Validace:** přesně původních 1256 referencí / 643 tuning / 1058 holdout (388 známých, 670 nových dotazů).

| Varianta | Tuning ARI | Holdout ARI | 1-NN známých | kNN známých |
|---|---:|---:|---:|---:|
| SAM + původní MegaDescriptor | 0.213630 | **0.163492** | 61.08 % | 61.86 % |
| Fine-tuning s mírnými augmentacemi | 0.220252 | **0.176344** | 62.11 % | 63.92 % |
| Fine-tuning se silnějšími augmentacemi | 0.223936 | **0.164017** | 64.95 % | 65.72 % |

**Výsledek:** změna ARI proti dosavadnímu mírnému fine-tuningu **-0.012327**. Varianta vybraná podle tuning: **finetuned**.
**Interpretace:** lepší tuning i přesnost známých identit se nepřenesly do vyššího holdout ARI. Silnější politika nenahrazuje dosavadní mírný fine-tuning; její checkpoint zůstává samostatným experimentem.
**Ostatní datasety:** mloci žlutý vzor + SuperPoint/LightGlue, želvy původní MD, ještěři původní fallback; jejich artefakty i dosavadní submission soubory zůstaly podle SHA256 nezměněné.
**Omezení:** průzkumné opakované použití stejného holdoutu; jedna konfigurace/seed. Není naměřeno nové Kaggle skóre a případné zlepšení se na ně nedá přímo převést.
**Reprodukce:** `python tools/run_lynx_experiments.py --only strong --detach`.
Zdroj: `../../outputs/lynx_strong_augmentation/metrics.json`, report, `../../outputs/lynx_strong_augmentation/comparison.csv`.
