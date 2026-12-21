# 14 – Rysi: fine-tuning MegaDescriptoru

**Datum:** 2026-11-17. **Rozsah:** rysi. **Stav:** změřeno.

**Metoda:** stejné SAM RGB výřezy na černém pozadí → MegaDescriptor-L-384; dotrénují se poslední dva bloky a finální LayerNorm pomocí ArcFace. Při inferenci zůstává cosine kNN a average-link clustering.
**Trénink:** 1256 snímků / 47 identit původní galerie. Tuning 643 a holdout 1058 snímků nevstupují do gradientů; epochu vybírá pouze tuning ARI.
**Konfigurace:** seed 2026, batch 8 × accumulation 2, LR backbone 1e-05, ArcFace 0.001, margin 0.3, scale 32.0; BF16, vyvážené identity a mírné augmentace.
**Průběh:** 7 epoch, vybraná trénovaná epocha 3; max. 12, patience 4. Zamražené váhy zůstaly bitově stejné.

| Model | Tuning ARI | Holdout ARI | 1-NN známých | kNN známých |
|---|---:|---:|---:|---:|
| Původní MD se SAM | 0.213630 | **0.163492** | 61.08 % | 61.86 % |
| Fine-tuned MD se SAM | 0.220252 | **0.176344** | 62.11 % | 63.92 % |

**Výsledek:** změna holdout ARI **+0.012852**. Volba mezi původním a trénovaným modelem podle tuning: **finetuned**.
**Parametry trénovaného modelu:** k=3, známá identita od cosine 0.5, clustering od 0.35.
**Ostatní datasety:** mloci zachovávají žlutý vzor + SuperPoint/LightGlue, želvy původní MD, ještěři původní fallback. Předchozí modely, metriky a submission soubory se nepřepisují.
**Omezení:** jedna seed; průzkumné opakované použití stávajícího holdout. Není naměřeno nové Kaggle skóre. Uvedené validační skóre patří modelu trénovanému pouze na galerii.
**Reprodukce:** `python tools/run_lynx_finetune.py --detach`; uložený `last.pt` umožňuje navázat po dokončené epoše.
Zdroj: `../../outputs/lynx_finetune/metrics.json`, `../../outputs/lynx_finetune/history.csv`, report.

**Finální model:** 2957 snímků / 77 identit, pevně 3 epoch podle již vybrané konfigurace. `../../outputs/lynx_finetune/final_all_train/model.pt` je připravený k inferenci; vlastní holdout skóre nemá, protože už trénoval i na těchto snímcích.
**Načtení:** `from lynx_finetune.inference import load_encoder`; `model, info = load_encoder('/workspace/outputs/lynx_finetune/final_all_train/model.pt')`.
