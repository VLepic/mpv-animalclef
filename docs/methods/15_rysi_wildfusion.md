# 15 – WildFusion pro rysy

**Datum:** 2026-11-17. **Rozsah:** rysi. **Stav:** změřeno.

**Metoda:** validační MegaDescriptor z metody 14 + ALIKED-n16 / LightGlue; oficiální WildFusion průměruje dvě isotonic-kalibrovaná skóre. Finální encoder na 77 identitách se k validaci nepoužil.
**Parametry:** 512 bodů, delší strana 512 px, confidence 0.65, top 100 kandidátů query–gallery a query–query; celkem 290083 unikátních párů. Nepočítané lokální páry mají explicitně 0 shod.
**Kalibrace:** pouze původní tuning query–gallery a tuning query–query; bez spline interpolace. K a pravděpodobnostní prahy se následně vybírají na stejném tuning. Holdout se nepoužil k fitu ani ladění.
**Kontroly:** samostatná varianta kalibrovaného MD odděluje vliv kalibrace od přidaných lokálních shod; dávkovaný matcher je ověřen proti nativnímu LightGlue v FP32 i produkčním AMP.
**Validace:** přesně původních 1256 referencí / 643 tuning / 1058 holdout (388 známých, 670 nových dotazů).

| Varianta | Tuning ARI | Holdout ARI | 1-NN známých | kNN známých |
|---|---:|---:|---:|---:|
| MD s mírnými augmentacemi | 0.220252 | **0.176344** | 62.11 % | 63.92 % |
| Kalibrovaný MD | 0.237509 | **0.244347** | 62.63 % | 65.72 % |
| WildFusion MD + ALIKED/LightGlue | 0.576531 | **0.256092** | 85.57 % | 87.11 % |

**Výsledek:** změna ARI proti dosavadnímu mírnému fine-tuningu **+0.079748**. Varianta vybraná podle tuning: **wildfusion**.
**Interpretace:** samotná kalibrace MD přináší velkou část zlepšení; lokální shody navíc proti kalibrovanému MD přidávají ARI **+0.011745**. kNN známých s WildFusion dosahuje 87.11 %.
**Pokrytí rozpočtu:** správná identita je v předvýběru u 381 / 388 známých dotazů; předvýběr obsahuje 34.02 % všech pozitivních query–query párů. Tyto hodnoty jsou následná diagnostika, ne nové ladění rozpočtu.
**Zdroje:** [WildFusion](https://wildlifedatasets.github.io/wildlife-tools/wildfusion/), [ALIKED / LightGlue](https://github.com/cvg/LightGlue).
**Ostatní datasety:** mloci žlutý vzor + SuperPoint/LightGlue, želvy původní MD, ještěři původní fallback; jejich artefakty i dosavadní submission soubory zůstaly podle SHA256 nezměněné.
**Omezení:** průzkumné opakované použití stejného holdoutu; jedna konfigurace/seed. Není naměřeno nové Kaggle skóre a případné zlepšení se na ně nedá přímo převést.
**Reprodukce:** `python tools/run_lynx_experiments.py --only wildfusion --detach`.
Zdroj: `../../outputs/lynx_wildfusion/metrics.json`, report, `../../outputs/lynx_wildfusion/comparison.csv`.
