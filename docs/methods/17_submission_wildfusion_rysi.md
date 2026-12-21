# 17 – Submission: WildFusion pro rysy

**Datum:** 2026-11-17. **Stav:** Kaggle skóre nahlášeno uživatelem.

**Metoda rysů:** SAM RGB výřezy → finální MegaDescriptor z metody 14 (2957 snímků / 77 identit, mírné augmentace, 3 epochy) + ALIKED-n16/LightGlue. Oficiální WildFusion průměruje kalibrovaná skóre. V galerii je celý označený train; dotazy jsou 946 soutěžních testů.
**Pevné nastavení z metody 15:** k=5, přijetí známé identity od 0.4, average-link clustering od 0.075; top 100 query–gallery a query–query, 512 bodů / delší strana 512 px, confidence 0.65. Nevybrané lokální páry mají 0 shod. Kalibrace se přesně rekonstruuje z původních tuning párů; test se neladí.
**Ostatní datasety:** 689 mloků zachovává žlutý vzor + SuperPoint/LightGlue; 500 želv původní MD a 274 ještěrů původní fallback. Všech 1463 ne-rysích řádků je shodných s předchozím submission se skóre 0.27383.
**Výstup:** `../../outputs/lynx_wildfusion/submission.csv`, 2409 řádků; pořadí i ID odpovídají sample. Rysi: 104 clusterů, 436 přijatých známých dotazů; 158158 lokálních párů.
**Validace metody:** ARI 0.256092 / kNN známých 87.11 % patří galerijnímu validačnímu encoderu z metody 15. Finální encoder už viděl všechna označená data a vlastní nezávislé holdout skóre nemá. Výsledek soutěžní inference se eviduje samostatně.
**Kaggle výsledek:** **0.36236**, změna **+0.08853** proti 0.27383. Jde o celý kombinovaný submission, nikoli samostatné skóre rysů. Nahlášeno uživatelem 2026-11-17; nezávisle neověřeno. `../../outputs/lynx_wildfusion/kaggle_result.json`.
**SHA256 CSV:** `03747555723f92e1d25f98b6ef99e6f94ea1d93c62b60e08e47c543f7ab35d2d`.
**Reprodukce:** `python tools/generate_wildfusion_submission.py`.
**Audit:** `../../outputs/lynx_wildfusion/submission_manifest.json`. Předchozí CSV, modely i validační výsledky jsou zachované. CSV se na Kaggle automaticky neodesílá.
