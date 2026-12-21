# 10 – Kombinovaný submission: D pro mloky + původní baseline

**Datum:** 17. 11. 2026. **Rozsah:** celý soutěžní test. **Stav:** otestováno uživatelem.

**Metoda:** pro všech 689 mloků varianta D se žlutým vzorem a lokálními shodami;
ostatních 1720 řádků převzato přesně z původní baseline. Pro mloky se obnoví
celá označená galerie 1388 snímků; původní prahy 48 / 24 zůstávají pevné.
Spočítáno 1 193 348 test–train a test–test párů, bez ladění na testovacích identitách.

**Kaggle: 0.27383**, nahlášeno uživatelem 17. 11. 2026.
Předchozí baseline: **0.17398**; změna **+0.09985**.
[Odkaz poskytnutý uživatelem](https://www.kaggle.com/competitions/animal-clef-26-zcu-fav/submissions#).
Konkrétní submission ID ani označení public/private nebylo poskytnuto.

CSV má 2409 řádků, původní pořadí ID a správné prefixy. U mloků má 569 clusterů
a 243 přijatých známých shod; tyto počty samy nevyjadřují správnost.
SHA256: `ea3f295133f83fc450e554cb199d928c9a975d9c461ea83ee338034e3b421f26`.

**Závěr:** celkové skóre se zlepšilo; nelze z něj odvodit samostatné Kaggle ARI mloků.
Opakování: `python tools/generate_salamander_submission.py --batch-size 32`.
Zdroje: `../../outputs/salamander_ablation/submission.csv`,
`../../outputs/salamander_ablation/submission_manifest.json`,
`../../outputs/salamander_ablation/kaggle_result.json`.
