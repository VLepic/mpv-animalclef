# 30 – Soutěžní odevzdání s grafem rysů a registrací ještěrů

Odevzdání **58527761** dosáhlo veřejného ARI **0,43898**, tedy **+0,01999** proti odevzdání 58521685 s ARI 0,41899. Kaggle API vrátilo stav `COMPLETE` a hash staženého souboru se shoduje s místním CSV. Skóre měří současnou změnu rysí a ještěří větve. [Odevzdání na Kaggle](https://www.kaggle.com/competitions/animal-clef-26-zcu-fav/submissions) · `../../experiments/competition/submission.csv` · [Ověření skóre](../../experiments/competition/kaggle_result.json)

## Srovnávací pokusy 03 a 06

- **Rysi, pokus 03.** Export navázal na uložená soutěžní skóre původního WildFusion. Přiřazení ke známému jedinci používá pět nejbližších snímků galerie a minimální skóre 0,45. Mezi všemi 946 testovacími snímky spočítáme graf 20 vzájemných sousedů. Skóre pro shlukování je 40 % WildFusion a 60 % Jaccardovy podobnosti sousedů. Nezařazené snímky seskupuje average linkage při prahu 0,03. Export reprodukoval všech 946 řádků původní větve s původními prahy a všechny predikce automatického holdoutu s novým nastavením. Graf byl vybrán pro holdout ARI **0,338747** proti 0,256092 u původního WildFusion a 0,320266 u přiřazování po shlucích. `../../experiments/results/03_reciprocal_neighbors/metrics.json` · `../../experiments/competition/submission_manifest.json`
- **Ještěři, pokus 06.** Kontrola břišních skvrn po zarovnání přes snímek 15437 propojila snímky 15241 a 15451. Tři snímky tak patří do jednoho shluku. Celkový počet seskupených ještěřích dvojic vzrostl z 12 na 14 a v CSV se změnil jeden štítek. `../../experiments/results/06_lizard_transitive_registration/composed_pairs.csv`

| Druh | Změněná pole cluster proti 58521685 | Shluky před → po | Dvojice ve stejném shluku před → po |
|---|---:|---:|---:|
| Rysi | 565 | 104 → 61 | 15 041 → 17 924 |
| Ještěři | 1 | 262 → 261 | 12 → 14 |
| Mloci | 0 | | |
| Mořské želvy | 0 | | |

Kontrola potvrdila všech 2 409 jedinečných ID v pořadí vzorového CSV a správné druhové prefixy. SHA256 odeslaného CSV je `fd6ffe6378d39b0d48ea92e9c73fb233d3893625cb53df5d348170b354a6123a`. Export lze zopakovat z `/workspace` příkazem `python experiments/export_submission.py`. Prošlo všech 49 projektových testů. `../../experiments/competition/export_verification.json` · [Exportní skript](../../experiments/export_submission.py)
