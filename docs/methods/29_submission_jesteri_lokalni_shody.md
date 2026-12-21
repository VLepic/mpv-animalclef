# 29 – Soutěžní odevzdání s lokálními shodami ještěrů

Odevzdání **58521685** z 18. 11. 2026 dostalo veřejné ARI **0,41899**. Předchozí maximum 0,36236 odpovídá odevzdání 58482708, takže zisk činí **+0,05663**. Kaggle API vrátilo stav `COMPLETE` a znovu stažený soubor se shoduje s místním CSV podle SHA256. [Odevzdání na Kaggle](https://www.kaggle.com/competitions/animal-clef-26-zcu-fav/submissions) · `../../outputs/salamander_head_lightglue/kaggle_result.json`

| Dataset | Vybraná metoda | Počet změněných řádků proti 58482708 |
|---|---|---:|
| TexasHornedLizards | ALIKED + LightGlue, geometrické ověření a shoda břišních skvrn | 274 |
| SalamanderID2025 | Metoda D se žlutými skvrnami celého těla | 0 |
| LynxID2025 | Původní WildFusion | 0 |
| SeaTurtleID2022 | MegaDescriptor na původním RGB | 0 |

Pro mloky prošla do CSV metoda D podle pravidla, které vyžaduje překonat D na holdoutu u varianty vybrané ladicí sadou. Nejsilnější kombinace na tuningu dosáhla na holdoutu 0,485001 proti 0,489104 u D. Samotné dotrénované tělo dosáhlo 0,489138. Kaggle porovnání proto izoluje změnu u ještěrů a celkový zisk lze připsat její výměně. Výsledkem je veřejné ARI kombinovaného souboru. [Ještěři](27_jesteri_lokalni_shody.md) · [Lokální srovnání mloků](28_mloci_hlava_a_lightglue.md)

Export má 2 409 řádků, shodné pořadí ID jako vzor a platné druhové prefixy. SHA256 je `b713c98c4fc775551f7eb54a1ad67080760605e9b8fbf559155fe9ae024c7285`. Reprodukce exportu používá `PYTHONPATH=/workspace/models/lightglue_dependencies python tools/run_salamander_head_lightglue.py --export`. `../../outputs/salamander_head_lightglue/submission.csv` · `../../outputs/salamander_head_lightglue/submission_manifest.json`
