# Želvy na fotografiích z novějších sezón

Datum pořízení zlepšilo shlukování želv vůči stejnému modelu pracujícímu pouze s obrazem ve všech osmi hodnocených epizodách. Každá obsahuje 500 fotek. Učení využilo roky 2010–2016, výběr prahů 2017–2018. Soutěžní fotky pocházejí až z let 2023–2024. V každém dvouletém období se čtyři náhodné výběry snímků překrývají.

| Odložené období | Průměrné ARI samotných embeddingů | Obrazový párový model | Obraz a datum | Nejmenší zisk data proti obrazu v jedné epizodě |
|---|---:|---:|---:|---:|
| 2019–2020 | 0,86497 | 0,87739 | 0,90320 | +0,01142 |
| 2021–2022 | 0,80471 | 0,81244 | 0,84312 | +0,01784 |

Model používá čtyři zmrazené obrazové reprezentace, příslušnost ke stejnému fotografickému dni, časový odstup a podobnost k dalším vizuálním sousedům. Na označených pozdějších obdobích se úplnou výměnou obrazové predikce přidalo 257 správných párů z 327, respektive 485 z 598. Součty zahrnují opakované snímky v různých epizodách. Roky 2021–2022 mají pouze 26 různých dnů focení, zatímco soutěžních 500 želvích fotografií je z 36 dní.

Úplná výměna želví části odevzdání 59704689 by přidala 110 párů a odstranila 244 z původních 791. Z těchto odebraných párů připadá 154 na fotografie ze stejného dne. Dosavadní soutěžní metoda už datum využívá a pracuje i s lokálními obrazovými shodami. Výhoda vůči čistě obrazové kontrole proto nestačí k výměně. Samostatné konzervativní dělení by na soutěži odstranilo 96 párů, zatímco v osmi epizodách nejsilnější obrazové kontroly změnilo dohromady pouze tři. Odevzdání jsme vynechali a přenos na skutečné výchozí skupiny ověřujeme samostatně.

[Protokol](protokol.md) · `evaluation.csv` · `summary.csv` · `settings.json` · [Příprava embeddingů](../season_features.py) · [Vyhodnocení](../turtle_seasons.py)
