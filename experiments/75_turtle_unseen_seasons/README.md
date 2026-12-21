# Dvě celé želví sezóny s dosud neviděnými jedinci

**Výsledek na Kaggle** · Veřejné ARI 0.61143 · [Odevzdání 59720218](kaggle_result.json)

Zachování dosavadních skupin a přidání shod, na kterých se shodnou sezónní a obrazový model, zvýšilo ARI na obou 500snímkových panelech. V prvním opravilo vztahy u šesti jedinců, ve druhém rovněž u šesti. Panely sdílejí nula identit. Žádná z těchto želv nebyla v galerii projektu ani ve třech označených sadách pro modely hlavy. `2019_20_photos.csv` · `2021_22_photos.csv`

| Období | Počet jedinců | Počet dnů | Výchozí ARI | ARI po sloučení | Správně přidané páry | Chybně přidané | Nejmenší změna ARI po vynechání jedince |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2019–2020 | 44 | 29 | 0,72856 | 0,74537 | 72 | 4 | +0,01120 |
| 2021–2022 | 36 | 20 | 0,75616 | 0,76745 | 69 | 0 | +0,00549 |
| Dřívější společný holdout (384 fotek) | 37 | – | 0,76292 | 0,76386 | 4 | 0 | +0,00024 |

Pro oba nové panely jsme znovu spočítali celý výchozí postup včetně obrazových vah, sousedství, geometrie, dvou kol HardNetu a opravy tělovou LoRA. Na skutečných soutěžních fotkách reprodukce dala shodné fáze HSU A, C a F a shodných všech 124 750 rozhodnutí o dvojicích v odevzdání 59704689. Na nových datech samotný HardNet zvýšil ARI fáze F z 0,69456 na 0,73094 a z 0,59080 na 0,78703. Pozdější oprava tělovou LoRA na těchto dvou panelech část zisku ubrala. `test_reproduction.json` · `evaluation.csv`

Kaggle 11. prosince přidělil odevzdání **59720218** veřejné skóre **0,61143**. Oproti výchozímu odevzdání 59704689 se skóre zvýšilo o **0,00109** z 0,61034. Soubor změnil pět želvích řádků. Všech 1 909 fotografií ostatních druhů souhlasí s výchozím odevzdáním. `zelvy_slouceni_podle_vzhledu_a_data.csv` · [Potvrzení Kaggle](kaggle_result.json) · `plan.json` · [Výsledek výchozího odevzdání](../63_salamander_pattern/kaggle_result.json) · [Výsledky řidšího výběru](../76_turtle_sparse/README.md) · `manifest.json`

Přísnější i volnější slučování dospělo ke stejnému výsledku. V odevzdaném souboru se spojily čtyři dvojice skupin a vzniklo šest párových vztahů, všechny ze stejného fotografického dne. Úplná výměna za sezónní model přinesla na prvních dvou panelech vyšší ARI 0,83305 a 0,81478. Na soutěži by však přidala 110 párů a odstranila 244, zatímco v novější podmnožině dřívějšího holdoutu snížila celková výměna ARI o 0,07663. V nových panelech je 3 309 a 4 644 skutečných shod, proto jsme před odevzdáním ověřili také řidší skladbu výběru. `test_independent_merges.csv` · [Dřívější časová kontrola](../72_turtle_parent/README.md) · [Protokol](protokol.md) · [Výpočet základní metody](../turtle_shadow_parent.py) · [Sloučení](../turtle_shadow_eval.py)

Na další sadě s četnostmi fotografování podle dnů byla správná 24 z 29 nových spojení. Na pátém plném panelu přibylo 34 správných vztahů a žádný chybný. Všech pět 500snímkových panelů dohromady obsahuje 2 500 různých fotografií, správných bylo 226 z 235 doplněných párů. Některé želvy mají fotografie ve více panelech. [Panel podle fotografických dnů](../95_turtle_capture_bouts/README.md) · `../97_turtle_small_cross_year/full/season_evaluation.csv`
