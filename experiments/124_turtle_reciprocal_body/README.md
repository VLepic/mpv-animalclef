# Shoda MiewID a tělové LoRA na sedmi želvích panelech

Vyhledávání dvanácti nejbližších snímků podle kteréhokoli ze dvou modelů zvýšilo ARI na všech sedmi 500snímkových panelech. Ze 614 přidaných vztahů bylo správných 474 (77,2 %) u 62 želv. To nedosáhlo předem zvolených 80 %. Přísnější varianta se vzájemnou shodou obou modelů přidala 97/139 správných vztahů u 15 želv. Na řidším panelu obsahovalo osm jejích sloučení jen 15 správných párů ze 46 a ARI kleslo o 0,00433. Ani jednu variantu jsme nezařadili k odeslání. `decision.json` · `evaluation.csv` · `thresholds.json`

| Nové fotky a výchozí stav | Správně přidané páry, kterýkoli model | Změna ARI | Správně přidané páry, vzájemná shoda obou | Změna ARI |
|---|---:|---:|---:|---:|
| 2015–2016 před krokem 75 | 83/87 | +0,01853 | 25/25 | +0,00582 |
| 2015–2016 po kroku 75 | 58/64 | +0,01176 | 0/0 | 0,00000 |
| 2016–2017 před krokem 75 | 105/107 | +0,02338 | 35/37 | +0,00767 |
| 2016–2017 po kroku 75 | 54/74 | +0,00820 | 13/15 | +0,00248 |

V každém novém panelu bylo 295 fotek z 21 dnů prvního roku a 205 z 15 dnů druhého roku. První panel odpovídal soutěžním denním četnostem přesně, druhý vyžadoval přesun osmi snímků. Panely obsahují 73 a 70 želv a sdílejí 24 jedinců. Mezi všemi sedmi hlavními panely se žádná z 3 500 fotografií neopakuje. Pro oba nové panely jsme znovu spočítali obrazové shluky a oba sezónní modely bez jejich identit v učení a ladění. HSU, dvakrát HardNet a následná LoRA daly na nových panelech 126 a 120 skupin, krok 75 je snížil na 110 a 104. `photos.csv` · `daily_profile.csv` · `season_development.csv` · `season_thresholds.json`

U širší varianty vyšlo ve stejném dni správně 273/275 nově spojených vztahů, v různých dnech téhož roku 147/209 a mezi roky 54/130. Tyto podskupiny jsme prohlédli po vyhodnocení. Výpočet na starších panelech reprodukoval oba kosiny na každém převzatém páru s největší odchylkou pod 0,00000003. `added_pairs.csv` · `sensitivity.csv` · `shortlist_reproduction.csv` · [Protokol](protokol.md)

```bash
PYTHONPATH=/workspace:/workspace/models/lightglue_dependencies TORCH_HOME=/config/home/.cache/torch OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python -m experiments.turtle_reciprocal_panels
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python -m experiments.turtle_reciprocal_body
```
