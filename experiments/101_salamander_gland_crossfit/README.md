# Jak často se stejná mezihledová dvojice potvrdí při opakovaném učení

Každá ze dvou nezávislých polovin obsahovala 694 fotek. Nový rozpoznávač žlázy se vždy učil a kalibroval na jedincích z opačné poloviny. Při požadavku na alespoň čtyři hlasy ze šesti přidala kombinovaná regrese na první polovině dva správné a jeden chybný pár. Na druhé polovině ani na původním holdoutu nevznikl žádný nový vztah. Jednomyslné hlasování nepřineslo změnu na žádné označené sadě. `evaluation.csv` · `added_pairs.csv.gz`

| Vývojová sada | Počet fotek | Běhy s platným prahem kombinované regrese | Běhy s platným prahem samostatných teček |
|---|---:|---:|---:|
| Původní vývojové identity z 98 | 670 | 2/6 | 3/6 |
| První polovina, 293 jedinců | 694 | 4/6 | 4/6 |
| Druhá polovina, 294 jedinců | 694 | 6/6 | 6/6 |

Jedince jsme třikrát rozdělili a učení a kalibraci pokaždé prohodili. V jednotlivých trénincích kombinované regrese bylo 33–96 správných dvojic mezi navrženými kandidáty. Při výběru prahu jsme požadovali nejméně tři správně rozpoznané jedince a 95 % přesnosti. Každý běh, který vhodný práh nenašel, se zdržel. Výsledky také ukazují, jak citlivé je rozhodnutí na složení kalibrace. `splits.csv` · `calibration.csv`

Jediný přijatý soutěžní pár při čtyřech hlasech už obsahuje místní rezerva 99. Kombinovaná regrese mu dala čtyři hlasy ve druhé vývojové polovině a po dvou hlasech v první polovině a na původních vývojových identitách. Při současné podpoře obou oddělených vývojových polovin se soutěžní predikce nezměnila. Pokus tedy nepřidává nový důvod pro samostatné odevzdání. `vote_counts.csv.gz` · `direct_links.csv` · [Protokol](protokol.md) · [Výpočet](../salamander_gland_crossfit.py)
