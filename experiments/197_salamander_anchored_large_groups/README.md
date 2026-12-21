# Jak rozdělit 52 hřbetních fotografií se dvěma fyzicky doloženými mloky

**Fotografie 5445 a 5568 se přímo shodují s označenými záběry různých mloků 105 a 233. To prokazuje směs. Četnost každého zvířete ve zbývajících 50 snímcích zůstává neznámá.** Primární řez podle pórů a pigmentu 158 ruší 454 z 1 326 vztahů, archivní 149 ruší 1 289. Na 148 totožných fyzicky potvrzených zátěžových případech se 7–8 skutečnými fotkami jednoho jedince 158 zachoval všechny jeho pravé vztahy, zatímco 149 po 107 ve 146 případech zhoršil celkové ARI. Pokud je však v 52 mnoho různých zvířat fotografovaných jen jednou, nabízí 149 výrazně větší zisk. `dominant_149_158_same_cases.csv` · `public_sensitivity.csv`

Po tomto původním srovnání jsme na **13. prosince od 17:00 UTC** zařadili jediný pokus s rozkladem 149. Vedle dvou různých fyzicky přiřazených identit rozhodla následná kontrola 200, ve které 38 z 52 fotografií nemělo mezi sebou jedinou silnou párovou shodu, a nezávislé ověření vztahů, které by změna mohla ztratit. Všechny výsledky soutěžní skupiny před odevzdáním jsou odhady. [Odhad možných ztrát](../200_salamander_identity_concentration/README.md) · [Ověření přesného exportu](queue_README.md) · `odevzdani/queue.log`

| Řez soutěžní skupiny | Výsledné části | Rozpojené vztahy | Další shoda stejného mloka podle 196 |
|---|---|---:|---|
| Průměrná vazba s původním prahem 158 | 42, 5, 2, 1, 1, 1 | 454 | zachována |
| Jen vynucení dvou různých jmen | 47 a 5 | 235 | zachována |
| Archivní rozklad 149 | 33 částí, největší má 6 fotek | 1 289 | zachována |

Původní třídicí podmínka vyžadovala dva samostatné plně označené přirozené případy s fyzicky nalezenou dvojicí různých kotev. Takové případy jsme nezískali. Čtyři CSV jsou místní podklady pro vyžádané podmíněné srovnání. Obě větve po 146 zachovávají všechny ostatní druhy z ověřeného odevzdání **59720272**. Po přenesení mločího základu mění každý soubor pouze vztahy uvnitř této 52členné skupiny. Ani jeden ze čtyř kandidátů neopakuje celé mločí rozdělení z žádného z 28 dokončených odevzdání. Mezi historickými odevzdáními nebyla dvojice, která by izolovala pouze změny uvnitř 52. Nic se neodesílalo. `exports.csv` · `submission_history.csv`

| Výchozí stav | Primární póry a pigment 158 | Agresivní tělo a pigment 149 |
|---|---|---|
| Ověřené 59720272 | `po_107/pory158/mloci_velka_skupina_pory_a_pigment_po_107.csv` | `po_107/pigment149/mloci_velka_skupina_shoda_tela_a_pigmentu_po_107.csv` |
| Stejné odevzdání s mločí částí 146 | `po_146/pory158/mloci_velka_skupina_pory_a_pigment_po_146.csv` | `po_146/pigment149/mloci_velka_skupina_shoda_tela_a_pigmentu_po_146.csv` |

## Přirozená vyhodnocení a dostupnost kotev

V každé skupině velikosti alespoň 12 jsme před vyhledáváním externích referencí skryli všechny její snímky. Druhý průchod skryl celý panel. Shody 194 uvnitř skupiny i přiřazení více fotek ke stejnému externímu jménu jsou povinné kladné vazby. Přidali jsme ochranu přímého pigmentového překryvu od 24 inlierů. Spojené bloky, které by již obsahovaly protichůdná referenční jména, způsobí abstenci. Zbývající bloky 158 spojuje podle průměrné obrazové rezervy vůči původnímu kalibračnímu prahu q = 0,05, pod zákazem spojit různé kotvy. Datum je k dispozici pro vyhodnocení. Primární klasifikátor neurčuje hranici podle data, srovnávací archivní 149 používá také své původní časové příznaky. Kontrolní větev 149 přebírá jeho obrazový návrh před někdejším zátěžovým vetem. [Protokol před měřením](protokol.md) · [Implementace primárního řezu](cuts.py)

- Ve 24 uložených označených populacích 150 bylo 25 velkých hřbetních skupin, v šesti populacích 195 tři. Dalších 32 hodnoticích populací po 689 známých fotkách mělo záměrně dostupné externí reference, samostatné HDBSCAN v nich našlo 23 velkých skupin. Výpočet nejprve přesně reprodukoval vztahy referenčního panelu 150. V žádné z těchto tří rodin neměla jediná velká skupina dvě různá externě přiřazená jména. Napříč těmito a běžnými základními panely bylo 49 výskytů plně označených velkých skupin mimo fit i kalibraci 158, což představuje 36 různých sad členů. `natural_inventory.csv` · `panels.log`
- Ve třech smíšených populacích se stejnými dvěma soutěžními kotvami se známým členům přimísilo 8, 6 či 17 označených fotek. Primární 158 po 107 odebral mezi známými **13/13, 9/9 a 31/31** chybně spojených vztahů. ARI celé známé části dělené čtyřmi stouplo o 0,00437, 0,00268 a 0,00453. U 149 šlo o **28/28, 15/15 a 136/136**. Tři okolí dokumentují přenos na jiné fotografie, ale vracejí se k téže dvojici kotev 105/233. Vztahy s neoznačeným koncem se do správnosti nepočítají. `natural_evaluation.csv`
- Když jsme v odložených přirozených označených smíšených skupinách dodali dvě náhodné skutečně rozdílné identity jako ideální kotvy, 158 v žádném z 588 přehrání nezhoršil ARI a nejlepší změna ARI/4 byla +0,02657. To měří schopnost řezu při předem známém konfliktu. Nevypovídá to o pravděpodobnosti skutečného externího nalezení takového konfliktu v populaci jiných zvířat. `natural_oracle.csv.gz`

## Zátěž při převaze jediného mloka

Označený trénink obsahuje 784 hřbetů 498 jedinců. Jediný mlok 134 má osm hřbetních fotografií, všech osm v různých dnech. Další jednotlivci mají nejvýše šest. Trénink a soutěž mají společně zastoupený každý rok 2017–2024. V soutěžní skupině 52 jsme našli 30 dnů a nejvýše sedm snímků za den. Tréninkové maximum proto popisujeme jako empirický rozsah. Četnost skrytého jednotlivce může být vyšší. `observed_recaptures.csv` · `years.csv` · `test_dates.csv`

V sestavených 12členných skupinách jsme spojili sedm nebo osm skutečných různých fotek 134 s fotkami dalších známých zvířat. Kotvy se znovu vyhledaly po skrytí všech 12 obrázků. Při výpočtu ARI jsme vždy zachovali ostatní fotografie a jejich původní skupiny ve stejném celém hodnoticím panelu. Tyto případy mají mnoho společných snímků a právě jedno hlavní zvíře.

| Stejné skupiny pro 149 i 158, po 107 | Počet aktivních případů | Případy se zhoršením | Ztracené skutečné dvojice napříč případy | Průměrná změna ARI/4 |
|---|---:|---:|---:|---:|
| 149 | 148 | 146 | 2 201 | −0,00116 |
| 158 | 148 | 0 | 0 | +0,00138 |

Obě metody měly v přímém srovnání všechny identity cílové skupiny mimo fit i kalibraci. Po 146 vyšlo na stejných skupinách −0,00107 a +0,00151. Při širším samostatném přehrání 149 působil na 281 z 426 různých dvanáctičlenných skupin, zhoršil ARI po 107 ve 276 případech. Samostatná kontrola 158 s odlišnými příměsemi aktivovala 218 z 233 sestav, v nejhorším ze tří vnějších kontextů zůstala změna ARI/4 alespoň +0,00052. U těchto výsledků jsou opakované páry výskyty v různých sestavách. Způsobilost k zapnutí, velikost skupiny a přesná kontingence rozhodují víc než samotné procento správně rozpojených dvojic. `dominant_149_158_same_cases.csv` · `dominant_149.csv.gz` · `dominant_large_real.csv.gz` · `dominant_real.csv.gz`

## Citlivost skutečného soutěžního řezu na skrytou pravdu

Tabulka ukazuje **podmíněnou očekávanou změnu ARI/4** při rovnoměrném umístění jedné dominantní identity do skutečně predikovaných částí skupiny 52. Jiná zvířata jsou singletony s výjimkou přímého kladného vztahu podle 196. Obě různé kotvy nikdy nesdílejí jméno. Mimo těchto 52 fotek používáme tři odložené označené výběry po 637 fotkách s jejich skutečnou pravdou i predikcí. V této tabulce nesdílejí skryté identity s dotčenou skupinou. Postup počítá ARI z celé výsledné 689členné populace. Pravou soutěžní kontingenci ani pravděpodobnost jednotlivých koncentrací neznáme. `public_sensitivity.csv` · `ari_break_even.csv`

| Velikost jediné dominantní identity | 158, 454 rušených vztahů | 149, 1 289 rušených vztahů |
|---:|---:|---:|
| Jen doložená dvojice a jinak singletony | +0,00950 | +0,04310 |
| 8 | +0,00810 | +0,03686 |
| 12 | +0,00646 | +0,02872 |
| 20 | +0,00149 | +0,00390 |
| 30 | −0,00897 | −0,03822 |
| 40 | −0,02105 | −0,08628 |
| 51 | −0,03586 | −0,13962 |

Při výběru náhodných 25 %, 50 % nebo 75 % všech fotek vybíráme stejné řádky před i po změně. Ve 512 opakováních na podíl zahrnujeme také nulové změny. Pro 149 při osmifotkové většině vyšel 5.–95. percentil ΔARI/4 při 25 % na +0,01228 až +0,06234, při 50 % na +0,02072 až +0,05457 a při 75 % na +0,02627 až +0,04998. Při dvacetifotkové většině už 149 v záporném pásmu skončil ve 35,5 %, 40,8 % a 35,0 % výběrů. Jde o možná chování náhodných podvzorků, nikoli odhad složení skutečného public splitu. `public_draws.csv.gz`

**Několik početných zvířat může změnit závěr i při nízkém stropu pro jedno zvíře.** Je-li v 52 v každé identitě nejvýše sedm snímků, lze mít až 150 pravých vztahů. Při stropu osm je jich až 174. Pro daný vnější počet pravých, predikovaných a správných vztahů jsme spočetli dolní mez změny při libovolném vnitřním složení, ponechali nejméně jeden fyzicky prokázaný pozitivní vztah. Po 107 je mimo 52 skutečně predikováno 416 kladných vztahů. Při stropu sedm a předpokladu nulového sdílení identit se zbytkem populace vychází pro 149 dolní mez na třech přímo měřených vnějších populacích od +0,00286 do +0,01876. Dosazením přesně 416 predikovaných párů a přenesením párové přesnosti z těchto prostředí se interval dolních mezí změní na **−0,00251 až +0,01448**. Při stropu osm činí −0,00814 až +0,00956. Záporná konzervativní mez udává přípustné riziko, její dosažitelnost všemi binárními relacemi není zajištěna. Soubor uvádí i 52, 156 a 364 pravých spojení mezi skupinou a okolím, obě soutěžní základny i všechny řezy. `multiple_dominant_bounds.csv` · `backgrounds.csv`

## Reprodukce

Z kořene projektu se používají původní modely, přímé shody, SIFT cache a archivované predikce. Pro přesné přehrání kontrolního HDBSCAN potřeboval výpočet čtyři vlákna OpenBLAS. Při třech se referenční rozklad lišil, proto prošly všechny nové populace až po přesném ověření všech vztahů referenčního panelu. Krok `verify_exports.py` pouze čte dokončená odevzdání účtu.

```bash
export PYTHONPATH="$PWD:$PWD/models/lightglue_dependencies" TORCH_HOME=/config/home/.cache/torch
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=2
study=experiments/197_salamander_anchored_large_groups
/opt/venv/bin/python "$study/panels.py"
/opt/venv/bin/python "$study/source.py"
/opt/venv/bin/python "$study/cuts.py"
/opt/venv/bin/python "$study/stress.py"
/opt/venv/bin/python "$study/dominance_mix.py"
/opt/venv/bin/python "$study/replay149.py"
/opt/venv/bin/python "$study/sensitivity.py"
/opt/venv/bin/python "$study/caps.py"
/opt/venv/bin/python "$study/export.py"
/opt/venv/bin/python "$study/verify_exports.py"
```
