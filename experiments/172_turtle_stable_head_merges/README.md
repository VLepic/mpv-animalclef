# Želvy podle hlav a těla v jednom fotografickém dni

**Výsledek na Kaggle** · Veřejné ARI 0.61781 · [Odevzdání 59762384](odevzdani/kaggle_result.json)

Na 12. prosince od **16:00 UTC** je naplánované odevzdání, které spojuje dvě skupiny, když každá vybere druhou jako svého nejlepšího partnera, všechny fotky mají podporu podle obrazu a pocházejí ze stejného dne. Vychází z nejsilnějšího potvrzeného obrazového výsledku dostupného mezi předchozími pokusy. V soutěži přidá 22 párů v šesti sloučeních, pokud uspěje předchozí želví model 75. Bez něj přidá 23 párů v sedmi sloučeních. Obojí je spočítané proti konkrétnímu předchůdci. `zelvy_hlavy_a_tela_ze_stejneho_dne.csv` · `po_sezonnim_slouceni/zelvy_hlavy_a_tela_ze_stejneho_dne_po_sezonnim_slouceni.csv` · `odevzdani/window.json`

| Základ želv | Pět původních sad, správné / přidané | Nová sada A | Nová sada B | Změna želvího ARI v A / B |
|---|---:|---:|---:|---:|
| Před použitím data a vzhledu v 75 | 352 / 353 | 83 / 83 | 38 / 38 | +0,01171 / +0,00610 |
| Po použití 75 | 319 / 320 | 52 / 52 | 2 / 2 | +0,00713 / +0,00031 |

Na dvou nových sadách přidalo hlavové pravidlo po 75 správné vztahy tří různých želv. Tělová regrese při stejném výběru dne a stejném slučování už zachytila 50 z těchto 54 párů. Čtyři navíc patří jednomu jedinci. V soutěži zachytilo samotné tělo 18 z 22 přidaných párů. Po doplnění hlav a směru pohledu přibyla dvě sloučení, jedno mezi jednotlivými snímky a jedno mezi snímkem a trojicí. Ve smíšené sadě A byly po 75 správné všechny tři hodnotitelné přidané páry, ve směsi B měla změněná dvojice neznámou identitu. [Měření obou základů](extra_evaluation.csv) · `../169_turtle_cross_side_transfer/changed_pairs.csv.gz`

Pro každou výchozí populaci jsme osmkrát rozdělili celé skupiny do pěti částí. Po vynechání každé části se znovu spočítala relativní podobnost vůči sousedům i nejlepší partner skupiny. Všech šest soutěžních sloučení ze stejného dne po 75 se zopakovalo pokaždé, když v sadě zůstali oba účastníci (24 až 26 příležitostí). Totéž platilo před 75 pro sedm sloučení (25 až 29 příležitostí). Podmínka 90% opakování na nových známých fotkách vyřadila jednoho ze tří správně spojených jedinců a na soutěžních fotkách nezměnila výsledek. K odevzdání zůstává dříve vymezená varianta s pevným nulovým prahem a jedním dnem. [Protokol před měřením](protokol.md) · `archive_votes.csv` · `summary.csv`

Ze 22 soutěžních párů po 75 jich dvanáct připadá na dvě sloučení dvojice a trojice. V sedmi přirozených panelech chybí označené sloučení přesně této velikosti. V 84 zředěných panelech pokusu 170 bylo u stejné velikosti správných dvanáct různých párů dvou želv. U všech velikostí dohromady bylo v tomto měření správných 481 ze 482 párů u 69 želv. Přísná podmínka jednoho dne ponechala mimo užší soubor sedm širších návrhů párových vztahů, mezi nimi také tři dvojice jednotlivých fotek z různých let. `analogues.csv` · `../170_turtle_same_day_consensus/analogues.csv`

Při cíleném zředění sedmi panelů na skupiny nejvýše po dvou nebo po třech jsme po 75 zaznamenali 462 různých správných párů z 462, které pocházely od 18 želv. Počet zahrnuje 17 želv dosud neověřených na této konkrétní velikosti. Při srovnání se všemi velikostmi v pokusu 170 už bylo hodnoceno všech 18 jedinců a nových zůstává 152 správných párů. Samotné tělo potvrdilo 461 správných párů. U obou odpovídajících soutěžních sloučení jsme sledovali, jak často vzniknou při úplné přítomnosti obou skupin v jiném okolí. Zopakovaly se v 78 z 88 a 76 z 85 výběrů. Skutečné identity soutěžních fotek zůstávají neznámé. [Cílená kontrola velikosti 2 + 3](../173_turtle_two_three_heads/README.md)

Při náhodném výběru poloviny soutěžních fotek zůstalo po 75 v průměru vidět 5,39 z 22 změněných párů. Při výběru poloviny celých fotodnů jich zůstalo 11,00. V označené sadě A vzrostl druhový průměr ARI v 99,2 % náhodných polovin fotek, v sadě B ve 35,7 %. Složení veřejné části soutěže není známé. [Citlivost na výběr fotek a dnů](citlivost.md)

Příprava přehrála všech 24 možných výsledných kombinací předchozích želvích, rysích a mločích modelů. U každé ověřila přesná přiřazení ostatních druhů, přidané želví vztahy, název a kontrolní součet. Plán počítá s maximálně třemi odevzdáními za celý 14. prosinec. Pole komentáře u odevzdání zůstává prázdné. `odevzdani/offline_checks.csv` · `odevzdani/queue.log`

```bash
export OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=2
python -m experiments.turtle_stable_head_merges archive
python -m experiments.turtle_stable_head_merges extra
python -m experiments.turtle_stable_head_merges summary
python -m experiments.turtle_head_submission
```
