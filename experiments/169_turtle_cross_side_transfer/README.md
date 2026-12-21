# Přenos želví hlavové LoRA na dalších 1 000 označených fotografií

Pravidlo z pokusu 168 s předem zvoleným nulovým prahem po sezónním sloučení 75 správně přidalo všech **1 050 dvojic fotek** ve dvou sadách po 500 snímcích. Sloučilo 14 dvojic skupin, každou u jiné želvy. Druhové ARI vzrostlo v sadě A z 0,81883 na 0,90425 a v sadě B z 0,67998 na 0,73771. Všech 1 050 párů tak pochází ze čtrnácti rozhodnutí. Výsledek splnil předem zapsané podmínky pro přenos na další označené snímky. [Protokol](protokol.md) · `evaluation.csv` · `decision.json`

| Sada po sezónním sloučení | Označené fotky / všechny | Správné / hodnotitelné přidané páry | Všechny přidané páry | Změna ARI na označených fotkách |
|---|---:|---:|---:|---:|
| A | 500 / 500 | 664 / 664 | 664 | +0,08542 |
| B | 500 / 500 | 386 / 386 | 386 | +0,05772 |
| Polovina A se soutěžními fotkami | 250 / 500 | 226 / 226 | 292 | +0,12133 |
| Polovina B se soutěžními fotkami | 250 / 500 | 93 / 93 | 140 | +0,04022 |

Ve smíšených sadách přibylo dohromady také 113 párů s alespoň jednou neoznačenou fotkou. U těch správnost neznáme. Při postupném vynechání každé známé želvy z vyhodnocení zůstal nejmenší přírůstek ARI na úplných sadách +0,04844 a +0,04170, ve směsích +0,04205 a +0,00099. Při aplikaci před sezónním krokem bylo na úplných sadách správně 728 ze 728 a 427 ze 427 nových párů. `leave_one_out.csv` · `merges.csv`

## Přínos těla, hlav a směru pohledu

Následující porovnání používá stejné úplné sady po kroku 75 a stejný nulový práh. K dispozici bylo 479 použitelných výřezů hlavy v sadě A a 471 v sadě B. Na úplných sadách se každá přidaná dvojice u všech čtyř metod shodovala se známou identitou. `evaluation.csv` · `changed_pairs.csv.gz`

| Použité rysy | Přidané páry A | Přidané páry B | Správně spojené různé želvy celkem | Přidané páry v soutěži |
|---|---:|---:|---:|---:|
| Dva tělové modely | 660 | 365 | 12 | 22 |
| Tělo a původní hlavová LoRA | 768 | 365 | 13 | 32 |
| Tělo a obě hlavové LoRA | 768 | 365 | 13 | 32 |
| Tělo, obě hlavy a odhad směru pohledu | 664 | 386 | 14 | 29 |

Na sadě A přidala původní hlavová LoRA oproti samotnému tělu 108 párů. Po doplnění nového hlavového vektoru zůstal počet stejný na obou sadách. Varianta s odhadem směru pohledu pomohla nejvíce různým želvám. Největší celkový počet správných párů přinesly obě varianty bez směru s hlavou, každá 1 133.

## Vztah k soutěžním datům

Na soutěžních fotkách pravidlo zopakovalo všech 12 sloučení z pokusu 168, dohromady 29 nových párů. Z toho 22 párů pochází z jediného dne. Mezi sedmi úplnými označenými sadami chyběl protějšek pro tři soutěžní páry samotných fotek z různých roků i pro dvě sloučení dvoučlenné a tříčlenné skupiny z jednoho dne (12 párů). Pro dvě jednotlivé soutěžní fotky z různých dnů téhož roku byl jediný srovnatelný označený příklad a spojení bylo chybné. Širší pravidlo proto v tomto pokusu vlastní odevzdání nedostalo. Menší skupiny ze stejného dne dál prověřují pokusy 170 a 172. `test_analogues.csv` · [Kontrola stejného dne](../170_turtle_same_day_consensus/protokol.md) · [Kontrola stability](../172_turtle_stable_head_merges/protokol.md)

U 14 z 29 soutěžních párů se obě fotky ocitly v téže smíšené sadě. Nové pravidlo znovu spojilo osm, tři už spojil výchozí postup a tři zůstaly oddělené. Po novém výpočtu měla každá z pěti sad obrazových vektorů na 483 společných soutěžních fotkách minimální kosinovou podobnost přes 0,999999. Všechny čtyři metody zopakovaly původní rozdělení 500 soutěžních fotek z pokusu 168. `competition_contexts.csv` · `reproduction.csv`

## Výběr snímků a výpočet

Sada A obsahuje 45 želv, sada B dalších 44. Všech 1 000 fotografií leží mimo pět hlavních dřívějších panelů, společný holdout a původní galerii MiewID. Přesně 266 snímků se poprvé objevilo v jakémkoli místním želvím panelu, zbývajících 734 již použila doplňková měření. Část želv se na dřívějších panelech vyskytovala na jiných snímcích. Z výběru jsme vyřadili celé identity použité k tréninku a výběru epochy hlavových adaptérů a k učení nebo kalibraci párové regrese. Pro každou směs jsme k 250 označeným fotkám přidali jinou polovinu soutěžních snímků. Její výsledek proto měří citlivost na okolní fotky a částečně používá tytéž známé snímky jako příslušná úplná sada. `photos.csv` · [Výběr a výpočet obrazových rysů](../turtle_cross_side_transfer.py)

Pro všechny čtyři sady jsme obnovili výchozí skupiny včetně HSU, dvou průchodů HardNetu, tělové LoRA a sezónního kroku 75. Sezónní model i jeho prahy jsme vybrali mimo želvy v obou úplných sadách. Párová regrese převzala vývojové vzorky, rysy a nulový práh z pokusu 168. Směr pohledu se odhadoval z obrazu. Ze všech 1 500 různých fotografií (1 000 označených a 500 soutěžních) mělo 1 433 použitelný výřez hlavy. `season_tuning.csv` · `masks.csv` · [Vyhodnocení](../turtle_transfer_evaluation.py)
