# 53 – Slepé vizuální párování mloků subagentem GPT

Agent dostal jako obrázkové přílohy 12 anonymních panelů. V každém měl z horního snímku poznat stejného mloka mezi třemi pravými boky nebo odmítnout všechny tři. U každé možnosti viděl barevný výřez z původní fotografie a jeho automatický detail hlavy. Zadání žádalo vybírat podle anatomie a kresby, ignorovat pozadí a vrátit rozhodnutí, subjektivní jistotu a stručný důvod. Agent začal bez historie konverzace. Nedostal klíč, číselná ID, skóre ani údaj o poměru pozitivních a negativních panelů. Do spouštěcího volání jsme nepředali jméno konkrétního modelu, použilo se dědění z rodičovské relace.

## Výběr fotek

Panely pocházejí z kalibrační části experimentu 52. Dotazy patří 12 různým jedincům. V šesti panelech byl správný bok přítomný už mezi původními kandidáty. Vybrali jsme nejlépe hodnocený dostupný správný bok a dvě globálně nejpodobnější dostupné záměny různých identit. V šesti dalších panelech neměl dotaz partnera v původní kandidátní sadě. Vybrali jsme tři globálně podobné záměny. Žádná z 36 kandidátních fotek se neopakuje. Seed 53 určil pořadí případů, výběr dotazů i umístění A/B/C. Kód sloužil organizátorovi k přípravě panelů a vyhodnocení odpovědí. [Výběr a sestavení panelů](prepare.py) · `panels` · `key.csv`

Předem rozlišujeme správná spojení při přítomnosti partnera, chybné volby, odmítnutí přítomného partnera a odmítnutí při absenci partnera. Na vyvážené sadě by strategie vždy odmítnout měla 6/12 celkově a nula nalezených partnerů. Globální skóre při vynucené volbě jednoho ze tří rozpoznalo 2 z 6 přítomných partnerů. Tato kontrola používá stejné embeddingy jako výběr obtížných záměn. Malý pilot s poměrem 1:1 měří čtení již nabídnutých fotek. V minulém holdoutu mělo mezi kandidáty novou správnou shodu jen 13 ze 156 horních dotazů. [Předchozí experiment](../salamander_gland/README.md)

## Výsledek

| Situace | Případy | Rozhodnutí |
|---|---:|---|
| Správný bok byl přítomen | 6 | 3 správná spojení a 3 odmítnutí |
| Mezi kandidáty žádný správný bok nebyl | 6 | 5 správných odmítnutí a 1 falešné spojení |

Agent rozhodl správně v 8/12 případech. Ze čtyř přijatých spojení byla tři správná (75 %). Nalezl 3/6 dostupných partnerů. V případu 08 rozpoznal skutečnou shodu podle dvojice drobných žlutých značek mezi skvrnami a za hlavou. V případu 07 vybral nesprávného jedince podle rozložení teček v širší části skvrny. Jistotu zde hodnotil jako střední. Ve dvou případech s vysokou jistotou rozhodl správně (jedno spojení, jedno odmítnutí). Na základě tak malého vzorku nelze určit práh pro automatické slučování. [Původní odpovědi agenta](answers.csv) · `graded.csv` · `metrics.json` · [Dvě souběžné diagnostiky experimentu 52](diagnostika.md)

## Rozsah jednoho průchodu soutěžním testem

Záznam vizuálního subagenta potvrdil model `gpt-6.2-astra` s úsilím `high`. Pilot zpracoval 12 panelů. Ze 689 testovacích mloků má 391 fotek pohled shora, 296 zprava a dvě zleva. Počítáme párování shora–zprava a nejvýše tři kandidáty na panel pro jeden horní snímek.

| Rozsah | Panely | Násobek pilotu |
|---|---:|---:|
| Jen tři kandidáti na každý horní snímek | 391 | 32,6× |
| Všechny kandidátní dvojice z předvýběru experimentu 50 mezi různými shluky obrazové větve (3 843 dvojic) | 1 338 | 111,5× |
| Každý horní snímek se všemi 296 pravými boky (115 736 dvojic) | 38 709 | 3 225,75× |

U předvýběru se počet panelů zaokrouhluje nahoru zvlášť pro každý horní snímek. Násobky vyjadřují množství obrazového materiálu při stejném rozložení panelů.
