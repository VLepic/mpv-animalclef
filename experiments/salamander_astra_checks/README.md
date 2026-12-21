# 54 – Astra jako poslední kontrola mločích shluků

Na 384 označených fotkách 208 mloků z obrazové větve jsme zkoušeli, zda Astra odmítne chybné návrhy lokálního modelu. Reprodukovali jsme skóre experimentu 52 a jeho původních pět nejsilnějších hran. Pro širší zkoušku jsme vzali také prvních 30 při nejvýše jednom návrhu na horní snímek. Pořadí ani prahy jsme neladili podle odpovědí Astry. Samostatně jsme otestovali změny automatického detektoru pravé skvrny. [Původní experiment](../salamander_gland/README.md) · [Oprava detektoru](detector/README.md)

## 1. Slepé ověření páru

Z 2 059 kandidátů mezi různými výchozími shluky přišlo do vizuálního testu 30 nejsilnějších návrhů podle teček a obrysu. Jen dvě navržené hrany byly správné, u 26 horních fotek nebyl mezi kandidáty žádný správný partner z jiného shluku. Ve dvou dalších případech existoval správný kandidát, ale lokální model navrhl chybného. Původní kalibrační požadavek experimentu 52 na 95% přesnost by sám do dalšího kroku neposlal žádnou hranu. Testujeme tedy strategii nabídnout pevný počet návrhů a právo konečného přijetí dát vizuálnímu ověřovači.

Každý anonymní panel ukázal obě fotky, vždy celé tělo, automatický výřez hlavy a okolí skvrny. Pro srovnatelnost všech rozhodnutí jsou tyto panely založené na původním detektoru. Pořadí případů určil seed 54. Tři instance GPT-6.2 Astra s úsilím high dostaly po deseti panelech. Nedostaly historii, ID, klíč, skóre, informaci o pořadí návrhů ani přístup k výběru snímků. Přijetí vyžadovalo odpověď CONFIRM. REJECT označuje viditelný rozpor a UNCERTAIN nedostatek evidence. [Přesná zadání](prompts.json) · `pairs` · [Všechny odpovědi](answers.csv)

Astra rozpoznala 1 ze 2 správných návrhů a potvrdila 0 z 28 záměn. Zbývající pravý pár označila za nejistý. Z chybných párů 20 odmítla pro viditelný rozpor a u osmi si nebyla jistá. Přesnost 1/1 mezi přijatými hranami vychází z jediného rozhodnutí. Při slučování jsme zachovali původní pravidlo jednoho spojení na výchozí shluk v jednom průchodu. Přijímat všechny lokální návrhy proto neznamená, že se všech 30 hran promítne přímo do shluků. `graded.csv` · `results.csv`

| Pravidlo | Správné / chybné přijaté návrhy z 30 | Skutečná sloučení | Nové správné / chybné vztahy fotek | Mločí ARI |
|---|---:|---:|---:|---:|
| Výchozí shluky | 0 / 0 | 0 | 0 / 0 | 0,46382 |
| Lokální top 30 | 2 / 28 | 19 | 8 / 78 | 0,43368 |
| Přijmout pár potvrzený Astrou | 1 / 0 | 1 | 6 / 0 | 0,47637 |
| Pouze veto z další fotky | 2 / 12 | 11 | 8 / 40 | 0,45533 |
| Potvrzení páru a následná kontrola další fotkou | 1 / 0 | 1 | 6 / 0 | 0,47637 |

U původních **pěti** návrhů měl lokální model samotný ARI 0,47203 s osmi správnými a třinácti chybnými novými vztahy. Samotná kontrola další fotkou dosáhla 0,47721 s osmi správnými a pěti chybnými vztahy. Požadavek na potvrzení primárního páru dal stejný výsledek jako u 30 návrhů – jedinou přijatou hranu 4028–4027. Holdout již sloužil k vývoji předchozích experimentů a pravdu pro jeho top 5 jsme jako organizátoři znali. Samotní vizuální hodnotitelé ji neviděli. Jde o lokální výsledek bez soutěžního odevzdání.

## 2. Přesnější lokalizace skvrny a nové pořadí

U horních pohledů omezujeme hledání žluté skvrny podle polohy hlavy a její střed odhadujeme ze skupiny tmavých pórů. Z opravených výřezů znovu počítáme tvar, tečky i texturu. Na 13 známých snímcích vzrostl počet zásahů z 9 na 13. Na 16 předem vylosovaných jiných jedincích, označených bez znalosti predikce až po fixaci detektoru, vzrostl z 9 na 13. Pět chyb se opravilo, jednou detektor přeskočil na opačnou stranu. Medián odchylky na těchto 16 vzrostl z 0,060 na 0,105 délky skvrny. `detector/fresh_audit.jpg` · [Samostatné vyhodnocení obou úprav](detector/README.md)

Po přeučení stejného párového skórování vzrostla průměrná přesnost pořadí (AP) z 0,107 na 0,271 na kalibraci a z 0,130 na 0,229 na holdoutu. Mezi pěti nejlepšími hranami byly čtyři skutečné shody proti původním dvěma. Práh 0,167661 zvolený na samostatné kalibraci propustil na holdoutu tři hrany, všechny správné. Jejich sloučení přesto vytvořilo i 17 chybných vztahů mezi fotkami, protože některé výchozí shluky již obsahují více jedinců. Známých 13 jedinců zahrnuje všechny dostupné kladné dotazy pro toto hodnocení pořadí. Nových 16 anotací ověřuje lokalizaci, samostatné ověření přenosu ARI na nové jedince zatím chybí. `rerank.csv` · `updated_model.json`

Dvě čerstvé instance Astry posoudily pět nových párů a nezávisle i pět panelů s dalšími členy shluků. Mezi třemi nad prahem označily všechny tři původní dvojice jako UNCERTAIN. U čtvrté v pořadí Astra správně potvrdila totožnost, ale další fotka přinesla veto. Sloučení těchto dvou shluků by skutečně přidalo jeden správný a tři chybné vztahy. Pátou hranu označila Astra správně jako REJECT. [Vizuální rozhodnutí](updated/answers.csv) · `updated/results.csv`

| Pravidlo na holdoutu s opraveným detektorem | Tři nad prahem, ARI | Prvních pět, ARI |
|---|---:|---:|
| Výchozí obrazová větev | 0,46382 | 0,46382 |
| Lokální model | **0,47353** | 0,47111 |
| Vyžadovat potvrzení páru Astrou | 0,46382 | 0,46398 |
| Pouze veto podle další fotky | 0,47127 | 0,47127 |
| Potvrzení páru a následné veto | 0,46382 | 0,46382 |
| Průzkumně vyřadit jen výslovný REJECT primárního páru | 0,47353 | 0,47364 |

Poslední řádek je dodatečná interpretace již zapsaných odpovědí. Zvláště na široké původní nabídce 30 návrhů by takové pravidlo ponechalo osm chybných hran a dalo ARI 0,45652. Přínos slabšího veta potřebuje samostatný holdout.

## 3. Nezávislá kontrola členů shluku

U každé strany, která měla alespoň dvě fotky, jsme vzali jednu další fotku s nejvyšším součtem logaritmů malé osy skvrny a počtu detekovaných teček (počet zastropován na 30). Pravidlo využívá pouze obrazové údaje a členství v predikovaném shluku. U 24 z 30 návrhů tím vznikl rozšířený panel. Dvě další instance Astry bez rozhodnutí prvních hodnotitelů měly určit, zda **další snímek** přináší konkrétní vizuální rozpor. Pouze odpověď VETO zablokuje spoj. Nečitelná fotka a odpověď UNKNOWN samy o sobě spoj nezablokují. Šest dvojic singletonů tuto kontrolu přeskočí. `context` · `proposals.csv`

V samostatné diagnostice bylo 16 vet z 24 panelů, všech 16 u návrhů s chybnou původní hranou. Zbylých osm odpovědí bylo SUPPORT, šest z nich i u chybného spojení. Shoda uvnitř jedné strany může potvrdit jeden shluk, zatímco navržená hrana na druhou stranu zůstává chybná. U správné hrany 4201–4202 se třetí mlok ze smíšeného shluku do výběru nedostal. Pravidlo vybralo snímek 4204 a rozpor uvnitř původního shluku tak nemohlo odhalit. Při zapojení po hlavním ověřovači by stačila jediná doplňková kontrola. Ta prošla, takže v kaskádě nepřinesla další změnu ARI.

## API cena

Tokenové počty pocházejí z dokončených vizuálních běhů v Codexu. Převádíme je na ekvivalent krátkého standardního API požadavku v USD sazbou 8 USD za milion vstupních tokenů, 0,40 USD za milion cachovaných vstupních tokenů a 40 USD za milion výstupních tokenů včetně reasoning. Odhad představuje vizuální ověření, místní detekce a clustering běží na vlastní infrastruktuře. Skutečné účtování Codexu se může lišit podle plánu. U původního detektoru jsme posílali 10–12 panelů v požadavku, jednotlivé malé požadavky mohou mít jiný podíl režie i cache. [Oficiální ceník modelu](https://developers.openai.com/api/docs/models/gpt-6.2-astra) · `usage.csv`

| Práce | Panelů | Standard při pozorované cache | Standard bez zásahů cache při stejné tokenizaci |
|---|---:|---:|---:|
| Základní dvojice | 30 | 0,416 USD | 0,751 USD |
| Nezávislé rozšířené panely | 24 | 0,333 USD | 0,557 USD |
| Původní detektor, obě kontroly | 54 | 0,749 USD | 1,308 USD |
| Opravený detektor, obě kontroly | 10 | 0,194 USD | 0,418 USD |
| Celá označená validace | 64 | **0,943 USD** | **1,726 USD** |

Při dávkování jako v experimentu vychází průměr na 1,39 centu za základní panel a 1,39 centu za rozšířený při pozorované cache. Bez zásahů cache jsou odpovídající průměry 2,50 a 2,32 centu. Ověřovat po prvním průchodu jen skutečně potvrzené návrhy by při dnešním výsledku znamenalo 30 základních a 1 rozšířený panel. Poměrným odhadem **0,43 USD**, respektive **0,77 USD** bez cache. Jde o odhad podle průměrné ceny panelu, jednotlivá doplňková žádost se neúčtovala zvlášť. Při pěti návrzích a jednom doplňkovém panelu jde zhruba o 0,08 až 0,15 USD stejným přepočtem. Počet návrhů v ostrém provozu určí zvolený limit nebo kalibrovaný práh.

## Průchod všemi soutěžními mloky a jeho cena

Na 689 soutěžních fotografiích vybral obrazový model 3 843 dvojic shora–zprava z různých výchozích shluků. Při stejném zmrazeném prahu 0,167661 prošly jen tři. Astra dostala tři promíchané panely v jednom požadavku. Doplňkový požadavek obsahoval pouze skutečně potvrzený pár. [Výpočet kandidátů](test_load.py) · `test_review_queue.csv` · [Zdůvodnění rozhodnutí](test/answers.csv)

| Návrh | Velikost shluků | Astra k páru | Další fotky |
|---|---:|---|---|
| 5377–5385 | 3 × 5 | CONFIRM | VETO kvůli rozporu dvou dalších členů v obrysu a tečkách žluté skvrny |
| 5661–5712 | 7 × 2 | REJECT | Přeskočeno |
| 5706–5807 | 1 × 1 | UNCERTAIN | Žádná další fotka |

Kaskáda udržela výchozí obrazové řešení ve všech řádcích. První navržené sloučení by propojilo 15 dosud oddělených dvojic fotografií. U soutěžních dat chybějí štítky, správnost veta tedy neznáme. Nové soutěžní odevzdání nevzniklo. `test/outcome.json` · [Kontrola výsledného rozdělení](test_result.py)

Přepočet obou soutěžních volání na Standard API činí **0,072472 USD** s pozorovanou cache, případně **0,296216 USD** při úplně studeném vstupu a stejné délce odpovědí. Primární trojice stála v přepočtu 0,040496 / 0,152368 USD a jediný kontrolní panel 0,031976 / 0,143848 USD. Model i počet kandidátů byly stejné jako v ověřovaném postupu. Jiný počet kandidátů, tokenizace obrázků, systémový prompt nebo delší reasoning cenu změní. Čas lokálního modelu a vývoj sem nezapočítáváme. `usage.csv`

### Opakování vyhodnocení

Příkazy spouštějte z kořene workspace v prostředí projektu. Uložené odpovědi umožňují přepočet výsledků bez nových volání Astry.

```bash
python -m experiments.salamander_astra_checks.score
python -m experiments.salamander_astra_checks.rerank
python -m experiments.salamander_astra_checks.score --updated
python -m experiments.salamander_astra_checks.test_load
python -m experiments.salamander_astra_checks.test_result
```
