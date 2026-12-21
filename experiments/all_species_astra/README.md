# 55 – Astra jako kontrola obrazových návrhů u všech čtyř druhů

Na lokálních přirozených návrzích se povolením nejistých párů zachoval zisk rysího MiewID i želvího HardNetu. U mloků se vyplatilo veto primárního páru v samostatném diagnostickém vzorku. Veto podle další fotky na mločím holdoutu snížilo ARI. U ještěrů se vizuální verdikt rozchází s historickým veřejným výsledkem u jediného nově navrženého spoje. `metrics.csv` · `graded.csv` · `all_answers.csv`

## Co přesně hodnotíme

Zdrojem jsou pravidla a seřazené návrhy existující před pokusem. U rysů jde o tři holdoutové a všech 18 soutěžních sloučení z kalibrovaného kosinu MiewID nad rysím HardNetem. Tato experimentální větev kdysi snížila veřejné skóre 0,60948 → 0,59733. U želv bereme obě sloučení druhého průchodu HardNetu na každé sadě, na testu už jsou součástí obrazového řešení za 0,60948. Vybíráme nejsilnější přímý pár mezi původními shluky. U mloků bereme tři kalibrované návrhy z opraveného detektoru na každé sadě a jejich uložená zaslepená hodnocení z experimentu 54. Všechny výchozí shluky jsou z obrazových větví bez mločího exploitu. U ještěrů zkontrolujeme jediné nové sloučení z experimentu 47 i stávající sporná místa grafu. [Rysi](../lynx_pair_verifier/README.md) · [Želvy](../post40/README.md) · [Mloci](../salamander_astra_checks/README.md) · [Ještěři](../lizard_gps/README.md)

Primární ověřovač GPT-6.2 Astra (high) dostává anonymní snímky A a B. Při CONFIRM a UNCERTAIN návrh ponechá, při REJECT jej vyřadí. Druhé pravidlo navíc posílá každý ponechaný pár, pro nějž existuje další člen shluku, nezávislé instanci. Ta může navrhnout VETO jen pro rozpor zahrnující další fotku. UNKNOWN a SUPPORT ponechají lokální rozhodnutí. U rysů, želv a ještěrů z dalších fotek preferujeme stejný pohled jako u protějšího konce hrany a větší krátkou stranu výřezu. U mloků přebíráme výběr podle čitelnosti skvrny z experimentu 54. Obě instance dostávají jen očíslované panely a zadání bez štítků, ID, skóre a dřívějších verdiktů. Rysi, želvy a ještěři mají výřez zvířete, nové mločí kontroly tělo a detail hlavy. [Zadání](prompts.json) · [Výběr a tvorba panelů](prepare.py) · `queue.csv`

## ARI na označených datech

| Druh, vždy 384 fotek | Výchozí shluky | Lokální návrhy | Po vyřazení REJECT | Navíc veto další fotkou |
|---|---:|---:|---:|---:|
| Rys | 0,37264 | 0,41685 | 0,41685 | 0,41685 |
| Mlok | 0,46382 | 0,47353 | 0,47353 | 0,47127 |
| Želva | 0,70225 | 0,75985 | 0,75985 | 0,75985 |

Všech osm primárních hran na těchto třech holdoutech bylo správných. Čisté sloučení u rysů přidalo 543 správných vztahů, u želv 233. Oba filtry je zachovaly. U mloků lokální model přidal 10 správných a 17 chybných vztahů, protože některé původní shluky už byly smíšené. Po vetu z další fotky přibylo 7 správných a 11 chybných vztahů. Na všech třech druzích jsou přírůstky ARI proti výchozím shlukům dány lokálním modelem. Mločí přirozené návrhy používají dříve hodnocený holdout. Pro ještěry jsou v metadatech pouze soutěžní fotky bez identity.

## Dalších 24 označených dvojic pro kontrolu chování

Pro každý druh s dostupnou pravdou jsme připravili čtyři správné a čtyři chybné dvojice, bez opakování identity mezi případy daného druhu a bez překryvu s identitami konců osmi přirozených holdoutových návrhů. V každé třídě jsme vzali nejvýše postavený dostupný pár s dosud nepoužitými jedinci. Rysí dvojice jsou z mezishlukových kandidátů holdoutu podle kosinu, želví podle párové regrese, mločí z identit kalibrační sady podle vážených bodových shod. Štítky určují složení kontrolní sady. Agenti viděli její panely promíchané s přirozenými holdoutovými návrhy. Poměr tříd v této sadě nelze použít k odhadu výskytu chybných spojů v soutěži. `controls.csv`

| Druh | Veta u 4 chybných | Veta u 4 správných | Co udělala Astra u zbývajících chybných |
|---|---:|---:|---|
| Rys | 1 | 0 | Třikrát nejistá |
| Mlok | 4 | 0 | Všechny čtyři označila REJECT |
| Želva | 0 | 0 | Třikrát nejistá, jednou výslovně potvrdila dva různé jedince |

## Soutěžní fronty a citlivost výsledku

Všechny čtyři sady dohromady obsahují 2 409 fotek. Kontrola páru společně s další fotkou zachovává u rysů 16/18, u mloků 1/3, u želv 2/2 a u ještěrů 1/1. Jde o poměr ponechaných návrhů. Správné soutěžní identity neznáme. Pro audit jsme nevytvářeli odevzdání na Kaggle.

- **Rysi.** Pár 1330–3565 představuje 1 771 nepřímých vztahů, 1213–2811 dalších 78. Oba by druhý stupeň vyřadil. Z 7 253 nových vztahů zbude 5 404. Největší spoj 707–3021 (4 185 vztahů) prošel. Přínos nebo újmu jednotlivého veta nelze z veřejného výsledku celé starší větve odvodit.
- **Mloci.** Mírnější pravidlo oproti povinnému potvrzení z experimentu 54 ponechá i nejistý pár singletonů 5706–5807. Původně navrhovaných 30 nových vztahů se při samotném REJECT sníží na 16, po kontrole další fotkou na jediný.
- **Želvy.** Obě spojení druhého HardNetu projdou, včetně hůře čitelného páru. Výsledné želví shluky jsou stejné jako u druhého průchodu bez Astry.
- **Ještěři.** Astra potvrdila 15283–15422. Historické odevzdání s přidáním tohoto jediného páru přitom zhoršilo veřejné skóre 0,76675 → 0,76448. Samostatně jsme rekonstruovali původní HSU graf z 94 přímých hran a ověřili členství všech 213 shluků. Astra dostala všech 30 mostů, tedy hran, jejichž samostatné odebrání změní shluk. Potvrdila 28, u jednoho si nebyla jistá a odmítla 15411–15455. To by rozdělilo jednu dvojici a zvýšilo počet shluků na 214. Tato hrana měla 53 shod ALIKED a 25 SIFT a neprošla dřívější geometrickou kontrolou kresby. Výsledek nepovažujeme za ověřenou opravu. `bridges.csv` · [Rekonstrukce grafu](bridges.py)


## Opakovatelnost rozhodnutí

Dvě nové instance dostaly stejné anonymní panely v novém pořadí bez prvního verdiktu. Vybrali jsme cíleně oba rysí zákazy a největší rysí sloučení, u ještěrů jediný zákaz, nejistý most, jeden potvrzený most a pár z experimentu 47. **Ani jedno ze dvou rysích vet se nezopakovalo.** Případ 1330–3565 se změnil z VETO na SUPPORT, 1213–2811 z VETO na UNKNOWN. Největší rysí spoj dostal opět SUPPORT. U všech čtyř ještěřích párů se první verdikt zopakoval, včetně potvrzení spoje, který dříve poškodil veřejné skóre. Výběr sedmi panelů byl cílený, podíl shody na nich není odhadem opakovatelnosti v celé frontě. První běh určuje všechny výše uvedené metriky. `repeat.csv`

## Cena a reprodukce

Standardní krátkokontextové sazby GPT-6.2 Astra za milion tokenů jsou 8 USD za vstup, 0,40 USD za vstup z cache a 40 USD za výstup včetně reasoning. Tabulka přepočítává skutečné tokenové čítače Codexu na cenu API. Druhý sloupec v USD zachovává počet tokenů a přepočítává každý vstup jako necachovaný. Cena nezahrnuje lokální extrakci. [Oficiální ceny](https://developers.openai.com/api/docs/models/gpt-6.2-astra) · `usage.csv` · `calls.csv`

| Vizuální kontroly | Panely | USD při pozorované cache | USD za stejný běh bez cache |
|---|---:|---:|---:|
| Soutěžní návrhy rysů, želv a ještěrů | 36 | 0,393 | 0,934 |
| Soutěžní mloci z exp. 54 | 4 | 0,072 | 0,296 |
| **Jednorázový průchod nových návrhů u všech druhů** | **40** | **0,466** | **1,230** |
| Samostatný audit mostů současného ještěřího grafu navíc | 33 | 0,311 | 0,758 |
| Nové označené kontroly a nové holdoutové panely | 33 | 0,331 | 0,760 |
| Nezávislá opakování sedmi panelů | 7 | 0,146 | 0,370 |

Veškerých 109 nových panelů tohoto experimentu odpovídá 1,18 USD s pozorovanou cache, případně 2,82 USD bez cache. Čtyři dříve zpracované soutěžní panely mloků se v této částce podruhé neúčtují. Samotný provoz na soutěžních návrzích včetně zvláštní kontroly ještěřích mostů by vyšel na přibližně 0,78 USD s cache či 1,99 USD bez cache.

Z kořene workspace lze obnovit výběr, panely a metriky ze zmrazených odpovědí následujícími příkazy.

```bash
python -m experiments.all_species_astra.prepare
python -m experiments.all_species_astra.bridges
python -m experiments.all_species_astra.score
```
