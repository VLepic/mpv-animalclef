# 198 · Která fyzická kotva patří ke zbytku skupiny 52?

**Snímek 5568 jedince 233 má silnější obrazovou podporu. U snímku 5445 jedince 105 ale zbývá dost podobností, aby kalibrované pravidlo odmítlo jeho oddělení.** Ve skupině 52 zůstává po 107 i 146 přesně nula změn. Nucené oddělení samotného 5445 by přerušilo 51 vztahů, nucené oddělení obou doložených kotev zvlášť 101. Pro žádný z těchto zásahů jsme nevytvořili soutěžní CSV. `decision.json` · `support.csv.gz`

| Kotva | Nejsilnější snímek ve zbytku | Skóre | Záporné kalibrační příklady se stejně silnou či silnější shodou |
|---|---:|---:|---:|
| 5445, jedinec 105 | 5973 | 3,031 | 14,24 % |
| 5568, jedinec 233 | 5594 | 5,248 | 0,32 % |

Pro 50 možných dalších členů byla předem určeným postupem z 1 264 kalibračních epizod odvozena slabá hranice 2,275 a silná 3,438. Nejsilnější shoda 5568–5594 je ze stejného dne a má 78 lokálních shod skvrn. Druhá, 5568–5569, je z odlišného dne a má 67 lokálních shod. Ani jedna nedosáhla kalibrované hranice 7,069 pro přidání fyzicky doloženého opakování. Tento přísnější práh na ostatních označených jedincích přijal 30/30 správných přímých párů. Obě jména 105 a 233 byla z této kalibrace vyňata. `test_neighbours.csv`

Starší řez 153 podle skutečného seznamu 100 přerušených dvojic izoloval 5445 a 5890. Fyzicky musí zůstat spolu pouze ověřená opakování. U 5445–5890 jsme našli 26 lokálních shod a až čtvrtou nejlepší souhrnnou obrazovou podobnost. Současný přístup tedy souhlasí s pořadím opory obou kotev, ale snímek 5890 k jedinci 105 nepřiřazuje. Pro zbytek skupiny zachovává společné přiřazení při každé porovnávané volbě. `../153_salamander_anchored_cut/removed_pairs.csv.gz` · [Návrh 198](protokol.md)

## Co bylo možné ověřit na přirozených skupinách

Použili jsme celé panely 187, 24 původních označených panelů 150, šest panelů 195 a 32 nově vytvořených panelů 197. S celou galerií mimo posuzovaný panel přineslo pravidlo na zcela označených skupinách velikosti 3–5 zvýšení celopanelového ARI v 15 z 25 výskytů a na skupinách 6–11 v pěti z devíti výskytů. V žádném z nich ARI nekleslo. Při započtení pouze odlišných složení bylo změněno 12 menších a pět větších skupin. Výsledky při použití všech referencí mimo samotnou skupinu byly stejné. Přes všechny dostupné změny s oběma označenými konci v těchto dvou režimech bylo správných 83 z 83 odlišných přerušených vztahů. Ve dvou doplňkových otevřených galeriích mělo toto pravidlo 18/18 a 21/21 správných odlišných vztahů. Pro skupinu alespoň 12 zcela označených fotografií nevznikl přirozený částečně ukotvený rozpor dvou jmen. Přenos malých úspěchů na 52 snímků proto nelze místně doložit. `natural_summary.csv` · `reviewed_pairs.csv` · `evaluation.csv`

## Zátěž s doloženou většinou a riziko řezu

Ve stresu jsme použili skutečné různé fotografie s doloženými vnějšími referencemi obou kotev. Všechna jména řešené skupiny náležela do jednoho z pěti celých odložených oddílů identit. Skupina byla cíleně sestavena, poté vložena mezi ostatní snímky v označeném panelu o 689 fotografiích. U 42 případů, kde měla jedna kotva skutečnou většinu, stouplo přesné celopanelové ARI 33krát a devětkrát se nezměnilo. Průměrná změna byla +0,00264 bez poškození správného vztahu. Šlo o 14 různých většinových kotev a opakovaná losování. Po vyloučení všech epizod obsahujících jedno jméno v libovolné z obou kotev se průměr pohyboval od +0,00228 do +0,00287. V 63 epizodách o 52 skutečných snímcích s opakováním kotvy stouplo ARI 45krát, ostatní remizovaly. Přitom padlo i 11 jednotlivých správných vztahů napříč losováními. Místní data mají nejvýše osm skutečných hřbetních fotografií jednoho zvířete. `stress_summary.csv` · `stress_leave_name_out.csv`

Pro skutečnou většinu ve skupině 52 jsme proto navíc spočítali **hypotetické** přesné ARI, při dvou různých označených souborech o 637 okolních fotografiích. Pokud by 5445 byl jediným snímkem jedince 105, oddělení by po 146 v těchto souborech znamenalo +0,00394 až +0,00490 druhového ARI. Pokud by 105 měl ve skupině osm členů, vyšlo −0,00070 až −0,00011. Při skutečné většině 27 snímků by vyšlo přibližně −0,00977. V těchto třech příkladech jsou zbývající fotografie ostatních jedinců jedinečné a 5890 nemá vynucenou vazbu k 105. Jde o citlivost vůči neznámému složení, nikoli odhad soukromého skóre. V úplné tabulce je také hypotéza 5890 jako další fotografie 105, obě možná dominantní jména, dominantní třetí jedinec a řez 153. `counterfactual.csv.gz`

## Reprodukce

Samotné obrazové skóre používá pevné váhy pro tři měření a anonymní obousměrné pořadí podobnosti na 1 175 hřbetních snímcích. Dostupná pojmenování se používají při kalibraci hranic, výběru fyzických kotev a hodnocení. Všechny známé identity řešené skupiny jsou z kalibrace vyloučené, a to i v referenčním režimu mimo skupinu. V souborech s testovými rozklady ukládáme diagnostické varianty i pro menší konflikty. O kandidátovi pro zadanou skupinu rozhodují pouze její přerušené vztahy. [Měření a kalibrace](source.py) · [Přirozené panely a stres](evaluate.py) · [Kontrola ARI a historického řezu](audit.py)

```bash
export PYTHONPATH=/workspace OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python experiments/198_salamander_anchored_peel/evaluate.py natural
python experiments/198_salamander_anchored_peel/evaluate.py stress
python experiments/198_salamander_anchored_peel/audit.py
```
