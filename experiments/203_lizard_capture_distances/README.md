# Může poloha odchytu odhalit chybný pár v HSU?

**Žádný řez nedoporučujeme.** U označených opakovaných odchytů chybí GPS ve všech 1 458 původních fotografiích. U soutěžní hrany 15411–15455 je vzdálenost nejvyšší, **256,95 m za 427,99 dne**. Jiná hrana 15320–15384 dosahuje **225,47 m za 426,36 dne** a má silnou shodu skutečné kresby potvrzenou oběma detektory. Ani na nejvzdálenější hraně se nepodařilo doložit rozporné břišní znaky při dvou spolehlivých nezávislých zarovnáních. Lokální kandidát nevznikl. `hsu_capture_pairs.csv` · `texas_visual_references.csv`

## Co je v originálech

Ověřili jsme všech 274 soutěžních JPEG přímo v dodaných datech. Z veřejného archivu BalearicLizard v4 jsme pro každý označený odchyt přečetli původní JPEG až k začátku obrazových dat. Zdrojovou cestu, datum a identitu jsme spojili s autentickým katalogem 4 619 souborů (CRC32 `2a0f0019`). Tabulka 1 458 různých hlaviček obsahuje otisk načtené hlavičky, archivní CRC celého JPEG a přístrojová pole. Ve smíšeném panelu 176 se některé fotografie používají znovu. `panel_captures.csv` · `balearic_headers.csv` · `texas_headers.csv`

- **BalearicLizard.** Ve zdrojovém CSV jsou pouze datum, cesta, identita a jméno souboru. Z 1 458 originálů 913 různých označených zvířat má 1 457 EXIF, 1 423 čas expozice, žádný souřadnice. Ani v 601 blocích XMP jsme nenašli souřadnice, žádný JPEG neměl blok IPTC. U 23 fotografií uvádí katalog 27. července 2023, zatímco Canon PowerShot G10 zaznamenal 27. září 2023. Zdrojové údaje ponecháváme v původním znění. Autoři popisují jedinou studijní lokalitu s 26 georeferencovanými pastmi a samostatné fotografování zvířete na stativu. V katalogu není klíč pasti konkrétního odchytu. Oddělit lokality nebo naučit pohyb z těchto identit se proto nepodařilo. `camera_coverage.csv` · [Metodika autorů a způsob fotografování](https://www.nature.com/articles/s41597-026-07411-z) · [Původní publikovaná data](https://www.kaggle.com/datasets/roberalcaraz/baleariclizard)
- **TexasHornedLizards.** Platné EXIF souřadnice má 181/274 fotek, dalších šest obsahuje dvojici nul a 87 žádnou polohu. Všech 181 má čas expozice, 42 i jeho pásmo. GPS datum a čas se vyskytuje pouze u jedné fotky s nulovou polohou. Žádný ze soutěžních IPTC záznamů nemá pole lokality. Všechny platné souřadnice používají setiny obloukové sekundy. Odhad horizontální chyby z přístroje je k dispozici u 138 z nich, medián 5,00 m a rozsah 3,54–89,54 m. Přístrojovou polohu nelze automaticky ztotožnit s bodem samotného odchytu. `camera_coverage.csv`
- **Opakování polohy.** Ze 181 platných pozic je 180 různých. Jedinou přesně stejnou souřadnici mají 15268 a 15389 po 11 sekundách, obě bez údaje o modelu telefonu. Současně jde o velmi silný obrazový pár. Do jednoho metru je sedm dvojic, čtyři s odstupem přes den. To umožňuje zkontrolovat opakované či zaokrouhlené záznamy. Vzácné přesné kopie ani blízkost samy nedokládají místo opětovného odchytu. `exact_repeats.csv` · `nearby_repeats.csv`

## Co lze změřit uvnitř soutěže

HSU má **94 přímých hran a šest dalších vztahů propojených přes třetí fotografie**. Oba konce mají GPS u 39 přímých a pěti odvozených vztahů. U 30 ze všech 44 uvádějí oba přístroje horizontální chybu. Všechny dostupné vzdálenosti souhlasí s původním 47 do 0,000001 m. Tehdejší přidání páru 15283–15422 ve vzdálenosti 10,5 m snížilo veřejné skóre o 0,00227. V současném pokusu měříme důsledky rušení stávajících vazeb. [Původní experiment 47](../lizard_gps/README.md) · `coverage.csv`

U 23 přímých hran vyšla silná shoda břišního pigmentu podle **obou** detektorů. Z nich má 14 dvojic GPS, pocházejí z 12 různých shluků HSU. Obě chyby polohy uvádí deset dvojic z osmi shluků. Při porovnání 15411–15455 zůstalo po omezení na podobný časový odstup jen pět měřitelných referencí z pěti shluků. Po odečtu hlášených nejistot činí vzdálenost sporné dvojice 247,51 m. Maximum referencí po přičtení obou jejich chyb bylo 235,28 m. Rozdíl 12,23 m je popis tohoto malého vzorku. Při vynechání vždy celého kontrolovaného shluku společnou geografickou podmínku překročil také silný obrazový pár **15320–15384**, jehož registrované pigmentové kosiny činily 0,587 a 0,614. Přímý pohyb zvířete ani jeho mez ze dvou snímků neznáme. `hsu_capture_pairs.csv`

U dvojice 15411–15455 původní pravidlo 180 přiřadilo geometrii skóre 0,6074 a textuře 0,9276. Při nové kontrole dospěl k použitelné registraci pouze ALIKED. Na 467 obrazových místech se podařilo porovnat 2 955 kontrastů. V dopředném a zpětném směru byly obě shody pořadí jasů kladné (0,014 a 0,121, uvedeno od slabšího směru). Výhoda oproti posunutému obrazu měla v jednom směru hodnotu −0,100 a ve druhém +0,010. SIFT nalezl šest vnitřních shod soustředěných na 0,17 % obrazu a novou registraci nedokázal potvrdit. Slabá podpora spojení tedy nepřinesla přímý důkaz odlišné kresby. `independent_registrations.csv` · [Dřívější obrazové pravidlo 180](../180_lizard_hsu_bridges/README.md)

## Dopad na skutečné odchyty

Na prvních pěti plně označených panelech je dohromady 480 skutečných opakovaných dvojic. Ani jedna nemá GPS na obou koncích. Podmínka „místo i obraz“ nezasáhla žádnou ze tří známých chyb HSU na nezávislých panelech. Při abstenci je přírůstek ARI přesně nula a neztratí se žádný pravý pár. Její přesnost při aktivním řezu z těchto dat nelze odhadnout. Rozdělení podle identit proto nepřináší zeměpisnou kalibraci. `coverage.csv` · `evaluation.csv`

Tabulka navíc ukazuje výsledek samotné obrazové kontroly, která rozpojí přímou hranu, pokud mají SIFT i ALIKED srovnatelnou registraci a při měření textury ve všech čtyřech směrech vyšel nejméně jeden kontrolní posun lépe než základní zarovnání. Tato zdánlivá neshoda vzniká i mezi skutečnými odchyty téže ještěrky.

| Panel | Označené fotky | Výchozí ARI | Skutečné chyby HSU | ΔARI místo + obraz | Obrazový posun, opravené / ztracené pravé páry | ΔARI obrazového posunu |
|---|---:|---:|---:|---:|---:|---:|
| 90 kalibrace | 274 | 0,18829 | 0 | 0 | 0 / 3 | −0,05267 |
| 90 holdout | 274 | 0,23586 | 1 | 0 | 1 / 5 | −0,08235 |
| 130 A | 274 | 0,23807 | 0 | 0 | 0 / 5 | −0,08455 |
| 130 B | 274 | 0,34425 | 0 | 0 | 0 / 8 | −0,12247 |
| 176 přirozený | 274 | 0,28012 | 2 | 0 | 2 / 6 | −0,09183 |
| 176 smíšený | 142 z 274 | 0,28375 | 0 mezi označenými | 0 | 0 / 8 | −0,13116 |
| 176 rezerva | 88 | 0,13598 | 0 podle zapsaných kódů | 0 | 0 / 6 | −0,04104 |

Přísnější obrazová kontrola vyžadovala zápornou shodu skutečných kontrastů ve všech čtyřech směrech a současně slabá skóre obou dřívějších modelů. V soutěži ponechala všech 100 vztahů. Na rezervě 176 rozdělila dvě fotky se shodným kódem C56BIS. S tímto kódem je spojena nejistota popsaná v 176. Smíšený panel 176 opakuje 142 stejných označených fotek jako jeho přirozená verze a obsahuje 132 neoznačených soutěžních ropušníků. `changes.csv` · `single_edge_ari.csv` · [Omezení anotace rezervy 176](../176_lizard_unused_recaptures/README.md)

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=/workspace:/workspace/models/lightglue_dependencies
python experiments/203_lizard_capture_distances/exif_audit.py
python experiments/203_lizard_capture_distances/visual.py
python experiments/203_lizard_capture_distances/registrations.py
python experiments/203_lizard_capture_distances/evaluate.py
```

[Protokol s rozlišením předem stanovené otázky a průzkumných kontrol](protokol.md) · `visual_reproduction.csv`
