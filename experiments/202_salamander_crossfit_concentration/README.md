# Kolik snímků jednoho mloka připouštějí nové obrazové regrese?

**Bez adaptérů z pokusu 151 a bez klasifikátoru 158 vyšly pro skupinu 52 podmíněné stropy 10, 7 a 8 snímků jednoho zvířete.** Každý pochází z jiné rotace učení a kalibrace podle identity. Vyžadujeme, aby v každé trojici fotografií téhož mloka alespoň jedna dvojice měla dostatečně podobný obraz. Tuto podmínku na skutečně vynechaných zvířatech porušily **3 identity z 69**. Každá měla jednu nevyhovující trojici. Původní strop sedm s nulou porušení, který pokus 200 našel na jedné sadě 23 zvířat, se tedy nepřenesl na všechny identity. Přitom stejně naučené skóre z celého a maskovaného těla bez pigmentu a pórů dovolilo jednomu mlokovi 43–50 fotografií. `summary.csv` · `failed_identities.csv` · [Původní pokus 200](../200_salamander_identity_concentration/README.md)

| Obrazové skóre | Nevyhovující zvířata / 69 | Nevyhovující trojice / 358 | Stropy v rotacích 0, 1, 2 | Strop, když stačí podpora jednou ze tří regresí |
|---|---:|---:|---|---:|
| Celé a maskované tělo | 2 | 4 | 49, 43, 50 | 50 |
| Tělo a hřbetní pigment | 3 | 4 | 11, 8, 11 | 13 |
| Tělo, pigment a obě žlázy | 3 | 3 | 10, 7, 8 | 10 |

Přidání žláz zvýšilo průměrnou přesnost řazení párů (AP) na držených identitách ve všech třech rotacích, z 0,798 na 0,824, z 0,718 na 0,733 a z 0,706 na 0,785. Pokus 201 zjistil u dodaného samotného maskovaného MiewID strop 47 a u MegaDescriptoru 51. Přímé měření pigmentu tak nese většinu rozdílu mezi tělem a plnou regresí, žlázy jej v těchto třech trénincích dále zmenšily. Všechny primární celočíselné výpočty dosáhly shody mezi prokázanou horní mezí a konkrétním přípustným výběrem soutěžních fotografií. `pair_retrieval.csv` · `limits.csv` · [Kontrola samotnými zmrazenými modely 201](../201_salamander_frozen_concentration/README.md)

## Přenos mezi skutečnými dny

Při samostatné kalibraci pouze na trojicích se třemi známými různými dny vyšla primární regrese na **3 porušení mezi 29 zvířaty**, celkem ve 4 ze 159 trojic. Podmíněné soutěžní stropy se zvýšily na 11, 11 a 12. Do přípustné skupiny smějí patřit fotky téhož dne, i když se obrazově špatně shodují. Při výpočtu nelze přenést požadavek změřený mezi třemi různými dny beze změny také na tři fotografie z jednoho odchytu. U téhož soutěžního jedince může díky tomu zůstat více fotek z jediného dne.

| Obrazové skóre mezi třemi dny | Nevyhovující zvířata / 29 | Nevyhovující trojice / 159 | Stropy rotací 0, 1, 2 | Stačí libovolná rotace |
|---|---:|---:|---|---:|
| Celé a maskované tělo | 3 | 15 | 40, 29, 50 | 50 |
| Tělo a hřbetní pigment | 3 | 4 | 12, 11, 14 | 14 |
| Tělo, pigment a obě žlázy | 3 | 4 | 11, 11, 12 | 12 |

U primární regrese se na libovolných fotkách porušení týkala mloků 5, 99 a 160. Na fotkách ze tří různých dní šlo o mloky 134, 160 a 357. U mloka 134 selhaly dvě trojice. Nejdelší skutečná série má osm fotek v osmi dnech. Na zvířata s dalšími desítkami odchytů je tedy výsledek nutné extrapolovat. `triplets.csv.gz` · `threshold_witnesses.csv`

## Jak byly oddělené fotografie a modely

Pokus využil všech 784 známých hřbetních fotografií 498 mloků a pouze 52 soutěžních fotek z ověřeného odevzdání 59720272. Všechny snímky zvířete patří do stejné části. Každá obsahuje 166 identit, 23 zvířat s trojicí a 9 či 10 zvířat s nejméně třemi různými dny. Při rotaci 0 se model učí na části 0, práh nastaví na části 1 a výsledek změří na části 2. V dalších rotacích se role cyklicky vymění. Kalibrační ani odložené fotografie neurčují škálování, koeficienty nebo fallback modelu. Po sečtení odložených rotací se každý z hodnocených mloků objeví přesně jednou. `identity_folds.csv` · `coverage.csv`

V každé rotaci má logistická regrese pevné C = 0,3 a používá všechny párové kombinace z učicí části. Mezi prediktory jsou kosiny zmrazených `whole` a `body` vektorů, přímo měřené počty potvrzených pigmentových bodů, hustota a kontrast proužku, pevná a pružná registrace hřbetu, obrazové porovnání čtyř zón a skóre pórů a textury obou žláz. Při nedostatečném zobrazení jedné ze žláz se použije regrese tělo + pigment ze stejné učicí části. Dodané předtrénované váhy pro celé a maskované tělo jsme zmrazili. Z archivu 158 čteme pouze surové místní porovnání žláz. Datum, známá identita, název či pořadí souboru mezi vstupy regrese nejsou. `weights.csv` · [Předem zapsaný protokol](protokol.md)

## Společná podpora více regresí

V rámci **jedné** rotace jsme také porovnali regrese s pigmentem bez žláz a s nimi. Pokud dvojici stačilo přijmout buď jednou, nebo druhou z nich, skutečně odložené ověření mělo jediné porušené zvíře z 69 a jedinou nevyhovující trojici. Stropy jednotlivých rotací byly 13, 8 a 13. Nutná shoda obou regresí vedla na pět porušených identit a šest nevyhovujících trojic, při stropech 8, 7 a 8. U trojic jen z různých dnů odpovídají tyto dvě podmínky dvěma, respektive čtyřem porušeným identitám z 29. `paired_limits.csv` · `paired_held.csv`

Při kombinaci **napříč** všemi třemi rotacemi znamená podpora libovolnou regresí u plné větve strop 10, souhlas všech regresí strop 6. Na týchž 69 zvířatech nemá tento třímodelový soubor plně nezávislé hodnocení, protože v každé rotaci připadá učení jiné třetině. O četnosti selhání vypovídají jednotlivá skutečně vynechaná hodnocení uvedená v tabulkách. Výsledek poskytuje obrazový předpoklad pro citlivost řezu 197, samostatné soutěžní odevzdání nevytváří. `competition_scores.npz` · [Studie velkého řezu 197](../197_salamander_anchored_large_groups/README.md)

## Může mít jedno známé zvíře čtyři vzájemně slabé fotografie?

**Žádný z 69 skutečně vynechaných mloků neměl čtveřici, v níž by všech šest párů zůstalo pod jeho kalibračním prahem.** U každé identity jsme z přesných původních skóre odložených fotografií sestavili graf slabých párů a našli jeho největší kliku. Mezi všemi fotkami měla 38 zvířat maximum jednu fotku, 28 maximum dvě a tři zvířata maximum tři. Při omezení na vzájemně různé známé dny mělo maximum jednu fotku 14 zvířat, dvě fotky 12 zvířat a tři fotky tři zvířata. Je to následná kontrola téže vyhodnocené populace. Nejdelší známá série má osm fotografií, nejistota přenosu do mnohem větší skryté identity přetrvává. `largest_weak_held.csv`

Když dovolíme i třetí vzájemně slabou fotografii a zakážeme teprve čtvrtou, původní kalibrační prahy zůstávají pevné. Na soutěži tím stropy jednotlivých rotací vzrostou na **13, 9 a 12**. Při podpoře kteroukoli ze tří regresí je strop **15**. Samostatná podmínka pro různé dny připouští 14, 14 a 16 fotek a při podpoře libovolnou regresí **16**. U všech deseti dopočítaných mezí řešič našel přípustnou množinu právě její prokázané maximální velikosti. `allow_three_test.csv`

## Kolik skutečných vztahů by mohla rozpojit soutěžní varianta?

Pro samotných 52 soutěžních fotografií jsme zopakovali výpočet 200 s novými regresními modely. Podporu páru může doložit kterákoli ze tří rotací. Všechny přípustné sestavy jedné identity zachovávají přímou shodu dvou snímků a oddělují dvě různé pojmenované kotvy. Horní meze vycházejí z lineární relaxace celé populace a připouštějí více opakovaných zvířat. Počet skutečných ztrát uvnitř dosud neoznačené soutěžní skupiny zůstává neznámý. `risk_bounds.csv`

| Povolené vzájemně slabé snímky jednoho mloka | Datum při měření slabé shody | Nejvýše pravých párů ve skupině | Nejvýše přerušených pravých párů z 1 289 |
|---|---|---:|---:|
| 2 | Libovolné | 130 | 121 |
| 3 | Libovolné | 211 | 200 |
| 2 | Musí jít o různé dny | 142 | 130 |
| 3 | Musí jít o různé dny | 224 | 210 |

Ve třech označených kontextech při skutečném počtu predikovaných párů mimo skupinu po 107 i 146, přenesené přesnosti a nulových skutečných vazbách přes hranici skupiny vyšla dolní mez změny celkového skóre při přísnější podmínce od +0,00072 do +0,02035. Při povolení tří slabých snímků libovolného data byla mezi −0,01821 a +0,00414. Vyčíslení tedy připouští pokles. Široký řez 149 zůstává jediným pokusem pro tuto skupinu vzhledem k rozporu přímých referencí, nízké koncentraci obrazových shod a správně odděleným známým párům v přirozeně vzniklých směsích. Na silně dominantním skutečném zvířeti byl méně úspěšný než menší řez. `risk_contexts.csv` · [Přímá zkouška dominantního jedince](../197_salamander_anchored_large_groups/README.md)

## Reprodukce

První příkaz vytváří rozdělení, učí z původních obrazových vstupů a ukládá přesné skóre odložených i soutěžních párů. Další dva příkazy z těchto matic počítají společné kontroly a následnou citlivost. Opakování všech tří učicích rotací dalo na soutěžních párech nulový rozdíl skóre a totožné tabulky vah, mezí a hlavního souhrnu. Účet Kaggle žádný krok nepotřebuje.

```bash
export PYTHONPATH="$PWD:$PWD/models/lightglue_dependencies"
export OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3 OMP_NUM_THREADS=2
study=experiments/202_salamander_crossfit_concentration
/opt/venv/bin/python "$study/study.py"
/opt/venv/bin/python "$study/paired_modes.py"
/opt/venv/bin/python "$study/weak_held.py"
/opt/venv/bin/python "$study/risk_transfer.py"
```
