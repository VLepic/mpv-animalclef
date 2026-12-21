# Dokážou hlavové štítky spojit další želvy z různých dnů?

**Po metodě 75 i po jejím rozšíření 172 přidala kontrola štítků nula soutěžních vztahů.** Na sedmi plně označených panelech našla mezi různými dny 175 různých dvojic fotek se shodou těla i štítků. Z nich 174 mělo správnou identitu a připadalo na 35 želv. Už 75 spojil 173 těchto správných dvojic. Zbývající správná dvojice patřila stejné želvě ve dvou velkých skupinách po 35 a 21 snímcích, které sdílely tři dny focení. Při sloučení by se jednou lokální shodou potvrdilo 735 vztahů. Tyto skupiny překročily velikost i časové omezení experimentu. `held_scute_pairs.csv` · [Pravidla před vyhodnocením](protokol.md)

## Ověření na celé populaci

Každý panel v tabulce obsahuje 500 snímků. Ve směsích počítáme ARI na 250 označených fotografiích po sestavení skupin ze všech 500. Sloupec „možné pravé páry“ počítá označené různé dny ve dvou různých základních skupinách s disjunktními dny a nejvýše 24 vztahy mezi skupinami. Po 75 i 172 jsou tyto počty stejné. Poslední sloupec uvádí přímé shody fotek při rozšířeném hledání bez tělového omezení před vyžádáním důkazu pro každého člena. Uvádí počet správných ze známých a případně počet neoznačených. Obě pravidla se štítky dosáhla na každém označeném panelu přesně ARI příslušného základu. `evaluation.csv` · `coverage.csv` · `wider_coverage.csv`

| Panel | Známé fotky | ARI 75 | ARI 172 | Možné pravé páry | Přímé shody po rozšíření |
|---|---:|---:|---:|---:|---:|
| 2019–2020 | 500 | 0,74537 | 0,78175 | 117 | 0/0 |
| 2021–2022 | 500 | 0,76745 | 0,78837 | 59 | 0/0 |
| Řídký | 500 | 0,79172 | 0,79773 | 45 | 0/2 |
| Odchyty | 500 | 0,89187 | 0,89221 | 16 | 0/1 |
| Plný | 500 | 0,87668 | 0,87976 | 22 | 0/0 |
| A | 500 | 0,81883 | 0,82596 | 41 | 0/1 |
| B | 500 | 0,67998 | 0,68030 | 121 | 0/0 |
| A se soutěžními fotkami | 250 | 0,80366 | 0,80544 | 34 | 0/0 + 2 neznámé |
| B se soutěžními fotkami | 250 | 0,87582 | 0,87582 | 7 | 0/1 + 2 neznámé |
| Soutěž | 0 | – | – | – | 6 neznámých |

Pro párovou regresi bylo vyhrazeno 451 snímků 67 želv. Základem byla standardizovaná logistická regrese s C = 0,3. Tělová kontrola používala podobnosti a odstupy obou tělových modelů od pátého souseda. Druhá větev přidala počet a rozložení bodových shod, třetí měření dalších plošek. Po mezi-denním předvýběru do učení skutečně vstoupilo 310 dvojic 168 fotek, včetně 168 pozitivních dvojic šesti různých zvířat. Kalibrační populace měla samostatných 229 fotek 41 želv. Mezi zbývajícími způsobilými skupinami zde existovalo jen 13 správných obrazových vztahů jediné želvy. Požadavek na tři kalibrační identity tedy nemohl uspět pro žádné pravidlo. Také při pevném prahu 0,5 zůstala geometrická kontrola i kontrola štítků prázdná. Kontrola samotným tělem při tomto prahu přidala ve směsi B dva správné vztahy jedné želvy, +0,00089 druhového ARI, v soutěži nula. Označené vyhodnocovací želvy se nekryjí s učením párové regrese, kalibrací ani historickou galerií hlavového adaptéru. A a B mají navzájem různé identity. Staré panely, A/B a směsi nejsou navzájem nezávislá opakování. `calibration.csv` · `coverage.csv`

## Jak se ověřuje kresba

Z masky hlavy vybereme nejvýše 112 bodů RootSIFT. Párujeme je vzájemně s poměrovým testem 0,8. Nejméně čtyři prostorově rozlišené kotvy určují posun, otočení a měřítko bez zrcadlení. Další důkaz hledáme v tmavých kompaktních ploškách detektoru MSER nejméně 12 px od kotev na obou obrazech, při délce delší strany 192 px. Po transformaci se musí shodnout střed, přibližná plocha a tvar alespoň dvou plošek. Počet párových shod musí být vyšší než po každém ze čtyř posunů o 12 px. Tyto plošky a kotvy pocházejí ze stejných fotek. Polohu aktuální transformace určují výhradně zvolené kotvy. Identifikátory snímků, známý směr pohledu ani pořadí souborů při výpočtu skóre nepoužíváme. [Implementace lokální geometrie](registered.py)

Na 48 trénovacích snímcích se známým umělým otočením, změnou měřítka, posunem a jasem zvládla metoda registraci 43krát a celý test plošek 28krát. Průměrně připadlo na pravé zarovnání 4,75 shody oproti 0,27 při nejlepším ze čtyř chybných posunů. V sedmi plných panelech mělo 167 ze 175 původních přímých shod zaznamenanou stejnou boční orientaci, osm mělo jinou či neúplnou orientaci a žádná neukazovala dvě výslovně protilehlé strany. Technickou kontrolu a opakované snímky stejné strany proto nelze použít jako důkaz spojení dvou nových, různě fotografovaných skupin. `synthetic.csv` · `pair_audit.csv`

Metoda 73 ověřovala lokální body hlavy. Metoda 122 odvozovala geometrii trojic přímo z detekovaných plošek. Zde se poloha dalších plošek hodnotí odděleně od míst, podle nichž se snímky nakonec zarovnaly. Experimenty 168 a 169 už ověřily společné skóre těla, dvou hlavových LoRA a směru pohledu. Většina jejich soutěžních změn připadala na stejný den, čehož využívá 172. Pokus 173 prověřoval stejný den a tvar skupin 2+3. V pokusu 186 jsme obě archivované výchozí rozdělení přehráli na deseti úplných populacích a porovnali vždy všechny vztahy mezi fotografiemi. `reproduction.csv` · [Dřívější směrová LoRA](../168_turtle_cross_side_heads/README.md) · [Přenos na A/B](../169_turtle_cross_side_transfer/README.md)

## Kde vznikají chybné místní shody

Primární předvýběr použil prvních 12 mezi-denních sousedů ze čtyř reprezentací a vyžadoval souhlas obou tělových podobností. Celkem se napříč rolemi hodnotilo 9 997 různých dvojic, 394 prošlo registrací a 181 testem plošek. V dodatečné diagnostice jsme rozšířili předvýběr na prvních 24 sousedů a vypustili dolní mez tělové podobnosti. Tento průchod prověřil 87 099 unikátních dvojic. V pěti původních a dvou dalších plně označených panelech po 75 i 172 prošly přímým testem čtyři dvojice různých želv. Ve směsi B přibyla pátá označená chybná dvojice. Souhlas obou tělových pořadí v první čtyřiadvacítce vyřadil všech pět. Na obrázku jsou konečné kotvy tyrkysové a další odpovídající plošky oranžové. U několika různých známých želv leží středy tmavých plošek za okem v podobné poloze. Všechny obrazové páry v přehledu byly vybrány počítačem podle předem určeného pravidla. `vizualni_kontrola.jpg` · `wider_evaluation.csv`

V soutěži jednotlivě prošlo šest mezi-denních dvojic po obou základech. Pět nebylo spolu v žádném z 28 dokončených odevzdání. Šestá byla spolu v jednom a jako jediná se také umístila v první čtyřiadvacítce obou tělových modelů. Šlo o jednu přímou obrazovou shodu mezi skupinami 11 a 2 fotografií. Žádná dvojice skupin neměla nutné oboustranné pokrytí všech členů. Žádný z těchto šesti vztahů neobsahovalo široké směrové pravidlo 168. Při srovnání úplných želvích rozdělení vyšel výstup na 75 identicky se čtyřmi dříve odevzdanými rozděleními. Výstup na 172 přebírá 22 už naplánovaných vztahů vůči nejbližšímu dřívějšímu odevzdání. Pokus 186 nevytvořil samostatný soutěžní CSV ani položku ve frontě. `wider_test_pair_history.csv` · `novelty.csv`

## Reprodukce

Z kořene projektu se používají existující masky a vložené vektory 122, 123, 168 a 169 a archivované skupiny 75/172. Poslední příkaz čte seznam dokončených odevzdání přes Kaggle API a porovnává otisky původních CSV. Ke dni kontroly pokrýval místní ověřený archiv všech 28 výsledků.

```bash
export PYTHONPATH="$PWD:$PWD/models/lightglue_dependencies"
export OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3 OMP_NUM_THREADS=2
study=experiments/186_turtle_registered_scutes
/opt/venv/bin/python "$study/registered.py" all
/opt/venv/bin/python "$study/evaluate.py"
/opt/venv/bin/python "$study/sensitivity.py" all
/opt/venv/bin/python "$study/pair_audit.py"
/opt/venv/bin/python "$study/visual.py"
/opt/venv/bin/python "$study/history.py"
```
