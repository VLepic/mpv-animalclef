# Má ještěří fotka geometricky přesvědčivějšího partnera?

Po kontrole nejlepší jiné fotografie na obou koncích zůstalo v hlavní variantě na nových odchytech A a B **19 správných z 22 přidaných párů**. Původní metoda 132 měla 19 z 23. Nová kontrola odstranila jeden chybný pár na panelu A. Na B prošly i oba nesprávné páry. Všechny čtyři soutěžní dvojice zůstaly spojené. Pro tuto variantu jsme samostatné odevzdání nevyhradili. `decision.json` · `evaluation.csv`

## Geometrický náskok

Pro dvojici fotek porovnáme skóre kombinace LightGlue a populačních shod z pokusu 129 s nejlepším skóre, kterého každá z těchto fotek dosáhla s fotkou třetí skupiny HSU. Měříme rozdíl logitů, tedy logaritmů šancí společné identity. Třetí skupina může být soupeřem i tehdy, když ostatní její snímky celý návrh znehodnotí. U skupin musí uspět oba konce všech přidaných párů. Soupeře hledáme v původním seznamu geometricky zpracovaných párů, který zahrnuje i případy bez použitelné jasové textury. Pokus 91 porovnával embeddingy, pokus 92 vzácné body ALIKED a původní 129 a 132 vybíraly vzájemně nejbližší celé skupiny. [Protokol](protokol.md) · [Výpočet](../lizard_geometric_rivals.py)

Prahy jsme vybrali výhradně z původní kalibrace. U všech tří větví vyšel pro dodatek k původnímu pravidlu kladný náskok nad nulu. U kontroly využívající jen náskok a nejméně čtyři geometrické shody každé nové dvojice vyšel náskok nad tři. Původní pravidla 129, přírůstek 130 nad 92 i pravidlo 132 jsme pro všech pět sad přepočítali. Všech patnáct výsledných rozkladů se shoduje po jednotlivých párech s původní archivovanou predikcí. `calibration.csv` · `rules.json` · `reproduction.csv`

## Výsledky na skupinách a jednotlivých fotkách

Přímá dvojice znamená, že samostatné fotografie z různých výchozích skupin prošly daným pravidlem. Nové dvojice ve skupinách měří změnu po sloučení celých vzájemně nejlepších skupin. Změna ARI porovnává ještěří predikci s výchozím HSU na téže sadě. Čitatel je počet správných nových párů a jmenovatel počet všech nových párů.

| Panel | Výchozí ARI | Přímé dvojice, 132 s kladným náskokem | Nové dvojice ve skupinách | Změna ARI | Skupiny při samotném náskoku nad 3 | Změna ARI |
|---|---:|---:|---:|---:|---:|---:|
| Původní kalibrace | 0,18829 | 12/12 | 11/11 | +0,17010 | 6/6 | +0,09690 |
| Původní holdout | 0,23586 | 14/15 | 14/15 | +0,19546 | 10/11 | +0,14364 |
| Odchyty A | 0,23807 | 13/15 | 11/12 | +0,15799 | 7/7 | +0,10618 |
| Odchyty B | 0,34425 | 9/11 | 8/10 | +0,09952 | 9/9 | +0,11911 |
| Soutěž | — | 4 | 4 | — | 2 | — |

Při aplikaci kladného náskoku na skupiny metody 129 byly výsledky v pořadí kalibrace, holdout, A a B 10/10, 13/13, 10/10 a 7/9. Odpovídající změny ARI byly +0,15596, +0,18625, +0,14788 a +0,08708. Po odečtení celých návrhů, které opakují 92, přidal tento postup 5/5, 3/3, 4/4 a 1/2 správných párů. Zisky ARI činily +0,08148, +0,04677, +0,06228 a +0,01107. Na soutěži zůstaly dva páry pro 129 a jeden pro přírůstek 130. `evidence.csv.gz` · `evaluation.csv`

Mezi původně přidanými páry 132 na holdoutu a panelech A a B mělo všech 33 správných párů kladný náskok (medián 4,307). Také čtyři z pěti chybných párů byly na obou koncích první. Chybné páry měly medián náskoku 0,962 a dosáhly až 2,505. U všech pěti byl prostorový důkaz omezen na ALIKED. Samotné první místo proto propouští i různé jedince, jejichž kresba je výrazně podobnější než ostatní měření v panelu. `evidence.csv.gz`

## Co lze doložit pro soutěžní dvojice

U dvojice 15209 a 15354, kterou geometricky podpořil jen SIFT, vyšly náskoky 2,796 a 3,093. Počet místních příkladů stejného typu z A a B byl nulový. U dvou nových dvojic podpořených jen ALIKED byly náskoky slabšího konce 0,278 u 15239 a 15482 a 3,004 u 15358 a 15459. Ve stejně velkých nových skupinách podpořených pouze ALIKED byly správné tři ze čtyř přidaných párů. Čtvrtá soutěžní dvojice 15283 a 15422 odpovídá dříve vyzkoušené metodě 92. `test_analogues.csv` · `evidence.csv.gz`

Po odečtení celých sloučení opakujících 92 z kontroly se samostatným náskokem nad tři zbývá na soutěži jen pár 15358 a 15459. V tomto dodatečném rozkladu jsme na kalibraci získali 3/3, na holdoutu 2/3, na A 2/2 a na B 3/3. Všechny čtyři výsledné přírůstky ARI byly kladné. Odstup soutěžní dvojice je nad hranicí jen o 0,00392 logitu. Pro ni i pro celé dříve uzamčené varianty jsme před vznikem výsledků nového panelu 176 vymezili samostatnou přenosovou kontrolu. Označené fotografie pocházejí od baleárských ještěrek, soutěžní od ropušníků. `previous_increment.csv` · [Protokol přenosu](prenos_176.md)

Při dvaceti přetrénováních geometrické regrese, vždy bez čtvrtiny trénovacích jedinců, měl pár 15358 a 15459 odstup 2,177 až 4,295 s mediánem 2,998. Pevnou mez 3 překonal v deseti bězích. Po opakování původní kalibrace by byl přijat devětkrát. Ověření historie ukázalo, že ještěří predikce obsahující jen toto sloučení se liší od každého z 24 dřívějších kompletních odevzdání. U dvaceti místních souborů jsme porovnali predikce přímo. Pro zbývající čtyři vychází kladná dolní mez rozdílu k nové predikci z ověřených párových vzdáleností vůči 130. `borderline_pair.csv` · [Protokol citlivosti](citlivost_treninku.md) · `increment_history.csv`

## Samostatný přenos na panel 176

Na 274 fotkách běžného panelu 176 zvýšil hlavní postup s kladným náskokem ARI z 0,28012 na 0,41868. Všech 16 přijatých přímých párů a všech deset vztahů vzniklých sloučením skupin bylo správných. Samostatný náskok nad tři dal 7/7 skupinových vztahů, ale všechny příslušné skupiny už spojil postup 92. Po jeho odečtení získala zkoušená jednopárová soutěžní varianta pět správných jednotlivých shod a žádné sloučení. Čtyři shody spadaly do dvou sloučení velikosti 3 + 1, v každém z nich šlo geometricky změřit jen dva ze tří párů s použitelnou texturou. Pátá shoda patřila ke sloučení 2 + 1, jehož druhý pár měl náskok −2,177. Předem vyžadovaný kladný přírůstek ARI u této varianty na nových odchytech chyběl. `natural_evaluation.csv` · `natural_group_diagnostics.csv`

Ve smíšeném panelu bylo 142 fotek týchž označených ještěrek a 132 soutěžních fotek. Hlavní varianta přijala 15 přímých párů, z toho 14 hodnotitelných a všech 14 správně. Ve skupinách přibylo 9/9 správných označených párů a jeden pár dvou soutěžních fotek. Žádné sloučení nespojilo dva druhy. ARI na označené části vzrostlo z 0,28375 na 0,41089. Po odečtení 92 z kontroly s náskokem nad tři zbývaly tři správné přímé shody a opět žádný nový vztah skupin. Výsledky obou prostředí nepodporují samostatnou rezervaci jednopárové soutěžní varianty. `transfer_evaluation.csv` · `transfer_reproduction.csv` · `transfer_decision.json`

Na zvláštní rezervě 88 fotek 20 zdrojových identit mělo hlavní pravidlo 13/13 správných přímých shod a 10/10 vztahů skupin, zisk ARI +0,06487. Varianta po odečtení 92 správně přidala jediný vztah s náskokem 5,005 podle zdrojové anotace `unknown20`. Interpretace 17 různých kódů začínajících slovem „Unknown“ a kódu C56BIS závisí na správnosti zdrojových identit. Na devíti fotkách se dvěma ověřenými kódy c865 a c993 přidal hlavní postup jeden správný vztah, varianta po odečtení 92 žádný. `reserve_evaluation.csv` · `reserve_subsets.csv` · `reserve_evidence.csv.gz`

```bash
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
python -m experiments.lizard_geometric_rivals calibrate
python -m experiments.lizard_geometric_rivals evaluate
python -m experiments.lizard_rival_transfer previous
python -m experiments.lizard_rival_training_stability
python -m experiments.lizard_rival_transfer reserve
python -m experiments.lizard_rival_transfer transfer
```
