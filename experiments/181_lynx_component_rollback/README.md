# Kde vrátit celé rysí skupiny z modelu 135 do stavu 84

Geometrické důkazy nevybraly na kalibraci žádný práh, který by zlepšil průměrné ARI a zachoval výsledek na každém ze čtyř výběrů. Zafixované pravidlo ponechává **všech 946 soutěžních rysích fotek podle modelu 135**. Jeho náskok proti 84 na obou úplných sadách zůstává +0,00943 a +0,01349 druhového ARI. Výsledkem pokusu je ponechání 135. `calibration.csv` · `decision.json`

| Hodnocení | ARI 84 | ARI 135 i zvoleného pravidla | Zisk pravidla nad 84 | Geometrie při pevném prahu 0,50 vůči 135 | Kontrola bez geometrie při kalibrovaném prahu 0,70 vůči 135 | Maximum při znalosti identit vůči 135 |
|---|---:|---:|---:|---:|---:|---:|
| Úplná smíšená sada | 0,33813 | 0,34757 | +0,00943 | +0,00008 | −0,00471 | +0,00737 |
| Úplná sada s omezením počtu fotek na rysa | 0,28311 | 0,29660 | +0,01349 | +0,00048 | −0,00580 | +0,02241 |
| Jedinci mimo galerii | 0,36311 | 0,57208 | +0,20898 | +0,00045 | +0,00014 | +0,00144 |
| Samostatná populace A | 0,41271 | 0,69437 | +0,28166 | +0,00067 | −0,00073 | +0,00209 |
| Samostatná populace B | 0,32954 | 0,36907 | +0,03953 | −0,00014 | −0,00007 | +0,00585 |
| A s prvním soutěžním okolím | 0,42265 | 0,69877 | +0,27612 | +0,00034 | −0,00021 | +0,00123 |
| A s druhým soutěžním okolím | 0,36897 | 0,67860 | +0,30963 | +0,00045 | +0,00001 | +0,00159 |
| B s prvním soutěžním okolím | 0,29845 | 0,40850 | +0,11004 | +0,00031 | +0,00002 | +0,00296 |
| B s druhým soutěžním okolím | 0,29699 | 0,38758 | +0,09059 | +0,00004 | +0,00005 | +0,00242 |

Při pevném prahu 0,50 vyšla kladně jedna ze čtyř kalibrací. Na odložených plných sadách stejný práh správně změnil 138 ze 174 vztahů a 180 z 201. Smíšená sada po vynechání jednoho z rysů přešla na −0,00002 ARI. Na panelu B bylo správných 12 z 19 změn a ARI kleslo. Při znalosti všech hodnotitelných identit by jediná velká komponenta obsahovala na plných sadách 98,25 % a 98,46 % všech párů změněných optimální volbou. Horní mez v tabulce maximalizuje ARI samostatně pro každý panel. `evaluation.csv` · `leave_one_out.csv`

Na testu se původní metody liší ve **22 342 vztazích uvnitř 37 komponent**. Dvě největší podle počtu neshod obsahují 10 481 a 9 599 párů. Archivované lokální měření existuje pro 1 043 z 22 342 změněných vztahů. Pevný geometrický práh 0,50 by obnovil 84 v 16 menších komponentách a rozpojil celkem 49 párů, z toho 19 v jedné komponentě. Přímé lokální měření máme u pěti z těchto 49 párů. Kontrola bez geometrie by při prahu 0,70 vrátila pět komponent, přidala 482 spojů a rozpojila 10 558. Jediná komponenta tvoří 94,94 % změn této kontroly. Identita testových zvířat je skrytá. `test_pair_decisions.csv.gz` · `components.csv.gz`

## Metoda a nezávislost sad

V pokusu 155 se slučovaly společné podskupiny výstupů 135 a 154 podle očekávaného ARI. Pokus 156 přiřazoval skupinám 135 pojmenované reference. Zde hrany obou rozkladů 84 a 135 definují souvislé komponenty. Každou rozpornou komponentu buď celou vrátíme k 84, nebo celou ponecháme podle 135. Tento výběr používá velikosti, počty skupin, oddělené rozložení párového skóre 135 pro nová a odstraněná spojení a statistiky dostupných shod LightGlue a HardNet. Podíl měřených dvojic vstupuje samostatně. Chybějící statistika dostane trénovací medián s příznakem dostupnosti. [Pokus 155](../155_lynx_local_consensus/README.md) · [Pokus 156](../156_lynx_group_gallery/README.md) · [Protokol před měřením](protokol.md)

Čtyři trénovací výběry zahrnují 15 různých zvířat, čtyři kalibrační 13 dalších. Výběry uvnitř jedné populace sdílejí identity a snímky. Skript ověřuje oddělení identit mezi tréninkem, kalibrací a odloženým hodnocením. Obě úplné sady mají po 946 fotkách, kontrola mimo galerii 546. Samostatné A a B mají po 460 fotkách různých populací, každé soutěžní okolí přidává 486 fotek s neznámou identitou. Čtyři směsi opakují stejné označené populace a obě soutěžní okolí sdílejí 26 fotek. V tabulce se každá směs hodnotí na svých 460 označených snímcích. Přepočet párových pravděpodobností 135 a shlukování obnovil celou uloženou predikci ve všech 18 prostředích. Na testu jsme navíc oba rodiče po dvojicích ověřili proti skutečným CSV. `reproduction.csv` · [Složení směsí](../164_lynx_mixed_neighbours/README.md) · [Skript](../lynx_component_rollback.py)

```bash
export PYTHONPATH=/workspace:/workspace/models/lightglue_dependencies
export TORCH_HOME=/config/home/.cache/torch OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
/opt/venv/bin/python -m experiments.lynx_component_rollback
```
