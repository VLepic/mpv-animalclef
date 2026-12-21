# Párování výřezů s jednou a několika skvrnami

Navazující test měří kaskádu a váhy podle pohledu přímo při vyhledávání v trénovací galerii. [Výsledky kaskády](GALLERY_CASCADE.md)

Na mločím pilotu dosáhly výřezy s 3–5 skvrnami **AP 0,6330** oproti **0,3906** u jednotlivých skvrn a **0,5308** u metody D. Při rozhodovacím prahu našly 12 správných dvojic a jednu chybnou. Fúze s D zlepšila řazení dvojic, při rozhodovacím prahu vybrala stejné dvojice jako samotná D. U rysů dosavadní globální podobnost řadila dvojice lépe než výřezy kolem ručně vybraných středů. `runs/SalamanderID2025/patches/metrics.json` · `runs/LynxID2025/patches/metrics.json`

## Výpočet

Použili jsme totožný seznam dvojic z předchozího pilotu. Všechny fotky patří do ladicí části, identity chybějí v galerii a mezi výběrem prahu a vyhodnocením jsou oddělené. Dvojice mají stejný pohled. U mloků používáme 71 dostupných fotek a původní masku LAB/Otsu. U rysů používáme 39 z 47 fotek s čitelnými, vizuálně vybranými středy skvrn. Jde o dostupnost pro tento pilot. [Metodika původního pilotu](RESULTS.md) · [Implementace](patches.py)

- **Jedna skvrna.** U mloků porovnáváme normalizovaný binární tvar izolované skvrny. U rysů porovnáváme šedotónový výřez kolem vybraného středu. Oba výřezy mají rozlišení 32 × 32 po normalizaci měřítka a zkoušíme čtyři směry.
- **Několik skvrn.** Výřez vycentrujeme podle jedné skvrny a otočíme a zvětšíme ho podle jedné ze dvou nejbližších. Výřez používáme, když obsahuje nejméně tři z nejbližších pěti skvrn včetně středové. Porovnáváme mapu poloh skvrn společně s kresbou ve výřezu. U mloků je kresba binární maska, u rysů normalizovaný jas. Podobnost obrazů je průměr nejvýše tří nejlepších vzájemných shod kotvicích skvrn, do průměru chybějící shody započítáváme nulou.
- **Několik skvrn s geometrickým ověřením.** Přijímáme skóre, když alespoň tři kotvy souhlasí při podobnostní transformaci a nejméně dva výřezy čerpají z disjunktních skvrn v obou fotkách. Jde o kontrolu skutečné podpory z různých míst. Podobný princip prostorového ověřování lokálních shod využívá publikovaná metoda ALFRE-ID. [Geometrické ověření v ALFRE-ID](https://link.springer.com/article/10.1007/s11263-024-02071-1)
- **Metoda D a několik skvrn.** Pro mločí pilot jsme doplnili průměr obou skóre. Každé skóre dělíme jeho 99. percentilem mezi zápornými dvojicemi v části pro výběr prahu. Váhy jsou stejné. Jde o průzkumné srovnání na původním pilotu.

Na ladicích identitách jsme pro každou variantu vybrali práh při rozpočtu nejvýše jedné chyby na 100 záporných dvojic a na vyhodnocovací části ho použili beze změny. Při remíze rozhoduje méně chyb a vyšší práh. AP vyjadřuje kvalitu celého seřazeného seznamu dvojic. Rozhodnutí podle prahu hodnotíme zvlášť.

## Výsledek na odložených identitách

Mloci mají 41 kladných a 249 záporných dvojic. Rysi mají 30 kladných a 70 záporných dvojic, vždy se dvěma označenými fotkami.

| Druh | Varianta | AP | Správné / chybné při prahu |
|---|---|---:|---:|
| Mloci | Metoda D | 0,5308 | 12 / 0 |
| Mloci | Jedna skvrna | 0,3906 | 10 / 5 |
| Mloci | 3–5 skvrn | **0,6330** | 12 / 1 |
| Mloci | 3–5 skvrn s geometrickým ověřením | 0,4305 | 8 / 0 |
| Mloci | D a 3–5 skvrn | 0,6225 | 12 / 0 |
| Rysi | Kosinus MiewID | **0,8446** | 2 / 0 |
| Rysi | RGB s geometrickým ověřením | 0,8100 | 0 / 0 |
| Rysi | Jedna skvrna | 0,2900 | 0 / 0 |
| Rysi | 3–5 skvrn | 0,3940 | 0 / 1 |
| Rysi | 3–5 skvrn s geometrickým ověřením | 0,3000 | 0 / 0 |

U mločích snímků shora se počet správných dvojic zvýšil z pěti u D na devět u výřezů s několika skvrnami. Ani jedna metoda zde nepřidala chybnou dvojici. V součtu pohledů výřezy přidaly sedm správných dvojic, které D vynechala, a sedm původních správných dvojic vynechaly. Jediný chybný spoj samostatných výřezů má podobný motiv hlavy u dvou různých jedinců. Geometrická kontrola dala nenulové skóre jen 35 z 290 mločích dvojic. Pokus používá dříve analyzovaný párový pilot. Dopad na celé shluky a soutěžní skóre zůstává neověřený. `runs/SalamanderID2025/patches/same_identity.png` · `runs/SalamanderID2025/patches/different_identity.png` · `runs/SalamanderID2025/patches/scores.csv`

## Opakování

Příkazy použijí zmrazené manifesty a výřezy z předchozího pilotu.

```bash
cd /workspace
export PYTHONPATH=/workspace/models/lightglue_dependencies:/workspace
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
/opt/venv/bin/python -m experiments.spot_segmentation.patches salamander
/opt/venv/bin/python -m experiments.spot_segmentation.patches lynx
```
