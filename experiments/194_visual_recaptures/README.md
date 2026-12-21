# Téměř stejné záběry těla a odlišná jména v jedné skupině

U mloků jsme podle překryvu kresby přiřadili **54 soutěžních fotek k jedinému jménu z galerie**. Existovalo pro ně 62 přímých párových shod s označenými snímky. Všech 54 přísných dvojic mezi označenými mloky bylo správných, u 40 různých jedinců. Při samostatném přehrání referenčního přiřazení na odložených panelech dostalo správné jméno 38 ze 38 různých přijatých označených fotek. Všechny přísné známé mločí dvojice pocházely ze stejného fotografického dne. `salamander_direct.csv` · `salamander_anchors.csv.gz`

Po 107 se v soutěži ve čtyřech skupinách nacházejí snímky s přímým obrazovým přiřazením k různým referenčním jménům. Po 146 takové skupiny zůstávají dvě. V jedné ze tří fotografií se snímek 5335 shoduje s referencí jedince 31 a snímek 5464 s referencí jedince 117. Třetí člen 5366 nemá v tomto měření referenční přiřazení. Ve skupině 52 snímků se fotografie 5445 a 5568 shodují s referencemi 105 a 233. Důkaz o dvou přímo rozdílných jménech ponechává příslušnost ostatních fotografií otevřenou. Přenos do konkrétních rozdělení zkoumá pokus 195. `salamander_matches.csv` · `salamander_test_predictions.csv`

| Druh | Fotek s maskou | Prověřených párů | Správné / přijaté známé páry | Galerie se soutěží | Dvojice v soutěži |
|---|---:|---:|---:|---:|---:|
| Mlok | 2 077 | 22 333 | 54/54 | 62 | 9 |
| Želva | 8 452 | 100 618 | 210/211 | 0 | 8 |
| Rys | 3 549 | 40 638 | 51/51 | 0 | 37 |

Tabulka uvádí přísnou předem stanovenou variantu. Dvojice snímků se může vyskytovat v úplném souboru popsaných shod jedině jednou. U želv bylo správných také všech 13 přijatých známých párů z různých dnů. U rysů oficiální datum chybí. `turtle_direct.csv` · `lynx_direct.csv`

Ve všech šesti soutěžních přiřazeních už byly přímo propojené snímky ve stejné skupině. Totéž platilo u dvou snímků přiřazených ke stejnému jednoznačnému jménu. Ani volnější varianta žádnou další skupinu nespojila. Na devíti odložených mločích panelech přidala přísná varianta nad 146 jediný hodnotitelný pár, správně. U želv a rysů nezměnila žádný hodnotitelný pár. Počet chyb celé nové soutěžní skupiny z přesnosti samotných přímých vztahů odvodit nelze. Pokus 194 nevyužil žádné odevzdání. `salamander_evaluation.csv` · `turtle_evaluation.csv` · `lynx_evaluation.csv`

K vyhledání kandidátů používáme MiewID a nízkofrekvenční kresbu uvnitř masky. Po geometrické registraci měříme shodu ve dvou prostorových měřítkách a v oddělených oblastech těla. Štítky jednotlivých validačních snímků se použijí až při hodnocení. Všechny obrázky daného panelu jsou z jeho galerie vyřazené. Šest soutěžních výchozích přiřazení jsme zkontrolovali proti odpovídajícím potvrzeným nebo připraveným CSV. [Protokol](protokol.md) · [Obrazové porovnání](../visual_recaptures.py) · [Přenos do skupin](../visual_recaptures_eval.py)

```bash
for species in salamander turtle lynx
do
  OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python -m experiments.visual_recaptures "$species"
  OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python -m experiments.visual_recaptures_eval "$species"
done
```
