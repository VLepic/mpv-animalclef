# Ověření mločích skupin přidáním dalších fotografií

Na pěti označených sadách rozšíření sousedství správně rozpojilo **127 ze 128 různých dotčených párů**. Každý pár se počítá pouze jednou i při opakovaném výskytu v sadách. V soutěžní predikci pravidlo oddělí jednu fotografii z každé ze čtyř skupin o pěti nebo sedmi snímcích. Tím ruší 20 párových vztahů. Pro některé z dalších denních oken je připravené `mloci_deleni_skupin_po_pridani_referencnich_fotek.csv`. Základem je obrazové odevzdání 59704689 s veřejným ARI 0,61034. Výsledek nové varianty na Kagglu zatím neznáme. `manifest.json` · `removed_pairs.csv`

| Hodnocení | Fotek | Správně rozpojené / všechny rozpojené páry | Změna ARI |
|---|---:|---:|---:|
| První polovina, jiné identity než ve druhé | 694 | 26/26 | +0,00641 |
| Druhá polovina | 694 | 52/53 | +0,01132 |
| Původní holdout, úplná predikce 63 | 384 | 12/12 | +0,00833 |
| Z něj pouze jedinci mimo trénovací galerii MiewID | 273 | 3/3 | +0,00272 |
| Rozšířený panel s novým shlukováním | 718 | 21/21 | +0,00442 |
| Samostatně shlukovaní jedinci mimo galerii MiewID | 589 | 20/20 | +0,00532 |

Při omezení obou 694snímkových polovin na jedince mimo galerii bylo správně 2/2 a 6/7. Jediný přerušený správný pár pochází ze sedmičlenné skupiny druhé poloviny. Na 273 snímcích mimo galerii v původním holdoutu zůstalo zlepšení ARI nejméně +0,00091 po vynechání libovolného jednoho jedince. U jednotlivých sad se liší základ i počet dvojic, které lze opravit. `evaluation.csv` · `groups.csv`

Ke každé sadě jsme přidali další fotky a zopakovali HDBSCAN. Dvě rozšíření používají po 300 snímcích od vzájemně různých jedinců, třetí všech 670 až 1 388 dostupných snímků podle sady. Při místním hodnocení chybějí všechna hodnocená zvířata v přidané bance. HDBSCAN získá výhradně obrazové příznaky. Původní skupinu o 5 až 12 snímcích dělíme, pokud její fotografie nespojí žádné ze tří rozšíření ani řetězec přímých shod kresby. Dřívější postup podle samotné kresby rušil na soutěži 74 vztahů. Těchto 20 je jejich podmnožinou. Přísnější varianta vyžadující dále podporu z přidaných fotografií nepřinesla změnu. V největší soutěžní skupině s 52 fotkami nová metoda ponechala všechny vztahy i ve variantě bez horního omezení velikosti. [Předem stanovený protokol](protokol.md) · `distractors.csv.gz` · [Dřívější kontrola 79](../79_salamander_density_controls/README.md)

Při první reprodukci se na původním holdoutu lišilo 55 rozhodnutí o společném zařazení páru. U stejných lokálních deskriptorů se v různých archivovaných bězích mírně lišil počet shod LightGlue. Pro původní dvojice používáme přesné uložené shody příslušného panelu před rozšířením i po něm. Nová porovnání sdílejí společnou mezipaměť. Po opravě bylo na všech pěti původních panelech včetně soutěžního odlišných nula párů. `reproduction.csv` · [Výpočet](../salamander_expanded_density.py)

```bash
export PYTHONPATH=/workspace:/workspace/models/lightglue_dependencies
export TORCH_HOME=/config/home/.cache/torch HF_HOME=/config/home/.cache/huggingface HF_HUB_OFFLINE=1
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=2 python -m experiments.salamander_expanded_density
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python -m experiments.salamander_expanded_density --export
```
