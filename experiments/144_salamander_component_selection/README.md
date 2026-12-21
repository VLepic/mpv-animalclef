# Výběr samostatných změn mločích skupin podle očekávaného přínosu pro ARI

Na každé ze tří označených sad zvýšil obrazový výběr změn z adaptéru ARI. Na dvou sadách po 689 fotografiích získal **0,01998 a 0,03337**, na původním 384snímkovém holdoutu **0,03037**. U zvířat mimo galerii získal **0,03073, 0,03511 a 0,02172**. Požadavek přesného souhlasu všech tří tréninků ponechal na soutěži 18 změněných komponent, sedm přidaných párů a 41 odebraných. Hodnocení téhož trojitého souhlasu na označených datech navazuje v pokusu 145. `evaluation.csv` · `decision.json` · `competition_consensus.csv`

| Hodnocení jednoho modelu na sadu | Výchozí ARI | Po výběru změn | Správně přidané páry / všechny přidané | Správně rozpojené páry / všechny rozpojené |
|---|---:|---:|---:|---:|
| První panel, 689 | 0,36930 | 0,38928 | 16/36 | 84/92 |
| Druhý panel, 689 | 0,45319 | 0,48656 | 29/72 | 115/131 |
| Původní holdout, 384 | 0,48479 | 0,51516 | 14/28 | 46/57 |

Metoda posuzuje skupiny fotek, uvnitř kterých lze nezávisle zvolit původní nebo nové přiřazení. Z kalibračních párů se učí pravděpodobnost stejného jedince podle těla, pigmentu, registrace, dne a směru změny. U přidaného páru je odhadovaný přínos tato pravděpodobnost snížená o 0,31. Odebrání používá opačné znaménko. Číslo 0,31 aproximuje cenu zvětšení skupiny při společném veřejném ARI kolem 0,61. Vzniklo před měřením. Při vyhodnocení počítáme skutečné ARI. Čtyři kalibrační části jsou rozdělené podle komponent, takže každá fotka připadá do jedné části. Celá hodnocená sada obsahuje jiné jedince než učení a kalibrace daného adaptéru. `calibration.csv` · `components.csv.gz` · [Protokol](protokol.md)

Přenos omezuje velikost největší změny pozorované v příslušné kalibraci. Soutěžní skupina 52 fotek zůstala pohromadě. Čísla v tabulce patří jednotlivým odloženým modelům. Při soutěžním konsenzu se navíc musí přesně shodovat množina fotek i jejich rozdělení. [Ověření přesného konsenzu](../145_salamander_consensus_transfer/protokol.md)

```bash
OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=2 python -m experiments.salamander_component_selection
```
