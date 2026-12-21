# Přesouvání jednotlivých fotek mezi dvěma mločími skupinami

Částečné přeskupení se při zvoleném nastavení na společném holdoutu, doplňkových fotkách ani v soutěži neuskutečnilo. Místní model dal zachování stávajících vazeb vysokou váhu a na kalibraci vyšla stejná průměrná hodnota ARI pro všech pět dodatečných cen za změnu. Předem určené konzervativní rozlišení shody proto zvolilo nejvyšší cenu 4. Připravenou úpravu jsme neodeslali.

| Sada | Změna ARI prostým sloučením skupin | Změna ARI při možnosti rozdělit členy |
|---|---:|---:|
| Archivovaný holdout 384 fotek | +0,01769 | 0,00000 |
| Doplňková sada 167 fotek | +0,05451 | 0,00000 |
| Nové rozdělení identit 1, průměr tří epizod | +0,01120 | +0,00191 |
| Nové rozdělení identit 2, průměr tří epizod | +0,01089 | 0,00000 |
| Nové rozdělení identit 3, průměr tří epizod | +0,00504 | 0,00000 |

Tři nová rozdělení přiřazují každou označenou identitu právě do jedné hodnocené třetiny. Pro každou třetinu se na zbývajících identitách opakuje učení přímého obrazového modelu, ladění jejího prahu i fit párových šancí pro opravy. V těchto epizodách tvoří výchozí skupiny pravidlo 48/24. Pokus tak zároveň ověřil přenos přímých shod z experimentu 67 na tento jiný výchozí model. Na nejsilnější soutěžní mločí větvi zůstává limitem 11 chybných z 23 přidaných vztahů při prostém slučování. Na obrázcích soutěže by prosté sloučení přidalo devět párů, vybrané přeskupení žádný.

U dvojic navržených skupin prohledáme všechna rozdělení nejvýše dvanácti snímků na jeden nebo dva shluky. Zachování současného rozdělení je vždy přípustné. V modelu se na kalibraci liší prior pro pár ve stávající skupině a pro nový vztah. Výsledky tří epizod jedné třetiny sdílejí identity. `evaluation.csv` · `settings.json` · [Protokol](protokol.md) · [Implementace](../partial_clusters.py)

Reprodukce po experimentu 65 je `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=3 python -m experiments.partial_clusters`.
