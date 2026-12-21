# Vzácné břišní skvrny porovnané s celou sadou

Na 274 odložených fotkách přidalo geometricky ověřené pravidlo šest dvojic šesti různých ještěrek a všechny byly správné. ARI vzrostlo z 0,23586 na 0,32699. I po vypuštění kteréhokoliv jedince zůstal zisk alespoň +0,07717. Dvě ze šesti oprav nezachytil dřívější postup podle vzácných ALIKED bodů. Stejný práh překročilo u soutěžních ropušníků 89 dvojic a všechny už byly v dosavadních skupinách. Žádné CSV jsme neodeslali. `evaluation.csv` · `added_pairs.csv` · `test_primary_scores.csv.gz`

| Ukazatel | Kalibrace | Odložené odchyty |
|---|---:|---:|
| AP prostého součtu vah | 0,02900 | 0,06037 |
| AP uspořádání podle váhy geometricky potvrzených bodů | 0,11914 | 0,17000 |
| AP naučeného modelu hlasů a geometrie | 0,12987 | 0,17416 |
| Správné / všechny přidané dvojice při zvoleném prahu | 5/5 | 6/6 |

Použili jsme lokální popisy v původním výřezu a ve dvou uměle stlačených pohledech. U každého bodu rozhoduje náskok před podobným místem na šesté další fotografii. Polohy zůstávají v souřadnicích původní masky. Opakovanou detekci téhož místa počítáme jen jednou. Při maximu 576 bodů na obrázek jsme zpracovali 1 062 850 směrových hlasů při učení, 759 371 v kalibraci, 759 695 na holdoutu a 743 545 v soutěži. Čtyři prostorově odlišné shody podpořené afinní transformací se na holdoutu našly u 922 z 37 401 dvojic. Mezi nimi bylo 20 pravých odchytových dvojic. [Příprava a hlasování](../lizard_population_spots.py) · [Geometrie](../lizard_population_geometry.py) · `ranking.csv`

Práh 0,76666 z kalibrace jsme zachovali při vyhodnocení na jiných jedincích i na jiném druhu v soutěži. Nejvyšší skóre soutěžní dvojice mimo již spojené skupiny činilo 0,53272. Kontrola přesnosti násobení na GPU porovnala 80 jednotlivých bodů s úplným hledáním ve float32. Na 78 byl nejlepší protějšek totožný. V obou ostatních případech dělilo první dvě fotografie méně než 0,002 v kosinové podobnosti. Největší rozdíl logaritmické váhy činil 0,0346. [Protokol a inspirační zdroje](protokol.md) · `precision_check.csv` · `decision.json`

```bash
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
python -m experiments.lizard_population_spots prepare
python -m experiments.lizard_population_spots votes
python -m experiments.lizard_population_geometry
python -m experiments.lizard_population_eval
python -m experiments.lizard_population_checks
```
