# HardNet na zarovnaných výřezech mimo registrační body

Na třech odložených sadách skutečných odchytů bylo správných **29 ze 30** nově spojených párů 26 různých ještěrek. Bez HardNetu našla stejná geometrie na stejných dvojicích 30 správných párů z 33. Doplněný popis textury odstranil dvě chyby a jeden správný pár. V soutěži zůstal jediný návrh, dvojice 15283 a 15422, která už tvořila jedinou změnu odevzdání 58882161 proti jeho tehdejšímu základu. Tímto odevzdáním veřejné skóre dříve kleslo z 0,76675 na 0,76448. Kvůli stejnému výsledku pro celý druh jsme nový soubor neposlali. `ablation.csv` · `history.csv` · [Dřívější soutěžní výsledek](../lizard_gps/kaggle_result.json)

| Sada | Geometrie, správné / přidané | Geometrie a jasové vztahy | Geometrie a HardNet | Změna ARI vůči HSU po přidání HardNetu |
|---|---:|---:|---:|---:|
| Kalibrace | 11 / 11 | 12 / 12 | 10 / 10 | +0,15596 |
| Původní holdout | 13 / 13 | 14 / 15 | 12 / 12 | +0,17333 |
| Nové odchyty A z 130 | 10 / 11 | 11 / 13 | 10 / 10 | +0,14788 |
| Nové odchyty B z 130 | 7 / 9 | 8 / 10 | 7 / 8 | +0,09058 |
| Soutěž, počet přidaných párů | 3 | 4 | 1 | — |

Předtrénovaný HardNet dostal v každém směru tři až deset kontrastních výřezů 32 × 32 pixelů uvnitř obou masek. Celé výřezy ležely mimo okolí bodů použitých ke geometrickému zarovnání. Každý výřez jsme porovnali s odpovídajícím místem a alespoň dvěma stejně otočenými a škálovanými posuny. Z výsledků obou směrů jsme vypočetli mimo jiné slabší náskok před nejlepší posunutou alternativou. [Protokol](protokol.md) · [Výpočet obrazových znaků](../lizard_registered_hardnet.py)

Na 32 fotografiích od různých trénovacích jedinců dosáhlo správné umělé zarovnání mediánu náskoku +0,4624, posunuté −0,3409. Při řazení párů ze skutečných odchytů měla geometrie na původním holdoutu AP 0,3213, po doplnění HardNetu 0,3191. V soutěži byl společný obrazový popis měřitelný u 699 dvojic. Správnost zde známe pouze z označených snímků ještěrek baleárských, které slouží jako zástupná sada pro soutěžní ropušníky texaské. `synthetic.csv` · `ranking.csv` · `evaluation.csv` · `decision.json`

Na dalším plném panelu 176 s 274 novými fotografiemi přidaly HardNet i samostatná geometrie po jedenácti správných dvojicích. Deset dvojic měly společných. Po zachování stejných 142 fotek a výměně dalších 132 za skutečné soutěžní snímky přidal HardNet osm správných dvojic, všechny také zachytila geometrie. S přirozeným panelem měl společných pět těchto vztahů. Žádný nový vztah nepřekročil hranici mezi druhy a ve směsi nevznikla shoda dvou neoznačených fotek. V nových populacích se modely a jejich prahy převzaly beze změny. `natural176_transfer.csv` · `texas176_transfer.csv` · [Ověření pevných modelů](../lizard_hardnet_transfer.py)

```bash
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 TORCH_HOME=/config/home/.cache/torch
export PYTHONPATH=/workspace:/workspace/models/lightglue_dependencies
python -m experiments.lizard_registered_hardnet synthetic fit cal holdout fresh130a fresh130b test
python -m experiments.lizard_registered_hardnet_eval
python -m experiments.lizard_registered_hardnet natural176 texas176
python -m experiments.lizard_hardnet_transfer natural176
python -m experiments.lizard_hardnet_transfer texas176
```
