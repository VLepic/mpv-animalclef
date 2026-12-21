# Ověření nových bodů mimo oblast použitou k registraci

Zarovnání podle LightGlue s nejméně dvěma dalšími nezávislými body přidalo na 274 odložených odchytech osm párů osmi ještěrek. Všechny byly správné. Sedm zachytil už dřívější postup podle vzácných ALIKED bodů. V soutěži se nezávisle potvrdila jediná nová dvojice a celá predikce se přesně shodla s již vyhodnocenou ještěří částí odevzdání 58882161. Stejnou změnu jsme znovu neposlali. `evaluation.csv` · `added_pairs.csv` · `history.csv`

| Oprava výchozích skupin | Správné / přidané páry při kalibraci | Správné / přidané páry na holdoutu | Soutěžní přírůstek |
|---|---:|---:|---:|
| Znaky samotného LightGlue | 10/10 | 10/11 | 5 párů |
| LightGlue a populační hlasy | 10/10 | 13/13 | 2 páry |
| Stejná kombinace omezená na dvojice s dalšími body | 5/5 | 8/8 | 1 pár |
| Ověření polohy dalších bodů | 5/5 | 8/8 | 1 pár |

Nejlepší výsledek na odložených jedincích měla prostá kombinace LightGlue a populačních hlasů. Zvýšila ARI z 0,23586 na 0,42211, přičemž po vynechání kteréhokoliv jedince zůstal zisk alespoň +0,17454. Mezi všemi 37 401 dvojicemi dosáhla AP 0,32036. Ze dvou soutěžních změn opakovala jednu z 92. Druhou nalezl i samotný LightGlue. Má devět geometricky ověřených SIFT bodů, žádný ALIKED bod prošlý samostatnou geometrickou kontrolou a žádnou dostatečně vzdálenou populační shodu potvrzenou registrací. Tento jednotlivý přírůstek převádíme do nově vymezeného měření na dalších odchytech v pokusu 130. `ranking.csv` · `rules.json` · `decision.json` · [Navazující protokol](../130_lizard_new_recaptures/protokol.md)

Při učení jsme na stejných 384 fotografiích nově spočítali ALIKED i SIFT s LightGlue pro všech 6 151 obrazem vybraných dvojic. Každý matcher jsme zkontrolovali proti původní implementaci na třech párech. Mimo okolí o poloměru 18 pixelů každého registračního bodu na obou fotografiích zůstaly alespoň dvě správně umístěné populační shody u 101 trénovacích párů, 19 kalibračních, 33 odložených a 106 soutěžních. Rozšiřující měření na stejných dvojicích nezměnilo pořadí vybraných skupin. [Protokol](protokol.md) · `fit/shortlist.csv` · [Měření pozic](../lizard_alignment_features.py)

```bash
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
PYTHONPATH=/workspace:/workspace/models/lightglue_dependencies TORCH_HOME=/config/home/.cache/torch python -m experiments.lizard_alignment_candidates
python -m experiments.lizard_alignment_features
python -m experiments.lizard_alignment_eval
```
