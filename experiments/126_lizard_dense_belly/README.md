# Hustý popis kresby narovnaného břicha

Na 274 odložených fotografiích se do výběru pro podrobnou registraci dostalo 30 z 96 pravých párů. Kombinace geometrie a ověření textury dosáhla při řazení všech dvojic AP 0,01573. Dřívější lokální skóre HSU na týchž snímcích dosahovalo 0,19399. Při kalibraci byly první tři navržené skupinové shody chybné a čtvrtá správná. Žádná ze tří variant nezískala práh s alespoň 95 % správných přidaných párů u tří různých ještěrek. Soutěžní skupiny jsme neupravili. `ranking.csv` · `proposals.csv.gz` · `decision.json`

| Ukazatel | Kalibrace | Odložené odchyty |
|---|---:|---:|
| Skutečné páry ve výběru pro registraci | 20/96 | 30/96 |
| S alespoň jednou částí těla pro samostatné měření textury a platnou geometrií | 20/96 | 27/96 |
| AP geometrie | 0,01284 | 0,01618 |
| AP geometrie na párech s dostupnou kontrolou textury | 0,01222 | 0,01620 |
| AP geometrie a textury dohromady | 0,01211 | 0,01573 |

Pro každý snímek jsme normalizovali podle vnitřku masky osu a šířku trupu. Na mřížce 96 míst jsme počítali RootSIFT ve dvou měřítkách a vyzkoušeli oba směry osy. Podobnost bodu bere v úvahu druhou možnou polohu i opačný směr hledání. Po sjednocení prvních dvaceti protějšků z každé fotografie zůstalo 6 109 kandidátů pro učení, 4 296 v kalibraci, 4 388 při hodnocení a 4 422 v soutěži. Pro kontrolu kresby jsme registrovali jednu část těla a na druhé měřili shodu dvou jasových pásem proti čtyřem posunutým zarovnáním. Učení, kalibrace a hodnocení používaly vzájemně různé identity. Soutěžní druh je ropušník texaský, označené přirozené odchyty jsou ještěrky baleárské. [Předem napsaný protokol](protokol.md) · [Registrace](../lizard_belly_registration.py) · `evaluation.csv` · [HSU na stejných datech](../91_lizard_supervised_lora/README.md)

Při technické kontrole jsme vybrali 32 různých trénovacích jedinců. Po otočení, změně jasu a měřítka našel systém původní fotku mezi 384 kandidáty u všech 32 dotazů. Při dodatečném hladkém zvlnění opět 32/32, vždy jednoznačně na prvním místě. Skutečné pozdější odchyty obsahují změny, které tyto úpravy původní fotografie nepokrývají. `synthetic.csv` · `history.csv`

```bash
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
python -m experiments.lizard_dense_belly extract
python -m experiments.lizard_dense_belly retrieval
python -m experiments.lizard_belly_registration
python -m experiments.lizard_belly_eval
python -m experiments.lizard_belly_controls
```
