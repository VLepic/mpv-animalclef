# Jasové vztahy mimo body použité pro zarovnání ještěrek

Po doplnění obrazového měření stoupl při shlukování na původním holdoutu počet správných přidaných párů z 13 na 14 a přibyl jeden chybný. Na dvou dalších, předem vyčleněných panelech bylo správných **11 ze 13** a **8 z 10** přidaných dvojic. Souhrnná přesnost na těchto nových jedincích činila 82,6 %. Celkový přírůstek ARI byl ve všech třech sadách kladný. Čtveřici soutěžních návrhů jsme k odevzdání nevybrali. `evaluation.csv` · `added_pairs.csv` · `decision.json`

| Sada | Stejně vybrané páry bez měření jasů, správné / přidané | Včetně měření jasů | Změna ARI včetně měření jasů |
|---|---:|---:|---:|
| Kalibrace | 11/11 | 12/12 | +0,18399 |
| Původní holdout | 13/13 | 14/15 | +0,19546 |
| Nový panel A | 10/11 | 11/13 | +0,15471 |
| Nový panel B | 7/9 | 8/10 | +0,09952 |

V každém páru jsme podle počtu geometrických shod a jejich rozložení vybrali zarovnání SIFT nebo ALIKED. Kolem použitých registračních bodů i u okraje masek jsme vynechali pixely v obou fotografiích. V dalších místech porovnáváme, zda jas v několika směrech a vzdálenostech roste či klesá stejně. Správnou transformaci porovnáváme se čtyřmi posunutými kontrolami. Oba směry registrace musejí dodat alespoň 30 míst a 100 jednotlivých jasových porovnání. Tuto podmínku splnilo 575 ze 6 151 trénovacích dvojic, 366 kalibračních, 454 na původním holdoutu a 705 v soutěži. [Předem napsaný protokol](protokol.md) · [Výpočet signálu](rank_texture.cpp) · [Geometrie a výběr míst](../lizard_registered_texture.py)

U 32 pootočených a jasově upravených trénovacích fotografií byla shoda při známé správné transformaci vždy vyšší než po umělém posunutí. Medián slabšího ze dvou směrů klesl z 0,991 na 0,056. Na skutečných odchytech zlepšilo přímé měření párovou AP na původním holdoutu z 0,32082 na 0,32503. Napříč původním holdoutem a oběma novými panely přidalo proti kontrole tři další správné páry. V soutěži přidalo ke třem kontrolním návrhům jediný pár 15239 a 15482. Metodu jsme posuzovali podle všech jejích zásahů. `synthetic.csv` · `ranking.csv` · `rules.json`

```bash
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
python -m experiments.lizard_registered_texture fit cal holdout test fresh130a fresh130b
python -m experiments.lizard_rank_texture_controls
python -m experiments.lizard_rank_texture_eval
```
