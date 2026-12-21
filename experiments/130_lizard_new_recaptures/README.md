# Ověření jedné nové ještěří dvojice na dalších 410 jedincích

Na 548 nových fotkách byly správné **čtyři ze čtyř** přidaných párů na prvním panelu a **jeden ze dvou** na druhém. Celkově šlo o pět správných vztahů čtyř různých ještěrek ze šesti návrhů. Při vynechání jednoho zvířete na druhém panelu klesla změna ARI až na −0,00313. Ani jeden z pěti nově potvrzených párů neměl stejný druh důkazu jako soutěžní návrh, kde polohu podpořil jen SIFT. Soutěžní dvojici jsme do fronty nezařadili. `added_pairs.csv` · `evaluation.csv` · `decision.json`

| Sada | Vzácné body 92, správné / přidané | Kombinace 129 | Samotný přírůstek 129 nad 92 | Změna ARI přírůstku |
|---|---:|---:|---:|---:|
| Původní kalibrace | 12/12 | 10/10 | 5/5 | +0,08148 |
| Původní holdout | 14/14 | 13/13 | 3/3 | +0,04677 |
| Nový panel A | 9/10 | 10/10 | 4/4 | +0,06228 |
| Nový panel B | 9/11 | 7/9 | 1/2 | +0,01107 |
| Soutěž, počet navržených párů | 1 | 2 | 1 | — |

Použili jsme znovu stejný model a původní kalibrační práh. U celých navržených sloučení jsme vynechali ta, která by alespoň jedním přidaným vztahem opakovala metodu 92. Pro nové panely jsme z archivu BalearicLizard v4 zpracovali 548 dalších fotografií. Každý obsahuje 205 odlišných identit a přesně 96 dvojic skutečných opakovaných odchytů z různých dnů. Oba panely jsou navzájem oddělené identitami a žádný jejich jedinec se nevyskytuje v tréninku 91, v původní kalibraci ani holdoutu. Medián odstupu skutečného páru činí 450,5 dne v A a 370 dní v B. Pro každý panel jsme znovu porovnali všech 37 401 dvojic oběma matchery se stejnými obrazovými vahami a zopakovali HSU, populační hledání i složené pravidlo. `photos.csv` · [Protokol](protokol.md) · [Zdroj dat a licence](https://www.kaggle.com/datasets/roberalcaraz/baleariclizard)

Jediný dosud nový soutěžní návrh spojuje snímky 15209 a 15354. V archivu všech 24 úspěšně hodnocených odevzdání jsme ověřili celou ještěří predikci. Od nejbližší dřívější varianty se liší jediným párem. Dvacet souborů odpovídalo místním archivovaným kontrolním součtům, čtyři další jsme stáhli z Kaggle podle čísla odevzdání. Další záznam na serveru byl neúspěšný. Při tomto ověření jsme nepoužili žádné místo k odevzdání. `kaggle_history.csv` · `merges.csv` · [Výpočet](../lizard_new_recapture_eval.py)

```bash
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
export PYTHONPATH=/workspace:/workspace/models/lightglue_dependencies TORCH_HOME=/config/home/.cache/torch
python -m experiments.lizard_new_recaptures prepare
for role in fresh130a fresh130b; do
    python -m experiments.lizard_new_recaptures "$role"
    python -m experiments.lizard_new_recapture_eval population "$role"
    python -m experiments.lizard_new_recapture_eval features "$role"
done
python -m experiments.lizard_submission_history
python -m experiments.lizard_new_recapture_eval evaluate
```
