# Ověření mločí galerie na čtyřech nově sestavených panelech

Ve čtyřech výběrech po 462 snímcích vzniklo 25 přirozených čistě hřbetních skupin o alespoň pěti fotkách. Osm z nich obsahovalo alespoň dvě skutečné identity, pro které galerie měla po alespoň dvou hřbetních referencích. Rozpoznávač v žádné z osmi skupin nepotvrdil současně obě identity. ARI tak u obou pravidel zůstalo na všech panelech i v podmnožinách mimo původní trénovací galerii beze změny. `group_inventory.csv` · `evaluation.csv`

| Složení panelu | Způsobilé skupiny | Skupiny se dvěma dostupnými identitami | Správně přijaté dotazy / všechny přijaté | Výchozí ARI |
|---|---:|---:|---:|---:|
| První náhodný výběr | 7 | 2 | 18 / 19 | 0,23111 |
| Druhý náhodný výběr | 6 | 2 | 23 / 23 | 0,31479 |
| První výběr s vyhrazenými referencemi | 7 | 3 | 35 / 35 | 0,16392 |
| Druhý výběr s vyhrazenými referencemi | 5 | 1 | 33 / 33 | 0,31638 |

Každý panel měl 262 hřbetních fotek, ostatní snímky v něm vstupovaly do shlukování stejně jako v soutěžní metodě. V posledních dvou výběrech jsme u každého z 69 jedinců s alespoň třemi hřbetními fotkami jednu vyhradili do dotazů a dvě mezi reference. Ve všech případech byla galerie oddělená od celého panelu. Obě pravidla správně přiřadila 109 ze 110 přijatých dotazů. Mezi výběry se fotky opakují, přijaté dotazy představují 76 různých snímků a záměna se týkala jednoho. Pokrytí v posledních dvou výběrech (35 a 33 ze 262) se přiblížilo soutěžním 45 z 391. `gallery_votes.csv`

Výchozí shlukování je původní fáze HDBSCAN. Před vyhodnocením jsme na obou panelech pokusu 77 přesně reprodukovali všech 240 471 párových rozhodnutí na každý panel. Nové výběry dohromady obsahují 1 121 různých fotek. V každém z nich bylo 194–204 snímků identit mimo původní galerii MiewID. Největší vyhodnocená přirozená skupina měla 20 fotek. Na soutěži by největší zásah odpojil dvě fotky od 50 dalších. Ani při zvýšené dostupnosti referencí jsme pro tento zásah nezískali měření přínosu na skutečně vzniklých skupinách. Žádné CSV jsme neodeslali. [Protokol](protokol.md) · `reproduction.csv` · `run.log` · [Implementace](../salamander_gallery_panels.py)

Z kořene projektu lze panely znovu spočítat následujícím příkazem.

```bash
PYTHONPATH=/workspace:/workspace/models/lightglue_dependencies TORCH_HOME=/config/home/.cache/torch OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=2 python -m experiments.salamander_gallery_panels
```
