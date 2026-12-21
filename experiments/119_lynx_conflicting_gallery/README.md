# Rozdělení velké rysí skupiny podle různých galerijních identit

V soutěži mělo 13 předpovězených skupin alespoň osm snímků. Z 622 jejich fotek se u 33 obě metody shodly na identitě z úplné galerie. Pouze v jedné skupině zazněla dvě různá jména. Šestnáct snímků hlasovalo pro první a jeden pro druhé. Ten navíc ležel v geometricky propojené části s protichůdným hlasem. Hlavní ani kontrolní metoda proto v soutěži žádné rozdělení nenavrhly. `votes.csv` · `groups.csv`

Na smíšeném panelu měla úplná galerie 81 hlasů a všechny byly správné. Sedm z devíti velkých skupin obsahovalo různé skutečné jedince. Uvolněná kontrola s jedním hlasem na jméno a šířením přiřazení podle MiewID správně přerušila 1 110 z 1 119 vztahů, ARI vzrostlo o 0,00830. Výsledek závisel na složení galerie i hodnocené sady. `vote_quality.csv` · `evaluation.csv`

| Sada a galerie | Správně odstraněné / odstraněné vztahy v kontrole | Změna ARI |
|---|---:|---:|
| Smíšený panel, úplná galerie | 1 110 / 1 119 | +0,00830 |
| Smíšený panel, druhá polovina galerie | 59 / 625 | −0,01454 |
| Panel A, úplná galerie | 1 764 / 1 805 | +0,03768 |
| Panel B, úplná galerie | 74 / 168 | −0,00520 |

Hlavní pravidlo požadovalo dvě přijaté fotografie na každé jméno a shodu obou grafů u všech dalších členů. Na všech označených sadách i obou dílčích galeriích zachovalo původní skupiny. Nepřidali jsme odevzdání. Soutěžní hlasy obou použitých modelů jsme u zkoumaných fotek reprodukovali proti archivu 83. `removed_pairs.csv.gz` · `decision.json` · [Protokol](protokol.md) · [Výpočet](../lynx_conflicting_gallery.py)

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python -m experiments.lynx_conflicting_gallery
```
