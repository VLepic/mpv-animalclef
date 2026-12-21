# 11 – SuperPoint a LightGlue

**Datum:** 17. 11. 2026. **Role:** společný stavební blok variant C a D.

**Metoda:** SuperPoint najde výrazné body a vypočítá popis jejich okolí.
LightGlue hledá odpovídající body mezi dvěma obrázky a odhaduje jistotu shod.
Z počtu spolehlivých shod se získá podobnost pro 1-NN a average-link clustering.

**Parametry:** max. 256 bodů, delší strana 1024 px, všech 9 vrstev LightGlue,
jistota shody ≥0.65, padding vyřazený z attention i přiřazování. Modely jsou
předtrénované a nejsou dotrénované na mloky. Celá galerie, bez shortlistu.

**Výsledky v použitých pipeline:** C má ARI 0.3927 a 1-NN 32.74 %;
D má ARI 0.4891 a 1-NN 38.94 % na stejné validaci mloků. Samostatná správnost
bodových korespondencí měřena nebyla. CPU/GPU kontroly porovnaly výpočet s upstream.

Revize kódu: `5a650c444718caffc2669dc0094cde908f42dd73`.
Zdroje: [SuperPoint](https://arxiv.org/abs/1712.07629), [LightGlue](https://github.com/cvg/LightGlue),
[implementace projektu](../../salamander/local.py).
