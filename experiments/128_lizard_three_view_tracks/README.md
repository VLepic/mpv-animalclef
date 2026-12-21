# Uzavřené stopy bodů na třech fotografiích

Při kalibraci jsme našli jednu trojici fotografií téže ještěrky. Deset ALIKED bodů mělo shodný protějšek přímou cestou i přes třetí fotku. Trojice přidala tři správné páry, všechny u téhož jedince. Na 274 odložených snímcích požadované pokrytí povrchu kůže nesplnila žádná trojice. V soutěži přitom měla tato podpora 70 párů a dva z nich ležely mimo současné skupiny. Pro převod těchto dvou párů do predikce chyběl přenositelný kalibrační práh. `triangles.csv` · `calibration.csv` · `decision.json`

| Sada a matcher | Trojice s geometrickou shodou na všech stranách | Trojice s dostatečnými uzavřenými stopami | Po zpřeházení bodů jedné strany |
|---|---:|---:|---:|
| Kalibrace, ALIKED | 73 | 1 | 0 |
| Kalibrace, SIFT | 0 | 0 | 0 |
| Odložené odchyty, ALIKED | 120 | 0 | 0 |
| Odložené odchyty, SIFT | 1 | 0 | 0 |
| Soutěž, ALIKED | 261 | 42 | 0 |
| Soutěž, SIFT | 71 | 28 | 0 |

Jediná SIFT trojice na odložených snímcích skutečně zachycovala stejného jedince a obsahovala 17 přesných uzavřených stop. V nejméně pokrytém obrázku však ležely pouze ve dvou částech trupu. Předem jsme požadovali nejméně tři různé části na každém zvířeti, aby rozhodnutí nestálo na jediném úseku kůže. V soutěži patřily oba nové ALIKED páry téže trojici. Jejich přímé skóre 4,53 bylo nižší než 6,12 u ověřené kalibrační trojice. Souhrnné počty dvojic deduplikují výskyt stejného páru ve více trojicích. `evaluation.csv` · `test_scores.csv.gz` · [Protokol](protokol.md) · [Výpočet](../lizard_three_view_tracks.py)

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python -m experiments.lizard_three_view_tracks
```
