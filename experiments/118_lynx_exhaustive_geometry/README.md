# Přímé geometrické shody při úplném porovnání malých skupin

Z 14 833 soutěžních párů mimo původní výběr podle embeddingů a slovníku kresby mělo 55 dvojic dost bodů pro odhad geometrické transformace. Žádná nepřekročila pevný práh párové regrese z pokusu 114. Při úplném porovnání vzrostl počet vzájemně prvních návrhů skupin z 22 na 33. Po rozhodovacím prahu zůstalo stejných šest přijatých spojení se stejnými třinácti vztahy. Další soutěžní soubor jsme nevytvořili. `evaluation.csv` · `added_pairs.csv`

| Sada | Mimo původní výběr | Z toho s přímou geometrií | Z toho nad prahem |
|---|---:|---:|---:|
| Kalibrace na 13 jedincích | 7 726 | 81 | 0 |
| Smíšený panel 946 snímků | 23 405 | 149 | 0 |
| Původní holdout 384 snímků | 3 263 | 21 | 0 |
| Nový panel A | 3 856 | 31 | 0 |
| Nový panel B | 2 728 | 16 | 0 |
| Soutěž | 14 833 | 55 | 0 |

Na obou nových panelech jsme mezi přípustnými bočními fotografiemi potřebovali celkem 7 827 dvojic včetně vnitřních shod. U 6 550 už byly k dispozici změřené lokální příznaky. U zbývajících 1 277 jsme z obrazových deskriptorů nově spočítali geometrickou transformaci a její podporu. Na všech sedmi odložených sestavách se shodovaly veškeré výsledné vztahy s původním výběrem. Toto měření se týká přímého modelu a pevného prahu při slučování malých skupin stejného boku. `comparisons.json` · `decision.json` · [Protokol](protokol.md) · [Výpočet](../lynx_exhaustive_geometry.py)

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python -m experiments.lynx_exhaustive_geometry
```
