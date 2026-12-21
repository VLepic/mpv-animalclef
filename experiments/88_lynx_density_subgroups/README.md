# Rozdělení uvnitř původních shluků HDBSCAN

Při změnách minimální velikosti shluku se na soutěžních fotkách opakovalo 34 různých návrhů rozdělení ve 12 původních shlucích. Na dvou vývojových sadách nevyšel žádný práh s přenositelným přínosem. Jediný skutečný zásah v celé kalibraci zrušil 160 vztahů, z nichž jen pět bylo chybných. ARI této sady kleslo o 0,00247. `calibration.csv` · `thresholds.json` · `test_options.csv`

| Sada | Opakovaná rozdělení | Původní dotčené shluky | Rozdělení s většinou chybně spojených párů napříč částmi |
|---|---:|---:|---:|
| Vývojová trénovací | 25 | 4 | 2 |
| Vývojová kalibrační | 14 | 5 | 0 |
| Původní holdout | 7 | 4 | 1 |
| Celý panel 946 | 23 | 7 | 20 |
| Známí jedinci samostatně | 13 | 4 | 10 |
| Noví jedinci samostatně | 21 | 6 | 12 |
| Soutěž | 34 | 12 | neznámé |

Poslední sloupec používá známé identity pouze k následné diagnóze. Hodnotí samotné návrhy před obnovením ověřených přímých vazeb. Několik rozdělení může pocházet z jediné skupiny a některé panely sdílejí fotky. V každé sadě jsme obnovili původní HDBSCAN při původní konfiguraci a ověřili shodu celého výchozího grafu. Kalibrovaná pravidla vedla k původním výsledkům na všech sedmi sadách. Ukládáme jednotlivé návrhy, jejich obrazové členy i chráněná spojení pro opakování a navazující analýzu. `evaluation.csv` · `mixed_options.csv` · [Protokol](protokol.md) · [Výpočet](../lynx_density_subgroups.py)
