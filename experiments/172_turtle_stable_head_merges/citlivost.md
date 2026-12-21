# Kolik želvích změn zachytí výběr fotografií nebo celých dnů

Kandidát `fixed_one_day` přidává před sezónním krokem 75 celkem 23 soutěžních párů ze šesti dnů. Po kroku 75 přidává 22 párů z pěti dnů. V náhodné polovině z 500 soutěžních fotografií bylo vidět v průměru 5,63, respektive 5,39 změněného páru. Při výběru poloviny z 36 fotografických dnů vzrostl průměr na 11,50 a 11,00 páru, protože obě fotky každé změny pocházejí ze stejného dne. Správnost soutěžních párů i skutečné rozdělení fotek mezi veřejnou a soukromou část jsou neznámé. `subset_sensitivity.csv`

| Způsob výběru | Podíl | Průměr viditelných párů před 75 | Výběry bez změny před 75 | Průměr viditelných párů po 75 | Výběry bez změny po 75 |
|---|---:|---:|---:|---:|---:|
| Fotografie | 25 % | 1,37 | 29,9 % | 1,29 | 32,8 % |
| Fotografie | 50 % | 5,63 | 0,8 % | 5,39 | 1,0 % |
| Fotografie | 75 % | 12,86 | 0,0 % | 12,26 | 0,0 % |
| Celé dny | 25 % | 5,63 | 16,0 % | 5,39 | 23,4 % |
| Celé dny | 50 % | 11,50 | 0,8 % | 11,00 | 2,1 % |
| Celé dny | 75 % | 17,38 | 0,0 % | 16,61 | 0,0 % |

## Dopad na dvou označených sadách

Každá buňka uvádí medián změny želvího ARI vydělené čtyřmi a vedle něj podíl výběrů s kladnou změnou. Na úplných 500 fotkách vyšly změny před krokem 75 v sadách A/B **+0,002928 a +0,001524**, po něm **+0,001783 a +0,000078**. Na sadě B po 75 se opravily dva páry jediného dne. Při náhodném výběru poloviny fotek se přírůstek skóre projevil v 35,7 % výběrů, při výběru poloviny dnů v 50,0 %. Ve všech měřeních na označených snímcích byl zbývající podíl výběrů se změnou nulovou. [Výsledky na celých sadách](extra_evaluation.csv) · `subset_sensitivity.csv`

| Způsob výběru | Podíl | A před 75 | A po 75 | B před 75 | B po 75 |
|---|---:|---:|---:|---:|---:|
| Fotografie | 25 % | +0,002626 · 89,8 % | +0,001331 · 80,7 % | +0,001208 · 68,9 % | 0 · 10,4 % |
| Fotografie | 50 % | +0,002822 · 99,8 % | +0,001677 · 99,2 % | +0,001396 · 96,9 % | 0 · 35,7 % |
| Fotografie | 75 % | +0,002945 · 100 % | +0,001779 · 100 % | +0,001500 · 100 % | +0,000071 · 68,6 % |
| Celé dny | 25 % | +0,001222 · 66,8 % | 0 · 42,0 % | 0 · 43,8 % | 0 · 24,0 % |
| Celé dny | 50 % | +0,004426 · 95,5 % | +0,001845 · 74,4 % | +0,001607 · 77,1 % | +0,000072 · 50,0 % |
| Celé dny | 75 % | +0,003928 · 99,8 % | +0,002536 · 94,5 % | +0,002233 · 94,3 % | +0,000114 · 76,0 % |

Pro každý panel a způsob výběru jsme použili 256 náhodných permutací bez opakování. Z každé jsme vzali přední i zadní část, takže každá velikost má 512 měření včetně všech výběrů bez zásahu. Obě varianty základu používají totožné výběry. U fotek měříme vždy přesně 125, 250 a 375 snímků. U dnů vybíráme 25, 50 nebo 75 % různých kalendářních dat s přesností na jeden den a započítáme všechny jejich fotky. V soutěžní sadě tak například prostředních 90 % výběrů poloviny dnů mělo mezi 200 a 300 fotkami. Sada A zahrnuje 64 různých dnů a sada B 65. Výběry se překrývají, uvedené četnosti popisují simulaci na těchto pevných panelech.

Pár počítáme, pouze když výběr obsahuje oba snímky. Predikce přebíráme z úplného panelu před změnou a po ní, přesný seznam přidaných párů ověřujeme proti archivu 172. Na označených podmnožinách přepočítáváme obě ARI znovu jen pro vybrané fotky. Dělení čtyřmi odpovídá průměru čtyř druhových ARI podle organizátorů původního AnimalCLEF. Výpočet reprodukuje příkaz `python -m experiments.turtle_head_subset_sensitivity` z kořene projektu. [Výpočet](../turtle_head_subset_sensitivity.py) · `subset_draws.csv.gz` · [Agregace z pokusu 157](../157_species_mean_ari/README.md)
