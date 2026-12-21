# 46 – GPS a pozadí u ještěrů

Pro 274 testovacích fotografií vzniklo 37 401 neuspořádaných dvojic. Porovnání používá jako referenci 100 dvojic ve shlucích odevzdání 58825368. Ještěří test postrádá označené identity, proto níže měříme soulad dvou signálů, nikoli přesnost identifikace.

GPS pole obsahuje 187 snímků. U šesti je poloha (0, 0), po vyloučení zbývá 181 snímků. Vzdálenost počítáme po zemském povrchu. Pro porovnání obrazového pozadí vyjímáme z fotky masku SAM rozšířenou o sedm pixelů na každou stranu a porovnáváme barevné histogramy Lab s 8 koši na kanál.

| Výběr | Celkem párů | Párů ve stejném predikovaném shluku |
|---|---:|---:|
| Všechny fotografie | 37 401 | 100 |
| Obě GPS platné | 16 290 | 44 |
| Vzdálenost nejvýše 50 m | 1 193 | 34 |
| Horní procento podobnosti barev pozadí | 375 | 6 |

Ze 44 dvojic ve stejném shluku s dostupnou polohou má 34 vzdálenost do 50 m. Medián je 16,9 m, maximum 256,9 m. Ve výběru do 50 m současný graf spojuje 2,85 % párů, mezi všemi páry se známou GPS 0,27 %. U podobného barevného pozadí je to 1,60 % oproti 0,27 % mezi všemi páry. Histogram může zachytit i barvu ruky a způsob fotografování.

Pro obrazovou diagnostiku vybíráme dosud nespojené dvojice do 50 m nebo v horním procentu podobnosti pozadí. Seřazení vychází z průměru percentilů počtu shod ALIKED a SIFT na těle. Výstup obsahuje příklady k rozboru a žádné ručně přiřazené identity. `review.csv` · `review.jpg` · [Reprodukce](run.py)

Pro soutěžní použití lze přidat vzdálenost jako měkkou podporu obrazové shody. Pravidla publikovaná pro kurzovou soutěž v Kaggle API (stránka foundational-rules) zakazují zahrnout do odevzdání informace z ručního označení či lidské předpovědi validačních nebo testovacích záznamů. [Pravidla soutěže](https://www.kaggle.com/competitions/animal-clef-26-zcu-fav/rules)
