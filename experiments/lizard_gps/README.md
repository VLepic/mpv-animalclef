# 47 – GPS při hledání dalších shod ještěrů

Výchozí ještěří graf HSU má 274 fotek, 213 skupin a 100 spoluzařazených párů. Použitelnou EXIF polohu má 181 fotek. Nové páry ověřujeme automaticky podle břišní kresby. Při ověřování používáme stejný postup jako v experimentu 33. Počet bodů SIFT nebo ALIKED uvnitř masky, které odpovídají společné transformaci, musí být alespoň 12, podíl konzistentních shod nejméně 50 % a jejich pokrytí nejméně 1,8 % obrazu. Pak porovnáme zarovnané vzory a vyžadujeme kosinus alespoň 0,50. Původní shluky zachováváme a slučujeme jen při podpoře všech párů přes hranici skupin. Tato kontrola projde u 30 ze 100 již spoluzařazených dvojic. Jde o poměr vůči predikci, pravé ještěří identity chybějí.

## Porovnání na 37 301 dosud nespojených dvojicích

Obrazové skóre vyjadřuje, nakolik dvojice splňuje nejpříznivější ze tří původních pravidel HSU pro počty shod obou matcherů. Hodnota 1 dosahuje prahu HSU. V první variantě přidáme bonus 0,30 × exp(−vzdálenost / 50 m), u chybějící GPS nulu. Ve druhé necháme ověřit každou dosud nespojenou dvojici do 50 m, včetně těch se slabým SIFT. Obrazové kontroly dostaly stejný počet kandidátů. Pořadí při shodném skóre určuje lexikografické pořadí dvojic ID.

| Výběr | Nových kandidátů | Prošlo kontrolou kresby | Nových párů po sloučení |
|---|---:|---:|---:|
| HSU skóre s bonusem za blízkost | 2 | 0 | 0 |
| Pouze HSU skóre, stejný počet kandidátů | 2 | 0 | 0 |
| Všechny dvojice do 50 m | 1 159 | 1 | 1 |
| Pouze HSU skóre, stejný počet kandidátů | 1 159 | 0 | 0 |
| Pouze pořadí podle ALIKED, stejný počet kandidátů | 1 159 | 1 | 1 |
| Všechny dosud nespojené dvojice | 37 301 | 1 | 1 |

Při úplné kontrole lze páry s méně než 12 body v obou matcherech okamžitě vyřadit. Všechny tři úspěšné varianty našly stejnou dvojici **15283 a 15422**. Fotografie vznikly 28. 5. a 2. 7. 2019 ve vzdálenosti 10,5 m podle EXIF. ALIKED našel 399 shod včetně 210 geometricky konzistentních uvnitř těla, SIFT pouze čtyři. Obě masky mají při registraci překryv 0,940 a kosinus kresby 0,514. Původní pravidla HSU vyžadují při silném ALIKED aspoň 20 shod SIFT. GPS umožnila kandidáta najít v 3,1 % dosud nespojených dvojic, stejně úspěšné bylo pořadí podle samotného ALIKED. V archivu není označená identita k potvrzení správnosti. `pairs.csv` · `metrics.json`

Připravené CSV vychází z veřejného výsledku 0,76675. Sloučení mění jeden řádek a počet ještěřích skupin klesá z 213 na 212. Ověřili jsme ID, pořadí, členství všech skupin a přesnou shodu ostatních druhů. Odevzdání 58882161 s prázdnou poznámkou získalo veřejné ARI **0,76448**. Jediné nové spojení snížilo skóre o **0,00227** proti základu 58881112. Zpětně stažené CSV se přesně shoduje s ověřeným exportem. [Potvrzení Kaggle](kaggle_result.json) `submission_lizard_gps.csv` · [Implementace](run.py)

Z kořene projektu lze experiment spustit příkazem `PYTHONPATH=/workspace:/workspace/models/lightglue_dependencies OPENBLAS_NUM_THREADS=1 python -m experiments.lizard_gps.run`.

## Citlivost na minimum shod SIFT

Na všech 37 401 párech jsme měnili minimum SIFT pouze ve větvi ALIKED ≥ 50. Větve ALIKED ≥ 45 se SIFT ≥ 35 a samotný SIFT ≥ 85 zůstaly aktivní. Pro každý práh jsme spočítali souvislé komponenty stejně jako v původním grafu HSU. Výsledek při 20 reprodukuje všechny původní páry. Tabulka měří změnu predikcí vůči této hodnotě. Pro samostatné prahy chybí lokální pravé identity i měření ARI z Kaggle. `sift_thresholds.csv`
