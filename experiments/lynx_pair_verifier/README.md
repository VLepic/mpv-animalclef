# 43 – Párové ověření rysů napříč pohledy

Na stejném holdoutu jako v experimentu 42 zvýšil kosinus MiewID s prahem z kalibrace rysí ARI z **0,37264 na 0,41685**. Naučená logistická regrese dosáhla původních **0,37264**. Vyhledávání v obou případech vrací sjednocení 12 nejbližších sousedů každé fotografie bez omezení na bok. [Audit kandidátů](../lynx_candidate_audit/README.md)

## Rozdělení a kalibrace

| Část | Snímky | Identity | Kandidátní páry | Páry stejného rysa |
|---|---:|---:|---:|---:|
| Trénink | 407 | 15 | 3 573 | 2 739 |
| Kalibrace | 239 | 13 | 2 049 | 1 334 |
| Holdout | 384 | 36 | 3 432 | 1 911 |

Pro nový model jsou všechny tři množiny identit disjunktní. Identity z původní role tuning mimo holdout dělíme střídavě podle počtu fotek. Kalibrace používá pouze fotografie z tuning, trénink navíc využívá galerijní snímky identit mimo kalibraci a holdout. Embeddingy jsou zmrazené. Původní MiewID byl dotrénovaný na galerii a ta obsahuje i některé identity holdoutu. `split.csv`

Logistická regrese používá pro každý ze tří encoderů (galerijně dotrénovaný MiewID, původní MiewID, MegaDescriptor-DINOv2) kosinus, odstup od 12. souseda, horší pořadí z obou směrů a počet společných sousedů. Přidává čtyři příznaky pohledu. Standardizace i regrese se učí pouze na tréninku. Kontrolou je samotný kosinus dotrénovaného MiewID. Pro každý postup zvlášť bereme nejnižší práh s alespoň 20 přijatými kandidáty a alespoň 99% přesností na kalibraci. Na hotové shluky LightGlue + HardNet 10× pak aplikujeme stejný jediný průchod sestupně podle skóre. Každý původní shluk se smí spojit nejvýše jednou. `model.json` · [Implementace](run.py)

## Holdout

| Postup | Správné / chybné páry nad prahem na kalibraci | Správné / chybné páry nad prahem na holdoutu | Sloučení shluků | Nové správné / chybné páry po sloučení | Rysí ARI |
|---|---:|---:|---:|---:|---:|
| Výchozí LightGlue + HardNet 10× | — | — | — | — | 0,37264 |
| Kosinus MiewID ≥ 0,550836 (zaokrouhleno) | 194 / 1 | 372 / 0 | 3 | 543 / 0 | **0,41685** |
| Logistická regrese ≥ 5,541435 (rozhodovací skóre) | 117 / 1 | 260 / 0 | 0 | 0 / 0 | 0,37264 |

Všech 260 přijatých dvojic regrese už sdílelo výchozí shluk. U kosinu pět přijatých kandidátů překročilo hranici dvou shluků, tři se použily ke sloučení. Plocha pod křivkou přesnost–úplnost měřená jako average precision vyšla 0,89567 pro kosinus a 0,87572 pro regresi. Z párů s nejméně jedním neurčeným pohledem prošlo u kosinu 181 správných a 0 chybných, u regrese 145 správných a 0 chybných.

Všech 543 nově spoluzařazených párů zahrnuje alespoň jeden neurčený pohled. Z nich 542 připadá na rysa 05 a jeden na rysa 07. Po vynechání dvou nejčastějších rysů 05 a 62 z hotových predikcí se ARI změnilo jen z 0,44902 na 0,45028. `pairs.csv` · `predictions.csv` · `metrics.json`

## Dopad na soutěžní data

Na 946 rysích fotkách ze současného nejlepšího CSV (58825368) mají oba postupy 8 313 kandidátů a 269 výchozích shluků. Kosinus by provedl 18 sloučení a přidal 7 253 vztahů. Z toho 4 185 plyne z jediné hrany mezi skupinami o 93 a 45 fotkách (snímky 707 a 3021). Regrese by provedla 6 sloučení se 157 novými vztahy. Správnost soutěžních spojů neznáme. Pokus proběhl lokálně. `test_merges.csv`

Před rozhodnutím o odevzdání dává smysl nejdřív prověřit největší sloučení. Další kalibraci lze zaměřit přímo na páry mezi různými výchozími shluky a u velkých skupin vyhodnotit, zda návrh podporuje více různých fotek z obou stran.

## Reprodukce

Z kořene workspace s archivovanými vahami HSU a původními fotografiemi:

```bash
OPENBLAS_NUM_THREADS=1 python -m experiments.lynx_pair_verifier.features
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m experiments.lynx_pair_verifier.run
```

### Podpora největších spojení

Pro každé navržené sloučení jsme z top 12 kandidátů spočítali dvojice nad zmrazeným kosinovým prahem a maximální počet takových dvojic bez společné fotografie (maximální párování v bipartitním grafu). Pro čtyři největší soutěžní spoje vyšlo postupně 4 ze 6, 5 ze 16, 2 ze 4 a 2 z 5 dvojic bez společné fotografie. Tato čtyři sloučení představují 6 961 ze 7 253 nových vztahů. U všech tří správných sloučení na holdoutu má maximální párování velikost jedna. Dodatečný filtr na dvě různé dvojice by tedy vyřadil celý naměřený lokální zisk. Více různých fotek podporuje veřejný test původní kosinové varianty, skutečné identity soutěžních skupin jsou skryté. `test_cosine_support.csv` · `holdout_cosine_support.csv`

Odevzdání 58856843 dosáhlo veřejného ARI **0.59733** (-0.01215 proti 0,60948). [Ověření souboru a skóre](competition/kaggle_result.json)

Odevzdání 58856843 dosáhlo veřejného ARI **0.59733** (-0.01215 proti 0,60948). [Ověření souboru a skóre](competition/kaggle_result.json)
