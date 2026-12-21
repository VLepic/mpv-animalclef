# 40 – Párové MLP nad embeddingy želv a mloků

24. 11. 2026. Porovnáváme, zda lze při rozhodování o spojení dvou shluků využít více informace z globálních embeddingů a ze shod na těle zvířete. U želv je kontrolou HardNet 6× použitý v odevzdání 58823759 (veřejné ARI 0,60873). U mloků porovnáváme místní variantu 10×. [Experiment 39](39_mloci_zelvy_hardnet.md)

## Varianty a rozhodovací pravidlo

Kandidáty tvoří dvojice, kde alespoň jednu fotku navrhne druhá mezi svými 12 nejbližšími sousedy podle MiewID. U želv bereme všechny pohledy, stejně jako při soutěžním exportu. U mloků používáme stejný známý pohled podle experimentu 39. Negativní příklady tedy tvoří skutečné, vizuálně podobné záměny z užšího výběru. Všechny metody uvnitř jednoho druhu dostávají totožné páry. Výpočet ověřuje shodu výchozích shluků HardNetu na holdoutu až na názvy skupin.

- **A – devět párových příznaků.** Kosiny MiewID a DINOv2, počet shod SIFT + LightGlue a pro každou ze dvou velikostí HardNetu tři veličiny. Jsou to prostorové skóre z pokusu 39, počet geometricky potvrzených bodů a menší z ploch jejich konvexních obalů na obou fotkách, normalizovaná plochou 512 × 512. Při chybějících shodách mají lokální příznaky nulu.
- **B – A a úplné embeddingy.** Pro L2-normalizované MiewID (2 152 souřadnic) a DINOv2 (1 024) přidáváme absolutní rozdíl a součin po souřadnicích. Vstup má 6 361 příznaků a nezávisí na pořadí fotek.
- **B32 – A a zmenšené embeddingy.** Před stejným porovnáním po souřadnicích promítneme každý encoder samostatně do 32 hlavních komponent. PCA se učí jen z tréninkových snímků. Výsledkem je 137 párových příznaků.

Pro každou variantu fitujeme logistickou regresi (C = 1, vyvážené třídy) a MLP s jedinou skrytou vrstvou o 32 neuronech a ReLU. MLP běží 30 epoch, dávka 128, AdamW s krokem 0,001 a weight decay 0,01. Ztráta váží pozitivní příklady poměrem počtu negativních ku pozitivním v tréninku. Skóre počtů a pokrytí transformujeme logaritmem. Vstupy standardizujeme podle tréninku a omezíme na ±8 směrodatných odchylek. Seed je 40. [Sestavení příznaků](../../experiments/pair_mlp/features.py) · [Trénink a vyhodnocení](../../experiments/pair_mlp/fit.py)

Pro každý model je práh těsně nad nejsilnějším chybným kandidátem na kalibraci. Volbu modelu z naučených variant určuje předem maximální average precision (AP) na kalibraci. Holdout slouží k vyhodnocení. Trénink, kalibrace a hodnocení rerankeru mají disjunktní identity. Původní encodery a starší galerie odpovídají předchozí soutěžní pipeline. Holdout je stejný jako v předchozích pokusech a v projektu byl vyhodnocen opakovaně.

Primárně porovnáváme, jak si reranker a HardNet vedou při jednom průchodu nad stejnými výchozími shluky z pokusu 39. Spojení postupují sestupně podle párového skóre a původní shluk se může sloučit nejvýše jednou. Samostatně zkoušíme další průchod nad hotovými shluky HardNetu včetně kontrolního opakování samotného HardNetu. Evidujeme všechny nové správně a chybně spoluzařazené dvojice včetně těch vzniklých nepřímo. AP měří pořadí přímých kandidátů.

## Výsledky

| Druh a rozdělení | Fotky | Identity | Kandidátní dvojice | Stejný jedinec |
|---|---:|---:|---:|---:|
| Želvy, trénink | 768 | 103 | 5595 | 2801 |
| Želvy, kalibrace | 384 | 64 | 2871 | 990 |
| Želvy, holdout | 384 | 37 | 3019 | 1933 |
| Mloci, trénink | 209 | 173 | 1767 | 38 |
| Mloci, kalibrace | 100 | 85 | 814 | 12 |
| Mloci, holdout | 384 | 208 | 3369 | 118 |

### Želvy

„Jeden průchod“ vychází ze shluků HSU s případnými dřívějšími druhovými opravami. Poslední dva sloupce ukazují výsledek přidání dalšího průchodu nad hotový HardNet. TP / FP jsou počty správných / chybných dvojic přidaných právě tímto dalším průchodem.

| Pravidlo | AP kalibrace | AP holdout | ARI jeden průchod | ARI po HardNetu | Nové TP / FP po HardNetu |
|---|---:|---:|---:|---:|---:|
| patch6 | 0,4941 | 0,7704 | 0,70225 | 0,75985 | 233 / 0 |
| miew_ft | 0,9428 | 0,9923 | 0,68898 | 0,80562 | 433 / 0 |
| dino | 0,3871 | 0,7111 | 0,57724 | 0,70225 | 0 / 0 |
| LR_A | 0,9434 | 0,9928 | 0,68766 | 0,75747 | 223 / 0 |
| MLP_A | 0,9447 | 0,9932 | 0,68898 | 0,80562 | 433 / 0 |
| LR_B | 0,9133 | 0,9887 | 0,74208 | 0,83183 | 554 / 0 |
| MLP_B | 0,9265 | 0,9913 | 0,73227 | 0,81097 | 559 / 144 |
| LR_B32 | 0,9227 | 0,9882 | 0,72533 | 0,82693 | 531 / 0 |
| MLP_B32 | 0,9116 | 0,9856 | 0,71502 | 0,81592 | 537 / 80 |

Na kalibraci zvítězilo MLP A. Na holdoutu přidalo nad hotový HardNet 433 správných dvojic bez chyby. Samotný kosinus MiewID vytvořil přesně stejné shluky. Druhý průchod HardNetem bez dalšího modelu přidal 233 správných dvojic, takže část zisku přináší už možnost znovu slučovat skupiny.

Nejvyšší ARI na holdoutu měla logistická regrese B nad plnými embeddingy. V prvním průchodu přidala k původním shlukům 604 správných dvojic bez chyby. Při použití jako další průchod nad HardNetem přidala 554 správných dvojic bez chyby u pěti identit. Na želvu t213 připadlo 345 z nich. U 196 snímků 13 identit zcela nepřítomných v původní galerii stouplo ARI z 0,5950 (HardNet) na 0,7777 (HardNet a regrese B, zaokrouhleno). Vyhodnocujeme podmnožinu hotových predikcí. Plné MLP B v druhém průchodu přidalo také 144 chybných dvojic. Výběr regrese B podle shlukového ARI je dodatečné pozorování na holdoutu.

Při čistě diagnostickém srovnání pořadí na holdoutu měla regrese B 1 516 správných přímých párů nad nejsilnějším chybným párem. U MLP B to bylo 1 508, u samotného MiewID 1 491 a u HardNetu 509. Rozhodovací prahy ve výsledných shlucích používají pouze kalibraci. `../../experiments/pair_mlp/run/SeaTurtleID2022/metrics.json` · `../../experiments/pair_mlp/run/SeaTurtleID2022/partitions.csv` · `../../experiments/pair_mlp/run/SeaTurtleID2022/gallery_audit.json`

### Mloci

„Jeden průchod“ vychází ze shluků HSU s případnými dřívějšími druhovými opravami. Poslední dva sloupce ukazují výsledek přidání dalšího průchodu nad hotový HardNet. TP / FP jsou počty správných / chybných dvojic přidaných právě tímto dalším průchodem.

| Pravidlo | AP kalibrace | AP holdout | ARI jeden průchod | ARI po HardNetu | Nové TP / FP po HardNetu |
|---|---:|---:|---:|---:|---:|
| patch10 | 0,5592 | 0,8560 | 0,48190 | 0,48190 | 0 / 0 |
| miew_ft | 0,5307 | 0,4624 | 0,45059 | 0,46898 | 0 / 20 |
| dino | 0,0228 | 0,0338 | 0,45120 | 0,46961 | 0 / 19 |
| LR_A | 0,6504 | 0,7527 | 0,46647 | 0,46647 | 0 / 24 |
| MLP_A | 0,6493 | 0,8673 | 0,44056 | 0,44056 | 0 / 68 |
| LR_B | 0,6450 | 0,8585 | 0,41919 | 0,43669 | 0 / 75 |
| MLP_B | 0,5806 | 0,4572 | 0,46317 | 0,48190 | 0 / 0 |
| LR_B32 | 0,7053 | 0,8729 | 0,44393 | 0,44393 | 0 / 62 |
| MLP_B32 | 0,6736 | 0,8588 | 0,42341 | 0,42341 | 0 / 100 |

Kalibrace měla jen 12 pozitivních párů. Vybrala regresi B32, která se na holdoutu zlepšila v párové AP proti HardNetu (0,8729 oproti 0,8560), ale při dalším slučování přidala 62 chybných dvojic a žádnou správnou. Plné MLP B nepřidalo nad HardNet žádný nový spoj. Pro mloky tento pokus nepřinesl lepší shluky. `../../experiments/pair_mlp/run/SalamanderID2025/metrics.json` · `../../experiments/pair_mlp/run/SalamanderID2025/partitions.csv`

## Interpretace a opakování

Na želvách mají plné embeddingy jako vstup do druhého průchodu hodnotu. Jako kandidáta pro další ověření bych vzal logistickou regresi B a jako levnou kontrolu samotný MiewID. Veřejné skóre této regrese jsme následně ověřili samostatným odevzdáním.

Při opakování se do adresáře každého druhu ukládají skóre všech párů, váhy MLP, scaler, případná PCA, model regrese a predikce po fotkách. Kontrola přepočítává ARI a počty přidaných dvojic z uložených shluků. [Kontrolní skript](../../experiments/pair_mlp/audit.py)

```bash
cd /workspace
export PYTHONPATH=/workspace:/workspace/models/lightglue_dependencies
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
python -m experiments.pair_mlp.features
python -m experiments.pair_mlp.fit
python -m experiments.pair_mlp.audit
```

## Soutěžní ověření želví regrese

Odevzdání **58824661** získalo veřejné ARI **0,60106**, tedy **−0,00767** proti výchozímu odevzdání 58823759 (0,60873). Jedinou změnou byl druhý průchod želví logistické regrese B nad shluky HardNetu 6×. Skóre z uloženého modelu i jeho výsledné shluky jsme při exportu ověřili na stejném holdoutu. Na soutěžních fotkách jsme použili stejný kalibrační práh 8,35053 a 3 901 kandidátních párů napříč pohledy. Ze 185 želvích shluků zůstalo 178, změnilo se 36 řádků a přibylo 149 dvojic zařazených do společného shluku. Kontrola potvrdila zachování všech 1 909 řádků ostatních druhů a pořadí všech 2 409 ID. Kaggle zpracovalo odevzdání s prázdnou poznámkou. SHA256 zpětně staženého souboru odpovídá místnímu CSV. Jako nejlepší soutěžní základ zůstává odevzdání 58823759. `../../experiments/pair_mlp/run/SeaTurtleID2022/test/submission_turtle_lr_b.csv` · [Výsledek na Kaggle](../../experiments/pair_mlp/run/SeaTurtleID2022/test/kaggle_result.json) · [Export](../../experiments/pair_mlp/export_turtle.py)
