# 24 – Mloci a vlastní párový transformer nad SuperPointem

Lokální experiment dokončen 18. 11. 2026. Vlastní transformer se učí skóre, zda dva snímky shora a zprava ukazují stejného mloka.

## Model a trénink

Vstupem jsou zmražené deskriptory a souřadnice až 256 bodů SuperPointu z binárního vzoru žlutých skvrn metody D. Souřadnice jsou centrované a dělené polovinou delší strany snímku. Dva bloky se šířkou 64 a čtyřmi attention hlavami porovnávají body nejprve uvnitř jednotlivých snímků a potom mezi snímky oběma směry. Vynechávají doplněné body. Sdílené váhy a symetrické spojení průměru a absolutního rozdílu sdružených reprezentací dávají jedno skóre pro dvojici. Model má **133 825 trénovatelných parametrů** a učí se od náhodné inicializace. [Kód modelu](../../salamander/spot_pair_transformer.py) · `../../outputs/salamander_spot_transformer/config.json`

Trénink přebírá přesně 190 skutečných dvojic a 1 048 těžkých negativů z původní galerie použité pro Qwen. Optimalizuje váženou binární cross entropy s AdamW, LR 0.0003, weight decay 0.02, batch 24, dropout 0.1 a seedem 2026. Z 12 epoch se checkpoint vybírá podle AP na původních 5 799 ladicích kandidátech. Nejlepší v deterministickém běhu byla **12. epocha** s AP 0.012119. `../../outputs/salamander_spot_transformer/training_history.csv` · `../../outputs/salamander_vlm_reranker/train_pairs.csv`

## Lokální výsledky

Zachovali jsme výběr zástupců a pravidlo vzájemně nejlepších spojení shluků jako v pokusu 23. Vedle původního shortlistu jsme ohodnotili všechny přípustné dvojice zástupců jednopohledových shluků shora–zprava. Bylo jich 21 764 na ladicí sadě a 18 979 na holdoutu. Prahy se vybíraly na ladicí sadě a následně se aplikovaly na stejných 390 holdout snímků jako v předchozích pokusech. `../../outputs/salamander_spot_transformer/selection.json`

| Varianta | Tuning ARI | Holdout ARI | Holdout AP kandidátů | Nové správné dvojice shora–zprava | Nové chybné dvojice |
|---|---:|---:|---:|---:|---:|
| **D · žluté skvrny + SuperPoint/LightGlue** | 0.468147 | **0.489104** | — | 0 | 0 |
| D + transformer, všech 18 979 párů | 0.466953 | 0.486596 | 0.004181 | 0 | 3 |
| D + transformer, stejných 5 443 kandidátů jako Qwen | **0.468993** | 0.483292 | 0.006649 | 0 | 7 |

Všechny přípustné hrany pokrývaly **196 z 201** správných dvojic, které metoda D nespojila. Původní shortlist pokrýval 82. Naučené skóre nepřidalo správnou dvojici ani při širším pokrytí. Přímé vyhledávání v galerii na 42 dotazech s referencí pouze z opačného pohledu našlo na prvním místě **1 ze 42** místo 0 u D. V top 20 zůstaly **2 ze 42** u obou.

## Reprodukce

Dva úvodní běhy s výchozím GPU backendem a stejným seedem daly pro variantu se všemi dvojicemi holdout ARI 0.485766 a 0.487429. Pro výsledky v tabulce jsou zapnuté deterministické algoritmy a vypnuté cuDNN SDPA. Dvě opakování této konfigurace dala shodný checkpoint i metriky. Samostatný přepočet potvrdil ARI, počty dvojic, shodu původních kandidátů Qwenu, symetrii skóre a ignorování paddingu. Po opětovném načtení checkpointu se skóre kontrolní dávky shodovalo až na zaokrouhlení při zápisu CSV. Prošlo devět souvisejících regresních testů.

Deterministický běh trval přibližně **15 sekund** na RTX 5070 Ti. Špička paměti alokované PyTorchem byla **405 MiB**. Z adresáře `/workspace` jej zopakuje `python tools/run_salamander_spot_transformer.py`. Výsledky pocházejí z místní validace. `../../outputs/salamander_spot_transformer/model.pt` · `../../outputs/salamander_spot_transformer/metrics.json` · `../../outputs/salamander_spot_transformer/comparison.csv` · `../../outputs/salamander_spot_transformer/verification.json`
