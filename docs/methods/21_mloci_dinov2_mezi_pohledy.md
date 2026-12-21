# 21 – Mloci a projekce DINOv2 mezi pohledy

Lokální experiment dokončen 18. 11. 2026. Cílem bylo propojit shluky stejného mloka vyfoceného shora a zprava.

## Trénink a výběr

Zamražený DINOv2 ViT-S/14 zpracoval SAM RGB výřezy doplněné černým okrajem na 336 × 336 px se zachovaným poměrem stran. Použili jsme L2 normalizovaný finální token CLS o 384 rozměrech. Běh zpracoval 1 388 označených snímků v FP32 na RTX 5070 Ti. Špička paměti alokované PyTorchem byla 292 MiB. [Váhy DINOv2](https://huggingface.co/facebook/dinov2-small/tree/ed25f3a31f01632728cabb09d1542f84ab7b0056) · `../../outputs/salamander_dinov2_cross_view/embedding_manifest.json`

Lineární projekce **384 → 128** má **49 152 parametrů** a učila se v CPU z již spočítaných embeddingů. Z galerie 560 snímků a 353 jedinců bylo k dispozici **190 pozitivních dvojic shora–zprava od 51 jedinců** a 60 490 negativních dvojic. Ztráta je obousměrná kontrastivní s více pozitivy na dotaz, teplotou 0.07, AdamW s LR 0.003, weight decay 0.01 a seedem 2026. Proběhlo 128 celodávkových kroků. Ladicí AP z vybraných checkpointů zvolila **32. epochu**. `../../outputs/salamander_dinov2_cross_view/training_history.csv` · `../../outputs/salamander_dinov2_cross_view/projection.pt`

Každá větev DINOv2 vychází ze shluků metody D s prahy 48 a 24 shod. Počítá kosinus normalizovaných průměrů embeddingů shluku a navrhuje vzájemně nejbližší dvojice jednopohledových shluků shora–zprava. Každý shluk může vstoupit do jediného spojení. Dvě různé přijaté galerijní identity se nikdy nespojí. Výběr prahu podle ARI proběhl mezi spojeními na 438 snímcích ladicí sady. Kontrolu tvoří metoda D a stejný postup s původními embeddingy bez projekce. Shoda splitu je ověřena pomocí SHA256.

## Lokální výsledky

| Varianta | Tuning ARI | Holdout ARI | ARI nových jedinců | Správně spojené dvojice napříč pohledy | Nové chybné dvojice napříč pohledy |
|---|---:|---:|---:|---:|---:|
| **D · žluté skvrny + SuperPoint/LightGlue** | **0.468147** | **0.489104** | **0.495305** | 7 ze 208 | 0 |
| D + zamražený DINOv2 | 0.466359 | 0.483292 | 0.491706 | 7 ze 208 | 7 |
| D + naučená projekce DINOv2 | 0.467549 | 0.481657 | 0.487278 | 7 ze 208 | 9 |

Prahy naučené na tuning byly 0.830497 pro samotné embeddingy a 0.642500 pro projekci. Na holdoutu spojily tři dvojice shluků bez projekce a jednu s projekcí. Všechna nová spojení byla chybná. U projekce vytvořilo jedno sloučení shluků devět nových dvojic různých jedinců. Všechny dřívější správné dvojice i seskupení uvnitř jednotlivých pohledů se zachovaly.

Samotné pořadí dvojic podle podobnosti se s projekcí na holdoutu mírně zlepšilo. AP u dvojic snímků shora–zprava vzrostla z **0.019060 na 0.024442**. U 42 známých dotazů s referencí pouze z opačného pohledu byla přesnost první shody **0 ze 42** u všech tří metod při vyhledávání mezi opačnými pohledy.

Na ladicí sadě i holdoutu zůstává nejlepší metoda D. Projekce snížila holdout ARI o **0.007447**. Pro kandidáta je k dispozici lokální validace. Případné odeslání na Kaggle čeká na schválení uživatele.

## Opakování a kontrola

Spuštění `python tools/run_salamander_cross_view.py` z adresáře `/workspace`. Opakování se stejnými vstupy využije uložené embeddingy. Z predikcí jsme znovu spočítali ARI i počty správných a chybných dvojic. Ověřili jsme načtení checkpointu a vyloučení soutěžních snímků z extrakce embeddingů. Změna holdout dat při syntetické kontrole neovlivnila trénink ani volbu epochy. Prošlo devět souvisejících regresních testů.

`../../outputs/salamander_dinov2_cross_view/metrics.json` · `../../outputs/salamander_dinov2_cross_view/comparison.csv` · `../../outputs/salamander_dinov2_cross_view/cluster_links.csv` · `../../outputs/salamander_dinov2_cross_view/verification.json`
