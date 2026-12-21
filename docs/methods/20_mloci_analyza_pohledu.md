# 20 – Mloci a možnosti dotrénování podle pohledu

Analýza vstupních dat ze dne 2026-11-18 a návrh dvou trénovacích pokusů na RTX 5070 Ti.

| Část označených dat | Snímky | Jedinci | Jedinci shora i zprava | Dvojice shora–zprava stejného jedince |
|---|---:|---:|---:|---:|
| Trénovací galerie | 560 | 353 | 51 | 190 |
| Ladicí sada | 438 | 219 | 51 | 272 |
| Holdout | 390 | 214 | 55 | 208 |
| Celý označený train | 1 388 | 587 | 195 | 1 041 |

Počty dvojic jsou součty součinů počtu fotek shora a zprava po identitách v každé části. Galerie má 410 fotek shora, 148 zprava, jednu zespodu a jednu zleva. U 254 z 353 jedinců galerie je jediný snímek. `../../outputs/salamander_ablation/input_rows.csv`

Metoda D má na holdoutu ARI **0.489104**. Ze 113 známých dotazů vyřešila správnou první shodu 44krát při 71 dotazech s referencí stejného pohledu. Zbývajících 42 dotazů mělo jen reference jiného pohledu a správných prvních shod bylo nula. Z těchto 42 fotek bylo 39 zprava a 3 shora. [Výsledky podle pohledu](../METHODS_AND_RESULTS.md#vliv-pohledu)

## Chyby shlukování podle pohledu

U všech neuspořádaných dvojic 390 snímků holdoutu jsme porovnali shodu pravdivých identit se shodou výsledných clusterů metody D.

| Pohledy | Dvojice stejného jedince | Správně spojené dvojice | Podíl správně spojených | Chybně spojené dvojice různých jedinců |
|---|---:|---:|---:|---:|
| Shora–shora | 66 | 49 | 74,2 % | 8 |
| Zprava–zprava | 154 | 89 | 57,8 % | 10 |
| Shora–zprava | 208 | 7 | 3,4 % | 0 |

Z 283 dvojic stejného jedince rozdělených do různých shluků jich 201 (71,0 %) připadá na kombinaci shora–zprava. U jedinců mimo galerii metoda spojila jen 4 ze 195 takových dvojic. Jde o diagnostiku existujících predikcí. `../../outputs/salamander_ablation/D_spots_local_holdout.csv`

V soutěžním testu mají mloci 391 snímků shora, 296 zprava a dva zleva. Orientace je k dispozici v metadatech. Pro kandidáta zaměřeného na kombinaci pohledů vyhodnotíme počet správných i chybných nových propojení a celkový ARI. `../../outputs/salamander_ablation/input_rows.csv`

## Částečné dotrénování LightGlue

Zamrazit SuperPoint a dotrénovat poslední 2–3 bloky LightGlue a finální přiřazovací vrstvu pro žluté vzory. Dvojice vyrábět z 560 galerijních fotek známou transformací, která dává pravdivé korespondence bodů. Mírné rotace, změna měřítka a deformace mohou zlepšit párování skvrn, které jsou vidět na obou fotkách. Pro pilot použít 256 bodů, jednu dvojici na krok dopředného průchodu, akumulaci gradientů a nejprve změřit paměť. [Trénink LightGlue u rysů](18_rysi_lightglue_finetune.md) · [Glue Factory](https://github.com/cvg/glue-factory#training)

## Učení podobnosti mezi pohledy

Zamrazit předtrénovaný DINOv2 ViT-S/14 a na SAM RGB výřezech natrénovat malou projekční hlavu. Využít skutečné dvojice shora–zprava stejného jedince a negativní dvojice různých jedinců ve stejných kombinacích pohledů. Zvlášť srovnat první shodu u 42 dotazů s referencí jiného pohledu a celkový ARI. Příbuzný experiment na AnimalCLEF26 s ConvNeXt-Small a pseudoštítky přidal v celkovém soukromém skóre 0.0006. [DINOv2](https://github.com/facebookresearch/dinov2/blob/main/MODEL_CARD.md) · [Experiment na AnimalCLEF26](https://clef-staging.pages.dev/paper372.pdf)

Oba pokusy ladí parametry na 438 ladicích snímcích a výsledky srovnají s metodou D na 390 holdout snímcích. Při změně přesnosti LightGlue se porovnají původní a dotrénované váhy ve stejné numerické přesnosti. Při první kontrole hlásila RTX 5070 Ti 16 303 MiB celkem a 495 MiB volné VRAM.

Projekce DINOv2 byla následně natrénována. Nejlepší holdout ARI z těchto variant zůstává u metody D. [Výsledek experimentu 21](21_mloci_dinov2_mezi_pohledy.md)
