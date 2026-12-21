# 28 – Mloci, detail hlavy a částečný fine-tuning LightGlue

Na stejných 560 galerijních, 438 ladicích a 390 holdout snímcích jsme samostatně zkoušeli detail hlavy a dotrénování LightGlue. Kontrola reprodukovala holdout ARI metody D **0,489104**. Rozdělení má SHA256 `edf26cc6651bdb208509f2cc702dd8ac1eb029a612e2cb2ec6cea5e1129c0d03`. [Validační protokol](00_validace.md) · [Metoda D](05_D_spots_superpoint_lightglue.md)

## Detail hlavy vedle celého těla

SAM 3.1 hledal hlavu v původním výřezu těla pomocí textových promptů `head of fire salamander` a `salamander head`. Výřez omezil původní binární žlutou kresbu. U 637 snímků se použila maska hlavy, u 951 byl výřez odvozen z širšího konce podlouhlé siluety a 489 snímků mohlo využít pouze tělo. Nepoužité výřezy mají nulové skóre. V některých bočních snímcích už původní výřez znázorňuje převážně hlavu. `../../outputs/salamander_heads/crop_examples.jpg` · `../../outputs/salamander_heads/crops.json`

Detail hlavy používá stejné předtrénované SuperPoint a LightGlue jako D, do 256 bodů při delší straně 1024 px a počítá shody s jistotou alespoň 0,65. Pro 360 823 párů s body na obou stranách jsme spočítali shody v FP32. Původní pokus s AMP překročil odchylku 0,01 proti nativnímu LightGlue, proto jsme běh zopakovali v plné přesnosti. Skóre kombinace je maximum skóre těla a skóre hlavy násobeného váhou 0,50, 0,75 nebo 1,00. Ladicí ARI vybralo váhu **1,00**. `../../outputs/salamander_head_lightglue/metrics.json`

## Dotrénování posledních bloků

Zamrazili jsme SuperPoint a učili pouze bloky 6–8 a poslední přiřazovací vrstvu předtrénovaného LightGlue. Dvě epochy měly každá 560 syntetických dvojic výhradně z původní galerie. Homografie, zakrytí a fotometrické změny vytvářejí známé bodové korespondence. Pozitiva vyžadovala odchylku pod 3 px v obou směrech. Body mimo popředí a nejisté korespondence se vynechaly. Trénink použil vyváženou NLL, AdamW s LR až 0,00001, akumulaci čtyř dvojic a seed 2026. Trénovací NLL klesla z 0,4747 na 0,3998. Ladicí ARI vybralo první epochu. Hash zmražené části LightGlue i výstupní kontrola vah SuperPointu potvrzují jejich shodu před tréninkem a po něm. `../../outputs/salamander_head_lightglue/training.json` · `../../outputs/salamander_head_lightglue/selection.json` · `../../outputs/salamander_head_lightglue/epoch01.pt`

Dopad nových vah jsme měřili přepočtením párových skóre těla, u kterých mělo D alespoň šest shod. To zahrnulo 57 627 z 635 238 validačních párů a 231 ze 714 skutečných kladných párů na holdoutu při porovnání s galerií i uvnitř holdoutu. Ostatní páry mají uložený výsledek D. Kontrola s původními vahami ve FP32 používá přesně stejný výběr párů. `../../outputs/salamander_head_lightglue/metrics.json`

| Varianta | Tuning ARI | Holdout ARI | Správné / chybné spoje při stejném pohledu | Správné / chybné spoje mezi pohledy |
|---|---:|---:|---:|---:|
| **D, původní metoda** | 0,468147 | **0,489104** | 138 / 18 | 7 / 0 |
| Jen hlava | 0,215099 | 0,163641 | 39 / 7 | 0 / 0 |
| D + hlava | 0,473290 | 0,484939 | 138 / 23 | 7 / 0 |
| D, původní váhy ve FP32 na vybraných párech | 0,468147 | 0,488265 | 138 / 19 | 7 / 0 |
| D ve FP32 + hlava | 0,473290 | 0,480753 | 137 / 25 | 7 / 0 |
| Dotrénované LightGlue, první epocha | 0,478915 | 0,489138 | 139 / 20 | 7 / 1 |
| Dotrénované LightGlue + hlava, první epocha | **0,482097** | 0,485001 | 139 / 25 | 7 / 1 |

Kombinace hlavy a dotrénovaného matcheru vyhrála na tuningu. Na holdoutu byla o **0,004103 ARI** slabší než D a počet správných spojů mezi pohledy se nedostal nad 7 z 208. Dotrénované tělo bez hlavy dosáhlo při srovnatelné přesnosti zlepšení o **0,000873** proti původním vahám ve FP32 a o **0,000035** proti odevzdané D. První shoda u známých dotazů klesla z 38,94 % u D na 38,05 % u dotrénovaného těla a na 37,17 % po doplnění hlavy. Pro export jsme vzali kandidáta vybraného na tuningu pouze při zlepšení proti D také na holdoutu. Pro mloky tak zůstala vybraná původní metoda D. `../../outputs/salamander_head_lightglue/comparison.csv`

Lokální validační běh trval přibližně 12 minut 25 sekund na RTX 5070 Ti a všech 49 projektových testů prošlo. Rozsah přepočtu, jedna inicializace a opakované používání holdoutu omezují zobecnitelnost malých rozdílů.

```bash
PYTHONPATH=/workspace/models/sam3_runtime_dependencies /config/home/.venvs/sam3/bin/python tools/prepare_salamander_heads.py
PYTHONPATH=/workspace/models/lightglue_dependencies python tools/run_salamander_head_lightglue.py
PYTHONPATH=/workspace/models/lightglue_dependencies python tools/run_salamander_head_lightglue.py --export
```
