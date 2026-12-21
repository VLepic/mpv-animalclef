# Malá sloučení rysích skupin podle dvou obrazových modelů

Malá sloučení zvýšila rysí ARI na obou úplných sadách i ve všech čtyřech směsích se soutěžními fotkami. Jejich přesnost mezi kalibrací a odloženými jedinci ale klesla z **108/113 (95,6 %) na 114/163 (69,9 %)** různých přidaných vztahů. Na soutěži by přibylo 59 párů. Přísná kontrola navrhuje dva páry a má tři správná odložená potvrzení pouze u dvou rysů. Obě pravidla proto zůstávají lokálními predikcemi. `decision.json` · `local_main.csv` · `local_strict.csv`

| Odložená sada | Správné / hodnotitelné přidané páry hlavní metody | Změna druhového ARI hlavní metody vůči základu | Správné / hodnotitelné přidané páry přísné kontroly |
|---|---:|---:|---:|
| Úplná smíšená, 946 fotek | 48 / 58 | +0,00118 | 1 / 1 |
| Úplná s omezením počtu fotek na rysa, 946 fotek | 49 / 63 | +0,00168 | 2 / 2 |
| Jedinci mimo galerii, 546 fotek | 26 / 29 | +0,00088 | 1 / 1 |
| Samostatná populace A | 8 / 10 | +0,00029 | 0 / 0 |
| Samostatná populace B | 20 / 25 | +0,00135 | 0 / 0 |
| A s prvním soutěžním okolím | 6 / 10 | +0,00017 | 0 / 0 |
| A s druhým soutěžním okolím | 10 / 16 | +0,00032 | 0 / 0 |
| B s prvním soutěžním okolím | 38 / 40 | +0,00346 | 1 / 1 |
| B s druhým soutěžním okolím | 35 / 48 | +0,00289 | 1 / 1 |

Hlavní pravidlo spojilo na úplných sadách 32 a 37 dvojic celých skupin. Všechna nová přiřazení byla správná v 23 z 32 a 26 z 37 případů. Vůči metodě 84 činil zisk na těchto sadách +0,00103 a +0,00180, vůči celému modelu 135 ztráta −0,00840 a −0,01169. Správná odložená přiřazení pocházela od 22 rysů. Nejčastější rys představoval 26,3 % správných párů. Čtyři směsi opakují dvě označené populace po 460 fotkách a dvě různá okolí po 486 soutěžních fotkách. Ve směsi se skórují jen známé fotky. `evaluation.csv` · `added_pairs.csv.gz` · [Složení směsí](../164_lynx_mixed_neighbours/README.md)

## Soutěžní změny

Rysí základ z odevzdání 59720272 má 269 skupin. MiewID 135 navrhl 2 084 malých dvojic způsobilých ke sloučení. Hlavní pravidlo při prahu 0,91 vybralo 34 disjunktních sloučení a přidalo 59 společných vztahů. Ve 21 případech se spojily dvě jednotlivé fotky, ve 12 jednotlivá fotka se skupinou a jednou dvě skupiny po dvou fotkách. Pouze čtyři z 59 vztahů již zavedla metoda 84. Po započtení všech porovnávaných návrhů 114 a reciprokých návrhů 117 se dvěma různými geometrickými hranami je 40 z 59 vztahů nových. Pokus 116 na soutěži reprodukoval geometrii 114. Obě finální rysí predikce se liší od všech 28 archivovaných potvrzených rozkladů zkontrolovaných při běhu. `test_overlap.csv` · `reproduction.csv`

Přísná kontrola při prahu 0,98 vybrala dvě dvojice samostatných soutěžních snímků. Fotky **221 a 2889** navrhl dříve tělový model v pokusu 114 a stejné spojení přidaly i dvě nové směsi, ve kterých byly oba snímky přítomny. Fotky **1182 a 1726** spojovala už lokální geometrie 114. Ve čtyřech směsích se oba snímky tohoto páru společně nevyskytly. Ani jeden pár nebyl přidán při veřejné remíze 84. Diagnostický práh 0,90 vedl ke stejnému soutěžnímu CSV jako přísné pravidlo 0,98 a na označených snímcích přidal čtyři různé správné páry tří rysů. Jde o předem určenou kontrolu s malým počtem případů. U hlavní metody bylo ve čtyřech směsích opět spojeno 13/21, 8/9, 9/21 a 7/9 dostupných párů plné soutěžní predikce, z toho 5, 1, 0 a 1 měla daná směs spojené už v základu. `test_pair_transfer.csv` · `calibration.csv`

## Výpočet

Každý návrh zachovává všechny původní skupiny a uvažuje pouze dvě celé skupiny uvnitř jedné skupiny 135. Obsahují nejvýše šest fotek každá a jejich spojení může přidat nejvýše 16 vztahů. U každé fotky jsme ověřili podporu nejlepšího snímku v protilehlé skupině a odstup od nejsilnějšího snímku ve všech třetích skupinách. Měřili jsme to v obou směrech samostatně pro pravděpodobnost MiewID 135 a maskovaný tělový embedding prostorově adaptovaného MegaDescriptoru 134. Skórování zahrnulo dostupné lokální shody LightGlue a HardNet, jejich pokrytí i orientaci. Přísná varianta vyžaduje kladný odstup a úplné pokrytí pro každou fotografii v obou obrazových modelech. Logistická regrese předpovídá správnost všech přidaných vztahů. Při shodě nejlepšího partnera na obou stranách provede jediné sloučení bez navazování. [Předem zapsaný protokol](protokol.md) · `group_model.joblib` · `proposals.csv.gz`

Původních 15 vývojových rysů posloužilo pro trénink, dalších 13 pro výběr prahu. Uvnitř každé z těchto populací se fotky ve čtyřech obměnách překrývají. S odloženými identitami jsou oba vývojové soubory disjunktní. Na kalibraci přísné pravidlo získalo tři správné páry tří rysů. U hlavního pravidla polovinu ze 108 různých správných kalibračních párů poskytl jeden jedinec. Ve všech 18 populacích jsme přesně obnovili původní rozklad 135 a soutěžní základ ověřili proti skutečnému CSV 59720272 včetně jeho SHA-256. [Původ MiewID](../135_lynx_masked_miew/README.md) · [Původ MegaDescriptoru](../134_lynx_spatial_lora/README.md) · [Potvrzení soutěžního základu](../107_salamander_density_repeats/odevzdani/kaggle_result.json) · [Skript](../lynx_verified_small_merges.py)

```bash
export PYTHONPATH=/workspace:/workspace/models/lightglue_dependencies
export TORCH_HOME=/config/home/.cache/torch OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
/opt/venv/bin/python -m experiments.lynx_verified_small_merges
```
