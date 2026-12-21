# 50 – Dotrénování MiewID pro mločí pohled shora a zprava

V obrazové větvi za 0,60948 jsme zkoušeli získat spojení mezi fotkami stejného mloka z různých pohledů. Na 384 odložených fotkách 208 jedinců jsme vycházeli ze shluků po rozdělení podle kresby v experimentu 49. Chybí v nich 258 skutečných dvojic, z toho 204 shora–zprava. Každé fotce povolujeme 12 kandidátů. Shoda se počítá, navrhne-li ji alespoň jedna ze dvou fotek. [Audit před experimentem](../salamander_unordered/audit_pohledu.md) · `../salamander_unordered/holdout.csv`

## Trénink a výběr

Rozdělení podle jedinců je stejné jako v experimentu 49. Trénovací část obsahuje 338 fotek 190 jedinců. U 36 z nich máme oba pohledy a celkem 166 skutečných párů shora–zprava. Kalibrace obsahuje 332 fotek dalších 189 jedinců, 34 s oběma pohledy a 138 páry. Předtrénované obecné váhy MiewID sloužily jako společný výchozí bod nových modelů. Jejich vlastní dotrénování a výběr checkpointu jsou oddělené od všech 208 identit holdoutu. Archivní embedding použitý ve výchozích shlucích, srovnávací variantě a k doplnění volných míst v seznamu kandidátů pochází z dřívějšího tréninku, v jehož galerii bylo zastoupeno 95 z těchto 208 identit. `../salamander_unordered/split.csv`

Na RTX 5070 Ti jsme použili obrazy 512 × 512 px. Pro zmrazený MiewID jsme vyzkoušeli reziduální projekci 2152 → 128 → 2152 s 550 912 parametry. U druhé varianty jsme dotrénovali poslední skupinu bloků MiewID s 38 493 614 parametry a ponechali fixní statistiky normalizace. Vstup do poslední skupiny jsme spočítali jednou na fotku. Shodu tohoto rozděleného průchodu s původním modelem kontroluje skript. [Trénovací skript](train.py)

V každém kroku jsme vybrali osm různých jedinců s oběma pohledy a pro každého jednu pozitivní dvojici. Ke každému dotazu v obou směrech jsme přidali fotku jiné identity z dvanácti nejbližších opačného pohledu ve zmrazeném modelu. Optimalizovali jsme obousměrnou kontrastivní ztrátu s teplotou 0,07. AdamW běžel šest epoch po dvanácti krocích. Learning rate byl 0,0003 pro projekci a 0,00005 pro poslední skupinu bloků. Podle AP přes všechny dvojice shora–zprava na kalibraci jsme vybrali šestou epochu projekce a třetí epochu bloků. Šlo o jeden trénovací seed. `training.csv`

## Vyhledání kandidátů

U základní varianty vybíráme všech 12 fotek původní kombinací MiewID a MegaDescriptoru. U dalších variant má šest míst přednostně opačný pohled podle zkoumaného skóre, zbývající místa doplňuje původní kombinace ze všech pohledů. Když snímek nemá pohled shora nebo zprava, všechna místa vybere původní kombinace. Sloupec AP hodnotí pořadí všech 35 568 dvojic shora–zprava na holdoutu, mezi nimiž je 208 správných shod. Další dva sloupce počítají jen skutečné páry dosud rozdělené výchozími shluky.

| Skóre pro vyhledání | Vyhrazená místa z 12 | AP shora–zprava | Nalezeno z 204 chybějících shora–zprava | Nalezeno z 258 chybějících celkem |
|---|---:|---:|---:|---:|
| Původní kombinace embeddingů | 0 | 0,02239 | 0 | 4 |
| Původní kombinace embeddingů | 6 | 0,02239 | **19** | **21** |
| Obecný zmrazený MiewID | 6 | 0,02044 | 10 | 12 |
| MiewID + naučená projekce | 6 | **0,02278** | 15 | 17 |
| MiewID s dotrénovanými posledními bloky | 6 | 0,02097 | 14 | 16 |

## Spojení shluků a ARI

Pro spojení vyžadujeme, aby dvojice byla vzájemně nejbližší mezi snímky opačného pohledu a patřila mezi kandidáty. Přednost má dvojice s největším náskokem před dalšími sousedy. Kalibrační pravidlo vyžaduje alespoň tři přijaté páry a alespoň 95 % z nich správných. Na kalibraci bylo mezi všemi vzájemně nejlepšími kandidáty správných nejvýše dva u kteréhokoli modelu. Všechny varianty proto zachovaly **ARI 0,46382, 170 správně a 131 chybně spojených dvojic**.

V doplňkové kontrole jsme pustili tři nejlépe hodnocené návrhy mezi různými výchozími shluky bez prahu. Jeden původní shluk lze použít jen v jednom spojení. Původní kombinace s vyhrazenými místy přidala 0 správných a 18 chybných vztahů, projekce 0 a 55, dotrénované bloky 0 a 29. U dotrénovaných bloků prošla dvě sloučení a ARI kleslo na 0,44574. Počet vztahů zahrnuje všechny fotky dotčených shluků. `evaluation.csv` · `decisions.csv` · [Vyhodnocovací skript](evaluate.py)

Pro další pokusy má smysl ponechat šest vyhrazených míst jako zdroj kandidátů pro nezávislé ověření. Přínos do čistých shluků se v tomto běhu neprokázal. Výsledky pocházejí z opakovaně používaného holdoutu. Větev s pořadím exportu a Kaggle jsme v tomto experimentu netestovali.

Z kořene projektu lze výpočet zopakovat dvěma příkazy.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m experiments.salamander_crossview_miew.train
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m experiments.salamander_crossview_miew.evaluate
```
