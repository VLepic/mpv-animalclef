# Malá rysí sloučení podle skutečné metriky a na dvou nových sestavách

**Hlavní pravidlo 185 splnilo předem zapsané podmínky pro odevzdání.** Ke skutečnému základu 59720272 přidává 59 párových vztahů ve 34 malých rysích sloučeních. Na dvou nově sestavených populacích bylo správných **38 z 38 a 28 z 31** hodnotitelných párů. Rysí ARI v nich vzrostlo o **0,00187 a 0,00323**. Na dvou dřívějších úplných panelech získalo 0,00118 a 0,00168. Soutěžní CSV se po bytech shoduje s hlavní predikcí uloženou už před tímto pokusem. `rysi_mala_slouceni_overena_miew_a_megadescriptorem.csv` · `manifest.json` · `decision.json` · [Původní pokus 185](../185_lynx_verified_small_merges/README.md)

| Základ hodnocení | Správné / přidané hodnotitelné páry | Potřebný podíl správných pro kladný zisk | Změna rysího ARI | Změna v průměru čtyř druhů | Nejnižší změna rysího ARI po vynechání jedince |
|---|---:|---:|---:|---:|---:|
| Úplný smíšený panel 946 | 48 / 58 | 22,4 % | +0,001184 | +0,000296 | +0,000800 |
| Úplný zastropovaný panel 946 | 49 / 63 | 18,6 % | +0,001679 | +0,000420 | +0,001122 |
| Nová směs A, 420 známých z 946 | 38 / 38 | 34,8 % | +0,001872 | +0,000468 | +0,001283 |
| Nová směs B, 420 známých z 946 | 28 / 31 | 22,2 % | +0,003229 | +0,000807 | +0,001677 |

Při započtení každého vztahu na všech 11 označených sadách jen jednou bylo správných 145 ze 194 párů u 23 rysů. Na dřívějších samostatných populacích A/B a u jedinců mimo galerii vyšlo +0,00029, +0,00135 a +0,00088 druhového ARI. Ve čtyřech dřívějších směsích 164 vyšlo +0,00017 až +0,00346. Ve školní soutěži neznáme složení veřejné části ani přesný způsob agregace. Čtvrtinový příspěvek v tabulce odpovídá průměru čtyř druhových ARI, který používáme podle dokumentace původní soutěže. `exact_ari.csv` · `leave_one_out.csv` · [Původ metriky](../157_species_mean_ari/README.md)

## Podvýběry veřejné části

Rozmezí v tabulce sahají od minima po maximum přes čtyři výše uvedené sestavy a tři způsoby výběru. Losovali jsme fotografie, fotografie se zachováním četnosti každé identity a celé identity. U posledního způsobu vyjadřuje procento podíl zvířat a počet snímků se mění. Pro 10/90 %, 25/75 % a 50/50 % vzniklo po 256 děleních se dvěma doplňky. V každé sadě jsme použili stejné výběry u všech variant. Skórování proběhlo až po shlukování celé sestavy.

| Velikost veřejného výběru | Podíl poklesů | Podíl shod | Podíl zlepšení |
|---|---:|---:|---:|
| 10 % | 0–10,55 % | 12,50–83,20 % | 14,06–85,94 % |
| 25 % | 0–4,30 % | 0,39–31,25 % | 68,75–99,61 % |
| 50 % | 0–0,39 % | 0–3,91 % | 96,09–100 % |
| 75 %, 90 %, celá sada | 0 % | 0 % | 100 % |

V polovinách se všechny zaznamenané poklesy týkaly nové směsi B. Při obyčejném losování fotek to byly 2 z 512 polovin, při zachování četností jednotlivců 1 z 512 a při losování celých jedinců 0 z 512. U ostatních tří hlavních sestav neklesla žádná z 512 polovin žádného typu. U desetiprocentního veřejného výběru má značný vliv, zda vůbec obsahuje oba konce přidaných párů. Četnosti v tabulce popisují tato místní dělení. `public_risk.csv` · `public_splits.csv.gz`

## Anatomie a místní srst

U stejných velikostí skupin jako v soutěžních sloučeních bylo správných 90 ze 139 různých známých párů. Při požadavku na shodu velikosti **i přesného zastoupení pohledů v obou skupinách** bylo správných 64 ze 100 párů od 17 rysů. Přínos této anatomicky odpovídající části zůstal kladný ve všech 11 sestavách. Na dvou úplných sadách činil +0,00064 a +0,00078, v nových směsích +0,00035 a +0,00133. Mezi stejnými boky bylo správných 100 ze 130 různých párů, mezi opačnými boky 15 z 27 a u ostatních pohledů 30 z 37. `conditioned.csv` · `groups.csv` · `pairs.csv.gz`

V hlavním soutěžním CSV má 37 z 59 párů změřenou přímou lokální shodu. Alespoň jedno takové měření ve vlastní dvojici skupin má 44 z 59 párů. Nová podvarianta vyžadovala původní pevný práh LightGlue + HardNet alespoň na jednom přímém vztahu v každém celém sloučení. Na odložených sadách bylo správných všech 38 různých párů šesti jedinců. V soutěži by přidala 13 párů, z toho 11 nad rámec 84. Na nové směsi A nepřidala žádný hodnotitelný pár. Stejně tam dopadla přísná kontrola 185 s prahem 0,98, která v soutěži přidává dva páry. Pro hlavní pravidlo je vztahů mimo 84 celkem 55. Po započtení dřívějších návrhů 114 a reciprokých návrhů 117 se dvěma geometrickými hranami je 40 z 59 vztahů nových. `../185_lynx_verified_small_merges/test_overlap.csv` · `decision.json`

## Přesný příspěvek k ARI

Ve vzorci označuje *q* podíl všech dvojic, které opravdu patří stejnému rysovi, *R* původní ARI a *D* jeho původní jmenovatel. Přidáme celkem *k* vztahů, z nichž *t* je správných.

```text
β = q + R (1/2 − q)
ΔARI = (t − k β) / [D + k (1/2 − q)]
```

Jeden správný vztah přispěje do čitatele hodnotou (1-β), jeden chybný hodnotou (−β). Na smíšené úplné sadě by jedno správné přidání samo zvýšilo ARI o 0,000026, jedno chybné snížilo o 0,000008. Při společném uplatnění všech změn přispělo 48 správných párů +0,001260 a deset chybných −0,000076. Na druhé úplné sadě přineslo 49 správných párů +0,001797 a čtrnáct chybných −0,000118. Výpočet jsme ověřili přímým ARI ze scikit-learn na každém celém panelu a na obou stranách prvního rozdělení každé velikosti a typu. Dílčí skupiny sestavené podle vlastností jednotlivých hran představují rozklad účinku, samostatné odevzdání vyžaduje tranzitivní rozdělení do skupin. `exact_ari.csv` · [Vyhodnocovací skript](../lynx_merge_ari_transfer.py)

## Prospektivní přehrání a limita nezávislosti

Před novým měřením jsme uzamkli uloženou regresi 185, prahy 0,91 a 0,98 i pravidlo pro lokální srst. V každé nové směsi jsme z obrazových příznaků a nového sousedství znovu spočítali původní shlukování, přímou i zrcadlenou lokální geometrii, opravy 84, rozdělení 135 a přijatá malá sloučení. Každá směs obsahuje 420 označených a 526 soutěžních fotek. Označené populace A a B se vzájemně liší ve všech fotkách i identitách (23 a 25 rysů). Soutěžní okolí sdílejí 106 neoznačených fotek. `new_panels.csv.gz` · `new_a_predictions.csv` · `new_b_predictions.csv`

Žádná ze 49 označených identit mimo učení a kalibraci nezůstala stranou všech dřívějších ověření. Nové směsi měří přenos při novém složení a shlukování. Ze 420 známých snímků každé směsi bylo v původním samostatném panelu 946 přítomno 389 a 390. Žádné dříve neviděné zvíře tím nepřibylo. Skóre na skrytých rysích snímcích zůstává neznámé. `overlap.csv` · [Protokol zapsaný před měřením](protokol.md) · [Sestavení a přehrání nových směsí](../lynx_merge_ari_transfer_panels.py)

```bash
export PYTHONPATH=/workspace:/workspace/models/lightglue_dependencies
export TORCH_HOME=/config/home/.cache/torch HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
/opt/venv/bin/python -m experiments.lynx_merge_ari_transfer_panels
/opt/venv/bin/python -m experiments.lynx_merge_ari_transfer
```

## Odevzdání 13. prosince

Na 13. prosince od **09:00 UTC** je naplánované jedno odevzdání hlavní varianty. Mločí a želví predikce se převezmou z nejlepšího vyhodnoceného výsledku po pokusech 146 a 172. Devět kombinací jejich možných výsledků dalo čtyři různé exporty. V každém z nich jsme ověřili všech 2 409 řádků a přesně 59 nových rysích párů. K 11. prosinci se připravené rysí přiřazení lišilo od všech 28 dokončených odevzdání účtu. `odevzdani/window.json` · `odevzdani/offline_checks.csv` · `odevzdani/queue.log`
