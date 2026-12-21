# Váha maskovaného rysa podle kvality obou fotografií

Kalibrace u všech čtyř zkoušených způsobů vážení vybrala původní model 135. Vynucené zapojení váhy založené na kvalitě masky a shodě embeddingů změnilo rysí ARI na dvou úplných panelech o **−0,03283 a +0,03214**. Na čtyřech směsích 164 se zhoršila každá označená populace v obou soutěžních prostředích. Model jsme ponechali mimo frontu. Původní postup 135 jsme přesně zopakovali na všech 19 sestavách včetně soutěže. `decision.json` · `evaluation.csv` · `reproduction.csv`

## Co dostal model k dispozici

Z 3 903 fotografií rysů má 3 549 masku SAM. V soutěži je dostupná na 913 z 946 fotografií. Pro každou masku počítáme velikost popředí v původních pixelech, podíl plochy výřezu na původní fotce, zaplnění výřezu, zastoupení masky při okrajích výřezu a jistotu SAM. V archivované mřížce 12 × 12 nebyla u žádné úspěšné masky naměřena hmotnost při okraji výřezu přiléhajícím k hraně původní fotografie. Tento znak tak do váhy nepřispěl. Údaje z binárních masek jsou převzorkované na mřížku pro měření pokrytí v pokusu 133. `photo_quality.csv`

U stejné fotky měříme také kosinus mezi výřezem a tělem po zakrytí pozadí, mezi celou fotkou a výřezem a překryv osmi nejbližších referencí pro výřez a adaptované tělo. Referencí je 64 fotek patnácti rysů z původního učení. Geometrický průměr naučených vah obou konců určuje poměr logitů regrese maskovaného těla 135 a regrese pro nezakrytý výřez. Při chybějící masce kterékoli fotky se příslušná párová pravděpodobnost přesně převezme z původního modelu pro celý snímek. Na soutěžních fotkách s maskou byl medián naučené váhy 0,671 a desátý až devadesátý percentil 0,560 až 0,776. `anchors.csv` · `coefficients.csv` · `test_predictions.csv`

Obrazové sítě a regrese 135 zůstaly zmrazené. Nová vrstva se učila pouze na 610 kalibračních fotkách 13 dalších jedinců. Při odhadu vah jsme omezili vliv četných rysů na ekvivalent dvaceti fotek od každého a zachovali celkovou váhu tříd. Pro výběr řezu a síly zásahu jsme rozdělili kalibrační identity do čtyř skupin. Pro každou kalibrační dvojici byla její váha určena modelem trénovaným bez identit z obou jejích skupin. Výsledné parametry jsme po výběru řezu odhadli ze všech třinácti kalibračních rysů. V odloženém hodnocení se nevyskytuje žádný z patnácti trénovacích ani třinácti kalibračních jedinců. Panely 135, 136 a 164 sdílejí část odložených fotografií i zvířat. `folds.csv` · [Protokol](protokol.md) · [Výpočet](../lynx_mask_quality_gate.py)

Nejlepší nenulový zásah podle obou typů informací při řezu 0,32 na pěti kalibračních sestavách snížil průměrné plné ARI o 0,01033. Při nejvýše dvaceti fotkách každé identity přinesl +0,00058. Kritérium používalo menší z obou zisků. Také společná konstantní váha, pouze geometrie masky i pouze konzistence dostaly přednostní nulovou sílu zásahu. `settings.csv` · `rules.json`

## Účinek vynuceného vážení při řezu 0,30

| Panel | Hodnocené fotky | ARI 135 | ARI po vážení | Rozdíl | Rozdíl u rysů mimo galerii |
|---|---:|---:|---:|---:|---:|
| Smíšený plný panel 135 | 946 | 0,34757 | 0,31474 | −0,03283 | −0,18831 |
| Plný panel 136 s omezením počtu fotek | 946 | 0,29660 | 0,32874 | +0,03214 | −0,06089 |
| Pouze rysi mimo galerii, shlukováno samostatně | 546 | 0,57208 | 0,56683 | −0,00525 | −0,00525 |
| Pouze známí galerijní rysi | 400 | 0,41556 | 0,41839 | +0,00283 | — |
| Původní holdout | 384 | 0,43166 | 0,44488 | +0,01322 | +0,00221 |
| Doplňková sada | 512 | 0,58471 | 0,56154 | −0,02317 | −0,02317 |
| Panel A | 460 | 0,69437 | 0,43797 | −0,25640 | −0,43599 |
| Panel B | 460 | 0,36907 | 0,37193 | +0,00285 | −0,00313 |
| Nejvýše 20 snímků na zvíře | 519 | 0,10873 | 0,10908 | +0,00035 | +0,00688 |
| A a 486 soutěžních fotek, okolí 1 | 460 | 0,69877 | 0,42823 | −0,27054 | −0,37577 |
| A a 486 soutěžních fotek, okolí 2 | 460 | 0,67860 | 0,43597 | −0,24264 | −0,33930 |
| B a 486 soutěžních fotek, okolí 1 | 460 | 0,40850 | 0,40182 | −0,00668 | −0,00397 |
| B a 486 soutěžních fotek, okolí 2 | 460 | 0,38758 | 0,38413 | −0,00345 | −0,00977 |

Na samostatném panelu A alternativní skupiny zrušily 9 561 správných dvojic fotek. Z nich 9 546 patřilo rysovi 43. Také na obou smíšených sestavách A tvořil rys 43 více než 99 % zrušených správných dvojic. Na soutěži by proti 135 přibylo 1 770 vztahů a 1 283 by zmizelo. Počet skupin by klesl ze 64 na 59. `changes_by_animal.csv` · `all_edits.csv`

## Účinek podle kvality masky

Hranice třetin naučené spolehlivosti jedné fotky jsou 0,6068 a 0,6914 podle kalibračních snímků s maskou. Na úplném panelu 135 ztratily vynucené váhy ARI ve všech třech třetinách (−0,05674, −0,02517, −0,02405). Na úplném panelu 136 se skupiny s nejnižší spolehlivostí mírně zhoršily (−0,00302), prostřední a nejvyšší třetina získaly +0,05851 a +0,03565. Při dělení fotek podle samotné jistoty SAM klesl na prvním panelu nejvíc výsledek nejvyšší třetiny (−0,06333). U 32 a 67 fotek bez masky na obou plných panelech se ARI změnilo o +0,02851 a +0,12809. Při shlukování celého panelu může i změna pravděpodobností mezi dvěma jinými fotografiemi ovlivnit přiřazení fotky bez masky. `by_quality.csv` · `pair_edits_by_quality.csv` · `leave_one_out.csv`

```bash
export OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=2
python -m experiments.lynx_mask_quality_gate calibrate
python -m experiments.lynx_mask_quality_gate evaluate
```
