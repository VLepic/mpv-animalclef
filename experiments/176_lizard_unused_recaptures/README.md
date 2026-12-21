# Ověření ještěřích metod na dosud nepoužitých odchytech

Na hlavním panelu přidal model 129 po vynechání sloučení již navržených vzácnými body 92 **jednu správnou dvojici**. Oba snímky patřily ještěrce C568 a srovnání potvrdilo 56 bodů ALIKED a žádný bod SIFT. Jediný nový soutěžní návrh spojuje snímky 15209 a 15354, které podpírá devět bodů SIFT a žádný bod ALIKED. Na nových fotkách byly mezi kandidáty mimo výchozí skupiny dvě skutečné dvojice s takovou výhradní podporou SIFT. Vyšší z jejich párových skóre bylo 0,083. Původní práh činí 0,739 a soutěžní návrh dosáhl 0,778. `natural176_added_pairs.csv` · `natural176_sift_evidence.csv` · `../130_lizard_new_recaptures/added_pairs.csv` · `../130_lizard_new_recaptures/merges.csv`

| Metoda na hlavním panelu | Správné / přidané páry | ARI | Změna proti výchozím skupinám |
|---|---:|---:|---:|
| Výchozí HSU | — | 0,28012 | — |
| Vzácné body 92 | 10 / 10 | 0,41868 | +0,13856 |
| Celá kombinace 129 | 9 / 9 | 0,40583 | +0,12572 |
| Přírůstek 129 po vynechání překryvů s 92 | 1 / 1 | 0,29505 | +0,01494 |
| Kontrola 132 s dostupnou registrací | 11 / 11 | 0,43132 | +0,15120 |
| Jasové vztahy po registraci 132 | 12 / 13 | 0,44024 | +0,16013 |

ARI v tabulce počítáme na všech 274 označených fotkách. Výchozí HSU spojilo 18 párů do skupin s nejvýše třemi snímky. Ve skutečné soutěžní sadě stejné velikosti spojuje HSU 100 párů a největší skupina má sedm fotek. Jedinou chybu metody s jasovými vztahy tvoří propojení dvou skutečně různých nových zvířat. Po vynechání kterékoli jednotlivé ještěrky zůstává u této metody zisk ARI alespoň +0,14324. U přírůstku 129 po vynechání C568 klesá zisk přesně na nulu. `natural176_results.csv` · `../130_lizard_new_recaptures/test_predictions.csv`

Na malé rezervě ostatních katalogových kódů přidal přírůstek 129 podle původních anotací pět správných dvojic z pěti. Čtyři připadly na kódy Unknown a jedna na C56BIS. Všechny podpořilo 20 až 88 bodů ALIKED. Samostatná kontrola na devíti fotkách dvou číselných kódů s malým c žádnou z těchto pěti změn neobsahovala. Na celé rezervě získaly obě varianty 132 podle archivních anotací deset z deseti správných párů. `other176_results.csv` · `other176_added_pairs.csv`

## Co změnilo 132 soutěžních sousedů

Tabulka hodnotí výhradně společných 142 označených fotografií. Po výměně sousedů zůstalo všech 16 původních vztahů HSU stejných a výchozí ARI bylo v obou případech 0,28375. Rozdíly vznikly až v pozdějším slučování. Žádné pravidlo nespojilo ještěrku baleárskou s ropušníkem. Varianta 132 s jasem navíc přidala jeden vztah mezi dvěma neoznačenými ropušníky, jehož správnost neznáme. `texas176_results.csv` · `context_agreement.csv`

| Metoda | Správné / přidané s 132 jinými ještěrkami | Správné / přidané se 132 ropušníky | Stejné přidané páry v obou prostředích | Změna ARI ve směsi |
|---|---:|---:|---:|---:|
| Vzácné body 92 | 10 / 10 | 13 / 13 | 10 | +0,17785 |
| Celá kombinace 129 | 9 / 9 | 8 / 8 | 7 | +0,11394 |
| Přírůstek 129 po vynechání překryvů s 92 | 1 / 1 | 0 / 0 | 0 | 0 |
| Kontrola 132 s dostupnou registrací | 11 / 11 | 10 / 10 | 6 | +0,14012 |
| Jasové vztahy po registraci 132 | 12 / 13 | 12 / 12 | 8 | +0,16548 |

Přes oba dřívější panely 130 a nový hlavní panel byl přírůstek 129 správný u šesti ze sedmi párů. Ani jedna z těchto oprav nepředstavuje soutěžní případ podpořený výhradně SIFTem. U metody 132 s jasem bylo na stejných třech sestavách správně 31 z 36 přidaných párů. Pro čtyři soutěžní návrhy této metody tak zůstává přesnost pod dříve určenou hranicí 95 %. Při součtu používáme společné jádro 142 fotek pouze v hlavním panelu. Žádná z těchto variant na základě pokusu 176 nedostala odevzdání. `decision.json` · [Dřívější přírůstek 129](../130_lizard_new_recaptures/README.md) · [Dřívější výsledky 132](../132_lizard_registered_belly_texture/README.md)

## Původ a oddělení dat

Hlavní panel obsahuje **274 nových fotografií 205 ještěrek baleárských**. Všech 96 párů, na kterých se hledá opakovaný odchyt, pochází od 47 jedinců, kteří se nevyskytují v tréninku 91, kalibraci a holdoutu 90 ani v panelech 130. Mezi odchyty u těchto párů uplynul 1 až 2 348 dní, medián 529 dní. Celý panel má stejný počet obrázků jako soutěžní soubor s ropušníky texaskými. Složení skutečných identit soutěžních fotek neznáme. `photos.csv` · [Předem zapsaný postup](protokol.md)

Původní výběr v projektu přijímal kódy složené z velkého písmene C a číslic. Získal tak 4 531 snímků 989 jedinců. Pokusy 90, 91 a 130 dohromady využily 1 480 fotek od 916 z nich. Pokusy 129 a 132 pracovaly se stejnými obrazovými sadami. Zbylo 271 snímků 73 samostatných identit. Všech 73 jsme zařadili do hlavního panelu, včetně 26 ještěrek po jednom snímku. Zbytek panelu tvoří 132 jednotlivých fotek dříve odložených zvířat, 50 ze zdrojových identit holdoutu 90 a po 41 z každého panelu 130. Každá z těchto fotek pochází z jiného dne než všechny dříve použité snímky daného zvířete. U všech 274 fotek jsme proti starším seznamům zkontrolovali zdrojovou cestu i CRC uloženého PNG. `source.json` · [Příprava a kontrola vstupů](../lizard_unused_recaptures.py)

| Sada | Označené fotky | Soutěžní fotky | Označené identity | Známé páry stejného zvířete |
|---|---:|---:|---:|---:|
| Hlavní panel | 274 | 0 | 205 | 96 |
| Totéž nové jádro se soutěžními sousedy | 142 | 132 | 73 | 96 |
| Malá rezerva ostatních katalogových kódů | 88 | 0 | 20 | 245 podle katalogu |

U 274 hlavních a 88 rezervních odchytů jsme navíc po dekódování otiskem SHA-256 porovnali celý obraz včetně masky se všemi 1 480 dříve použitými výřezy i mezi sebou. Každý z 362 nových odchytů má po standardizaci odlišný obraz. `crop_audit.csv`

Oba velké panely sdílejí 142 fotek nových identit a všech 96 pozitivních párů. Ve směsi se mění pouze okolí a výchozí skupiny se znovu počítají. Porovnání obou prostředí hodnotíme také přesně na stejných 142 označených snímcích. Mezi ještěrkou baleárskou a ropušníkem texaským je shoda identity prokazatelně chybná. U dvou soutěžních ropušníků štítek chybí. `context_agreement.csv`

Úplná tabulka BalearicLizard v4 má 4 619 fotek a 1 009 zveřejněných kódů. Malou rezervu tvoří všech 88 souborů z vynechaných 20 kódů. Pro každou z těchto skupin platí, že její fotky mají navzájem různá data odchytu. Ani po sjednocení velikosti písmen se žádný z těchto kódů neshoduje s jiným katalogovým kódem nebo s dříve použitým tréninkovým či validačním kódem. U dvou kódů c865 a c993 lze samostatně hodnotit devět fotek a 22 vztahů. U individuálního kódu C56BIS připadá na deset snímků 45 vztahů. V původním holdoutu se vyskytoval také kód C56 a jeho vztah ke C56BIS zdroj neupřesňuje. Dalších sedmnáct kódů začíná slovem Unknown, pokrývá 69 snímků a 178 vztahů. Autoři označují vydané identity za kurátorované, zvláštní význam nebo stálost jednotlivých kódů Unknown výslovně nepopisují. Výsledky této části podmiňujeme správností původního katalogového štítku. `excluded_codes.csv` · [Alcaraz a kol., popis sběru a kontroly anotací](https://www.nature.com/articles/s41597-026-07411-z) · [BalearicLizard, CC BY 4.0](https://www.kaggle.com/datasets/roberalcaraz/baleariclizard)

## Reprodukce

Na každé sestavě počítáme všechny dvojice pomocí LightGlue s ALIKED i SIFT. Regrese 129 vychází z 6 151 archivovaných trénovacích párů, obě varianty 132 z 575 trénovacích dvojic s platnou registrací. Používáme uložené původní kalibrační prahy. Kontrolní přehrání čtyř modelových variant na všech čtyřech dřívějších označených sestavách a soutěžní sadě zopakovalo shodu či rozdělení každé dvojice z 37 401 možných na každé sadě. `frozen_models.json` · `reproduction.csv` · [Výpočet hodnocení](../lizard_unused_recapture_eval.py)

```bash
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
export PYTHONPATH=/workspace:/workspace/models/lightglue_dependencies TORCH_HOME=/config/home/.cache/torch
python -m experiments.lizard_unused_recaptures data
python -m experiments.lizard_unused_recaptures inventory
python -m experiments.lizard_unused_recaptures reserve
python -m experiments.lizard_unused_recaptures check_pixels
python -m experiments.lizard_unused_recapture_eval audit
for role in natural176 texas176 other176; do
    for stage in matches spots votes features; do
        python -m experiments.lizard_unused_recaptures "$stage" "$role"
    done
    python -m experiments.lizard_unused_recapture_eval "$role"
done
python -m experiments.lizard_unused_recapture_eval summary
```
