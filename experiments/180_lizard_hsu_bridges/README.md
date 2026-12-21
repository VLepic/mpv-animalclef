# Rozdělení ještěřích skupin v místě jediného propojení

V **65 párech** přiřazených stejnému zvířeti ve čtyřech odložených panelech mělo výchozí HSU tři chyby. Přísná kontrola těchto propojení neopravila žádnou. Na soutěžních fotkách by přesto rozdělila dvojici **15411 a 15455**. Mírnější pravidlo na odložených datech správně rozpojilo jediný chybný pár a současně rozpojilo čtyři skutečné dvojice. K odevzdání jsme tento zásah nevybrali. `evaluation.csv` · `decision.json`

| Sada | Páry propojené HSU | Z toho chybně | Chybné páry opravitelné čistým řezem při znalosti identity | Přísné pravidlo, opravené / odstraněné | Mírnější pravidlo, opravené / odstraněné | Změna ARI mírnějšího pravidla |
|---|---:|---:|---:|---:|---:|---:|
| Kalibrace | 10 | 0 | 0 | 0/0 | 0/0 | 0 |
| Původní holdout | 14 | 1 | 1 | 0/0 | 1/1 | +0,00220 |
| Další odchyty A | 13 | 0 | 0 | 0/0 | 0/1 | −0,01629 |
| Další odchyty B | 20 | 0 | 0 | 0/0 | 0/3 | −0,04390 |
| Nová přirozená populace 176 | 18 | 2 | 2 | 0/0 | 0/0 | 0 |
| Soutěž | 100 | neznámé | neznámé | ?/1 | ?/1 | neznámá |

Na natural176 obě chyby vznikly v jedné skupině se dvěma skutečnými odchyty jedné ještěrky a jednou přimíchanou fotkou. Po odpojení této fotky by ARI vzrostlo o 0,00507. Model 129 ovšem dal přinejmenším jednomu příčnému páru skóre 0,94102 a pro jednu ze dvou dvojic chybělo dost porovnatelné textury. Dvě fotografie téhož zvířete tak zůstaly spolu i s přimíchanou třetí. Samostatně na 142 snímcích nových identit z 176 bylo správných všech 16 původních přiřazení. Citlivost hlavního pravidla na původní chyby plných odložených sestav byla 0/3. Mírnější pravidlo zachytilo 1/3 a pouze jeden z jeho pěti zásahů byl správný. `bridges.csv` · `removed_pairs.csv`

## Kalibrace a kontrola pokrytí

Graf sestavujeme z obou kompletních matcherů článkového HSU. Z nich v soutěži vzniklo 94 přímých hran a průchodem grafu 100 přiřazených párů. Celkem 30 hran jsou mosty, jejichž jednotlivé řezy se mohou dotknout 33 různých párů. Pro každou z těchto dvojic jsme znovu spočítali úplné vstupy zmrazeného modelu 129 včetně všech skutečných lokálních shod a populačních hlasů. Model 132 používá navíc původní jasovou texturu na zarovnaných vnitřních částech obou snímků. Do slabé evidence se počítá pouze skutečně změřená hodnota. Požadavek na použitelnou texturu splnilo všech 33 soutěžních párů. Na dalších odchytech B ji bylo možné změřit u 19 z 20 příčných dvojic, na natural176 u 13 z 15. `baseline.csv` · `crossing_scores.csv`

V původní kalibraci nebyl žádný chybný vztah. Práh jsme proto odvodili z nejslabšího potvrzeného řezu deseti různých známých jedinců. Maximální podporu napříč oběma částmi skupiny musí po převodu na poměr šancí oba modely hodnotit slaběji než jednou čtvrtinou odpovídajícího kalibračního minima. Prahy skóre vyšly 0,89023 pro geometrii 129 a 0,96903 pro texturu 132. Oba musejí platit současně při úplném pokrytí řezu. Samotný 129 se stejnou rezervou vedl ke stejnému výsledku. Mírnější pravidlo užívá přímo minima 0,97009 a 0,99207. [Předem zaznamenaný protokol](protokol.md) · `cuts.json`

U soutěžní dvojice 15411–15455 bylo skóre geometrie 0,60739 a textury 0,92758. Mezi dvaceti uloženými a kontrolním součtem ověřenými odevzdáními je nejbližší výsledek odlišný právě o jeden pár. Pro čtyři další dříve stažené soubory máme z pokusu 130 ověřenou párovou vzdálenost od jeho archivované predikce. Z trojúhelníkové nerovnosti plyne pro každou z těchto čtyř predikcí vůči novému řezu nenulová dolní mez. Úplná novost řezu by tedy byla skutečná, chybí mu však výsledek na označených chybách. `complete_history.csv` · `history.csv`

U všech šesti panelů jsme ověřili shodu celých přiřazení rekonstruovaného HSU s archivovanými predikcemi. Na všech dříve měřených příčných párech byl pro 129 výsledek shodný. U 132 se při novém výpočtu skóre lišilo nanejvýš o 0,000000022. Původní vyřazování v pokusu 90 mělo na společných panelech nulový zásah. `reproduction.csv` · [Předchozí pokus 90](../90_lizard_recaptures/README.md) · [Implementace](../lizard_hsu_bridges.py)

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python -m experiments.lizard_hsu_bridges
```
