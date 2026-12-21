# Vzácné body na břiše při novém odchytu ještěrky

Na kalibraci přidala geometrie vzácných ALIKED bodů 12 správných párů u 12 jedinců. Stejné pravidlo na odložených jedincích přidalo 14 správných párů u 14 jedinců. V soutěži navrhlo právě jeden pár. Porovnání všech 37 401 ještěřích dvojic dalo úplnou shodu s již odevzdanou ještěří predikcí 58882161. Tehdy stejná změna proti jinému základu snížila veřejné ARI o 0,00227. Další místo na tento výsledek nepoužíváme. `history_comparison.csv` · [Původní potvrzení Kaggle](../lizard_gps/kaggle_result.json)

| Sada | Výchozí ARI | ARI po změně | Přidané páry | Z nich správně | Nejmenší zisk ARI po vynechání jednoho zvířete |
|---|---:|---:|---:|---:|---:|
| Kalibrační, 205 identit | 0,18829 | 0,37228 | 12 | 12 | +0,17139 |
| Odložená, jiných 205 identit | 0,23586 | 0,43483 | 14 | 14 | +0,18755 |
| Soutěž, jiný druh | neznámé | neznámé | 1 | neznámé | — |

První sada vybrala práh 32 pro součet vah geometricky ověřených bodů ALIKED a poměr aspoň 1 vůči nejsilnější třetí skupině po přičtení čtyř k její podpoře. Sloučení vyžaduje potvrzení všech vztahů mezi oběma skupinami. Přísnější varianta navíc porovnávala texturu na částech břicha vynechaných při samotném zarovnání. Nedosáhla kalibračních podmínek. `rules.json` · `cal_evaluation.csv` · `holdout_evaluation.csv` · `holdout_sensitivity.csv`

U jediného soutěžního návrhu, snímků 15283 a 15422, vyšla vážená podpora 251,71 a náskok v poměru k soupeři 11,70. Nejvyšší takové hodnoty mezi přidanými odloženými páry byly 99,11 a 5,41. I takto vysoká čísla v tomto případě vedla k opakování staršího návrhu. Úspěch na jiném druhu ani extrémní obrazová podobnost tedy tento další pokus na Kagglu neodůvodnily. `test_changes.csv` · `holdout_changes.csv` · [Protokol](protokol.md) · [Výpočet](../lizard_recapture_texture.py)
