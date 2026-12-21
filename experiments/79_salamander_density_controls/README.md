# Co skutečně rozhoduje při dělení mločích skupin

Na obou označených polovinách, dřívějším holdoutu i soutěžních datech stačilo ponechat pohromadě všechny fotky propojené řetězcem alespoň 24 odpovídajících míst v kresbě. V rozsahu skupin 5–12 tím vznikla přesně stejná rozhodnutí jako u kombinovaného modelu experimentu 77. Požadavek shody všech tří variant modelu zachoval navíc jediný pár na soutěži a jediný pár na první označené polovině. [Zafixované kontroly](protokol.md) · `evaluation.csv`

| Vyhodnocení jen u jedinců mimo galerii MiewID | Fotek | Správně odstraněné chybné páry | Přerušené správné páry | Změna ARI |
|---|---:|---:|---:|---:|
| První označená polovina | 307 | 10 | 0 | +0,00620 |
| Druhá označená polovina | 282 | 9 | 1 | +0,00402 |
| Dřívější holdout s dosavadní úplnou predikcí | 273 | 3 | 4 | −0,00688 |

Po navrácení libovolné jedné změněné skupiny do původního stavu zůstává na obou celých označených polovinách nejméně +0,01276 a +0,01819 ARI. Na celém dřívějším holdoutu kleslo původní zlepšení +0,00170 v nejhorším případě na −0,00524. Všechny čtyři přerušené správné páry patřily téže původně čisté skupině o pěti fotkách. Výsledky tak závisí i na tom, jak často ve výchozí predikci takové čisté skupiny zůstaly. `leave_one_group.csv` · [Výpočet](../salamander_density_controls.py)

Rozdělení by na soutěži odebralo 74 vazeb v osmi z devíti způsobilých skupin. Kvůli poklesu na nových jedincích v celé dosavadní metodě zůstává varianta v místních experimentech. Další pokus má smysl zaměřit na přímý obrazový důkaz, že jde o různá zvířata i tam, kde se místa v kresbě nespárují. `test_groups.csv` · [Původní měření](../77_salamander_density/README.md)
