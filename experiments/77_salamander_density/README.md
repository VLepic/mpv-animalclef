# Dělení skupin mloků podle stability a kresby hřbetu

Na dvou stejně velkých sadách odstranilo dělení skupin o 5 až 12 snímcích 172 chybných párů a dva správné. Ve skutečné výchozí predikci na dřívějším holdoutu přerušilo 15 chybných a čtyři správné páry. V soutěžní predikci má devět skupin v tomto rozsahu celkem 53 fotek. Navržené dělení by změnilo osm skupin a odebralo 74 párů. Další kontrola doložila, že stejných 74 párů odstraňuje i samotná místní shoda skvrn. Odevzdání jsme odložili. [Kontrola skutečně nových identit](../79_salamander_density_controls/README.md)

| Sada | Výchozí ARI | ARI po dělení skupin o 5–12 fotkách | Odstraněné chybné páry | Přerušené správné páry |
|---|---:|---:|---:|---:|
| 694 fotek, 293 jedinců | 0,40972 | 0,42717 | 69 | 0 |
| 694 fotek, 294 jedinců | 0,40431 | 0,42739 | 103 | 2 |
| Dřívější holdout, 384 fotek, 208 jedinců | 0,47645 | 0,47815 | 15 | 4 |

První dvě sady společně pokrývají všech 1 388 označených fotek mloků a mají vzájemně oddělené identity. Výchozí skóre na nich patří původní fázi HDBSCAN. U 384 fotek a na soutěžních datech používáme skutečnou predikci odevzdání 59704689 a způsobilá skupina se musí přesně shodovat se skupinou této fáze. Holdout se překrývá s označenými sadami. Z učení nového ověřovacího modelu jsme v každém vyhodnocení vyloučili skupiny s hodnocenými identitami. Původní embeddingy vznikly i s využitím galerie některých hodnocených jedinců. `evaluation.csv` · `groups_audit.csv`

Původní HDBSCAN se na 384 odložených a 689 soutěžních snímcích při čtyřech vláknech BLAS shodoval s archivem u všech dvojic. Při dvou vláknech se lišilo jedno rozhodnutí na odložené sadě a tři na soutěži. Další výpočty používají ověřené nastavení. Na každé sadě jsme 32krát vybrali 75 % fotek a přepočítali sousedství a HDBSCAN. Model porovnal četnost společného přiřazení, embeddingy, lokální shody skvrn a narovnaný obraz hřbetu. Přímé páry s alespoň 24 lokálními shodami zůstávají spojené. Při rozdělení 32 výběrů na dvě poloviny se konečné soutěžní přiřazení kombinovaného modelu shodovalo ve všech párech. [Protokol](protokol.md) · `cuts.csv` · [Výpočet panelů](../salamander_density_panels.py) · [Výpočet oprav](../salamander_density_repair.py)

Největší soutěžní skupina obsahuje 52 hřbetních fotek z 30 dnů v pěti letech. Kombinovaný model by ji rozdělil na 39 skupin a odebral 1 299 z 1 326 párů. Na označených datech byla největší způsobilá skupina 15 fotek a všech 15 skutečně patřilo různým mlokům. Nejvíce označených hřbetních fotek stejného jedince je osm. Správný rozsah rozdělení soutěžních 52 fotek z těchto údajů neznáme. `test_groups.csv` · [Pokus s referenční galerií](../78_salamander_anchors/README.md)
