# Ověření kresby na jiné části těla než při zarovnání

U 274 ještěrů model ověřil 58 z již předpovězených 100 párů. Ze 3 670 kandidátů mimo původní skupiny nepřijal žádný. Odevzdání jsme vynechali. Chybějící potvrzení původní shody samo o sobě nestačí k rozdělení skupiny.

| Model | Správně přijaté páry na odložených mlocích | Chybně přijaté | Průměrná přesnost (AP) | Přijaté páry u ještěrů |
|---|---:|---:|---:|---:|
| Geometrie bodů | 124 | 31 | 0,84435 | 54 |
| Geometrie a pigment | 122 | 20 | 0,84207 | 58 |

Ověření proběhlo na 4 152 kandidátních dvojicích skutečných mločích fotografií. Identita jedince byla oddělená mezi učením, kalibrací a vyhodnocením. U ještěrů se zarovnání a kontrola kresby podařily ve všech čtyřech kombinacích směru a prostorových polí u 26 z 58 přijatých párů. U tří přijatých dvojic rozhodly původní geometrické příznaky bez úspěšné dodatečné kontroly.

U syntetických dvojic s předem známým zarovnáním měla zachovaná kresba medián korelace 0,941 a zaměněná 0,012. Model s pigmentem tyto dva případy seřadil s AUC 0,9963. Práh přenesený z mloků nicméně přijal všech 274 zachovaných i 274 zaměněných kreseb. Experiment tak měří citlivost příznaku i omezení společného prahu. Soutěžní identity ještěrů nejsou k dispozici.

[Protokol](protokol.md) · `metrics.csv` · `pairs.csv` · [Implementace](../heldout_pattern.py)
