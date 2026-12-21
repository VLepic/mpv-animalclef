# Dvě reference stejného boku rysa a lokální kresba srsti

Žádné dvě soutěžní skupiny se nespojily podle společné známé identity. Přitom model dvou globálních referencí přijal 54 z 858 bočních soutěžních fotek a po přidání lokální kresby srsti prošlo 37. Přínos se objevil při hledání přímo mezi předpovězenými skupinami. Na 384 označených snímcích dvě samostatné fotky přistoupily ke správným skupinám, čímž vzniklo pět správných vztahů a žádný chybný. Všech pět vztahů našly obě vícesnímkové metody. `evaluation.csv` · `merges.csv`

| Metoda | Přijaté / správné hlasy pro známého jedince na hlavním holdoutu | Nové páry na holdoutu podle známé identity | Nové páry na holdoutu podle předpovězené skupiny | Navržené nové soutěžní páry podle předpovězené skupiny |
|---|---:|---:|---:|---:|
| Jedna globální reference | 51 / 51 | 6 | 0 | 5 |
| Dvě globální reference | 56 / 56 | 7 | 5 | 33 |
| Dvě reference s lokální kresbou | 43 / 43 | 1 | 5 | 10 |

Na hlavním holdoutu mělo 182 z 266 bočních fotek svou identitu a odpovídající bok v galerii oddělené od obou hodnocených sad. Všechny metody správně určily nejvýše hodnocených 27 z 266 dotazů. V doplňkové sadě 512 fotek neměl žádný ze 436 bočních dotazů odpovídající identitu v této galerii. Jednu chybnou odpověď přijal model jedné reference i model s kresbou. Všechny jeho skupiny nakonec zůstaly beze změny. Doplňková sada používá předchozí samostatné shlukování LoRA a její identity jsou oddělené od hlavního holdoutu i od učení a kalibrace galerie. `retrieval_quality.csv` · `thresholds.csv`

Každý bod popředí z experimentu 64 jsme porovnali s body na každé fotografii stejného boku. Pro levý bok šlo o 90 950 bodů na 1 676 snímcích, pro pravý o 87 793 bodů na 1 615 snímcích. Rozdíl mezi uloženými osmibitovými hodnotami a výpočtem s plnou přesností na 32 kontrolních párech nepřesáhl 0,00415 kosinu. U kandidátní identity sledujeme mimo jiné druhou nejlepší lokální shodu z jiné reference a její odstup od kteréhokoli dalšího jedince. Modely měly pro učení 15 a pro kalibraci dalších 13 identit. [Protokol](protokol.md) · `quantization_check.csv` · [Extrakce](../lynx_flank_tokens.py) · [Model a skupiny](../lynx_flank_gallery.py)

Na soutěži by lokální model připojil čtyři samostatné fotky ke čtyřem skupinám o dvou až čtyřech fotkách. Celkem by vzniklo deset párů. Dosavadní místní přínos pochází ze dvou úprav v jediném holdoutu. Pro rozhodnutí o odevzdání jsme sestavili další označený panel o 946 snímcích se shodnými počty pohledů jako na soutěži. `test_predictions.csv` · [Protokol navazujícího ověření](../84_lynx_full_panel/protokol.md)
