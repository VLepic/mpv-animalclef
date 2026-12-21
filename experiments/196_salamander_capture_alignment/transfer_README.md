# Přenos nových hustých shod do skupin mloků

Nová evidence 196 zvýšila počet jednoznačně pojmenovaných soutěžních fotografií z **54 na 60**. Všech 60 dostalo jiné jméno. **Oproti přísným shodám 194 tím nevznikla žádná další změna soutěžního rozdělení** na základě 107 ani 146. Všechny tři nově potvrzené dvojice soutěžních fotografií již byly spolu v obou základech. Nové přiřazení jména v soutěži je odhad z galerie, skutečná identita zůstává skrytá. `transfer_new_names.csv` · `transfer_test_predictions.csv` · `transfer_decision.json`

| Obrazová evidence | Správné / změřené přímé páry se dvěma známými konci | Různí správně rozpoznaní mloci | Reference–soutěž | Soutěž–soutěž | Různá přiřazená jména na 689 soutěžních snímcích |
|---|---:|---:|---:|---:|---:|
| Přísná 194 | 54 / 54 | 40 | 62 | 9 | 54 |
| Pouze nové hrany 196 nad 194 | 7 / 7 | 6 | 8 | 3 | 8 |
| Samotná 196 | 44 / 44 | 31 | 53 | 6 | 46 |
| Sjednocení 194 a 196 | 61 / 61 | 44 | 70 | 12 | 60 |

Z celkem 103 přísných hran 196 se 85 překrývá s pravidlem 194. Nových je 18. Dvě z osmi nových hran mezi referencí a soutěží poskytly jméno již pojmenované fotografii, šest rozšířilo seznam fotografií i přiřazených identit. Tři přímé soutěžní shody navíc byly mezi snímky 5378 a 5379, 5379 a 5386 a 5565 a 5567. `transfer_input_edges.csv.gz` · `transfer_anchor_details.csv.gz`

## Dochází ke změně skupin?

Na 107 se již podle 194 oddělily dvě dvoučlenné soutěžní skupiny s různými jmény. Po 146 obě tato rozdělení již obsahuje základ. Na obou základech zůstávají dvě další skupiny s doloženým rozporem. Ve trojici mají dvě fotky odlišná jména a ve skupině 52 rovněž dvě. Nové shody 196 nedoplnily zbývající členy tak, aby bylo možné rozdělit celou skupinu podle skutečných kotvicích snímků. Samostatnou rozdělovací část pravidla 195 pro úplně pojmenované skupiny jsme s původní 194 reprodukovali ve všech 20 kombinacích panelu a výchozí metody přesně po dvojicích. `transfer_group_decisions.csv.gz` · `transfer_reproduction_195.csv`

Na odloženém holdoutu a celých sestavách new0 a new1 byla změna ARI po přidání důkazu 196 nulová na obou základech. V jedné ze šesti směsí se soutěžními fotkami, new1 s cíleným výběrem sousedů, přibyly na 107 dva správné vztahy pro jediného mloka 58. Snímek 4099 se spojil se 4101 a 4102 a druhové ARI známé části směsi vzrostlo o **0,005865**. Na 146 nevznikla žádná další změna ani ve směsích. Na úplných i smíšených sestavách jsme při plné dostupné galerii získali správné jméno pro 43 různých označených fotografií 28 mloků. Všechny označené referenční fotografie ležely mimo celý hodnocený panel. `transfer_evaluation.csv` · `transfer_edits.csv.gz`

## Otevřená galerie

Nové populace A a B obsahují různé známé mloky a nesdílejí žádnou fotografii. Ze skutečných jmen jsme před měřením skryli z galerie polovinu identit a u ostatních vybrali disjunktní dotazy a reference. Při rozdělení fotografií může galerie obsahovat stejnou fotografickou událost jako dotaz. Ve variantě po dnech pořízení se žádné datum téhož jedince mezi dotazy a referencemi neopakuje.

| Nová epizoda | Dotazy s pravou referencí | Dotazy bez ní | Správná jména podle 194 | Správná jména po doplnění 196 | Falešné přijetí bez pravé reference |
|---|---:|---:|---:|---:|---:|
| A, rozdělení po fotografiích | 119 | 448 | 12 | 12 | 0 / 448 |
| B, rozdělení po fotografiích | 145 | 462 | 9 | 10 | 0 / 462 |
| A, rozdělení po dnech | 97 | 489 | 0 | 0 | 0 / 489 |
| B, rozdělení po dnech | 131 | 492 | 0 | 0 | 0 / 492 |

Při rozdělení po fotografiích společná metoda správně pojmenovala 22 z 264 dotazů s pravou referencí (8,3 %) a zdržela se u všech 910 dotazů bez pravé reference. Všechny přijaté známé hrany jsou ze stejného data. Jestliže byla pravá reference jen z jiného dne, žádný dotaz se správně nepojmenoval. Doplňkové přehrání dvou galerií s opačnou polovinou skrytých jmen na devíti skutečných sestavách 187 také nenašlo žádné falešné přijetí dotazu bez pravé reference. Sestavy new0 a new1 jsou navzájem disjunktní ve snímcích i identitách. S původním holdoutem sdílejí 223 a 156 fotek, proto se počty mezi sestavami neopírají o samostatná zvířata v každém řádku. `transfer_episodes.csv.gz` · `transfer_anchors.csv`

## Reprodukce

Primární hustá registrace používá předem zmrazené pravidlo dvou oblastí, bez učení prahu na známých jménech. Vyhodnocení na CPU nejprve odděluje všechny reference od dotazů daného panelu. Vedle přímých kotev sleduje jednokrokový přenos jména z jednoznačné přímé kotvy přes další přímo obrazově potvrzenou dvojici snímků. Každý pár nově spojených celých skupin musí mít přímý obrazový důkaz nebo stejné jednoznačně odvozené jméno. Celou stávající skupinu pravidlo rozdělí až při úplném pokrytí jejích členů a rozdílných jménech. Obě výchozí soutěžní predikce jsme porovnali po dvojicích s příslušnými skutečnými CSV. [Protokol před měřením](transfer_protokol.md) · [Vyhodnocovací skript](../salamander_capture_transfer.py)

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 /opt/venv/bin/python -m experiments.salamander_capture_transfer
```
