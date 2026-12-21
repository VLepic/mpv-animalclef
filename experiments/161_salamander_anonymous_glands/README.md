# Přímé hledání stejného mloka ve dvou anonymních skupinách

Při přísné oboustranné shodě těla, pórů a jejich kombinace zůstal na odložených panelech jeden správně spojený pár při pevném prahu. V soutěži úplná shoda novou dvojici skupin nenašla. Samostatnou kalibraci nešlo doložit u žádného z devíti běhů. V každém byly v kalibračních skupinách nanejvýš tři nové hodnotitelné páry pro kombinovaný model, přičemž předem dané minimum bylo šest správných párů alespoň tří jedinců. `thresholds.csv` · [Protokol](protokol.md)

Při použití samotného kombinovaného skóre těla a žláz s pevnou nulovou mezí bylo po odstranění duplicit správných **16 z 20 nových párů**, u deseti různých zvířat. Samotné tělo dosáhlo 3 ze 7. Na dvou úplných panelech po 689 fotografiích kombinované skóre zlepšilo druhové ARI o 0,00264 a 0,00763, na původním holdoutu o 0,00431. Všechny čtyři chybné páry vznikly na prvním velkém panelu. V soutěži by stejná varianta spojila dvě skupiny a přidala tři vztahy. Přesnost 80 % i množství podkladů pro volbu prahu byly pod předem určenými podmínkami. Do fronty jsme ji nezařadili. `summary.csv` · `evaluation.csv` · `changed_pairs.csv` · `decision.json`

Tři úplné označené panely a jejich směsi používaly vždy trojici adaptérů mimo všechny hodnocené identity. Změny se vztahují k většinové metodě 146. Síla vztahu dvou skupin odpovídá nejslabší shodě všech jejich dvojic. Každý partner musí být nejlepší v obou směrech ještě před sloučením. [Výpočet](../salamander_anonymous_glands.py)

```bash
OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=2 python -m experiments.salamander_anonymous_glands
```
