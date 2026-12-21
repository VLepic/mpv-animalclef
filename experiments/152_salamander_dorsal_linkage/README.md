# Rozdělení mločích skupin podle průměrné shody hřbetů

Hlavní pravidlo zachovalo v obou sestavách sousedů 113 ze 116 skutečných párů odložených zvířat a všech 54 párů u devíti dalších mloků z cílové populace. Zároveň ponechalo pohromadě všechny čtyři známé chybně spojené skupiny i soutěžní skupinu 52 snímků. `summary.csv` · `groups.csv`

Při zpřísnění prahu z pátého na desátý percentil se v označených velkých skupinách podařilo správně rozdělit **556 z 556 různých dotčených párů**. V těchto skupinách zůstalo pohromadě všech šest skutečných párů. Při kontrole dalších fotografií stejných cílových zvířat však vydrželo pouze **50 z 54 skutečných párů**. Na soutěžních fotkách by varianta zrušila 375 vztahů. Po změně ostatních fotografií vstupujících do hodnocení se výběr zrušených vztahů viditelně měnil. Nejnižší Jaccardův index byl 0,621 při předem určeném minimu 0,9. Do fronty jsme tuto změnu nezařadili. `stability.csv` · `decision.json`

Tři adaptéry a rozdělení jedinců pocházejí z pokusu 151. Při spojování dvou skupin jsme tentokrát vzali průměr párových logaritmů poměrů šancí. Ke skóre těla přibyla kresba narovnaného hřbetu a podobnost čtyř anatomicky odpovídajících oblastí. Pár fotografií s alespoň 24 přímými shodami pigmentu mohl části opět propojit. [Protokol](protokol.md) · `calibration.csv`

```bash
OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=2 python -m experiments.salamander_dorsal_linkage
```
