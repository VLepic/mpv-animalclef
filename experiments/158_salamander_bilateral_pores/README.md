# Rozpoznání hřbetů mloků podle pórů na obou žlázách

Obě žlázy byly použitelné na **1 114 z 1 175** hřbetních snímků, včetně všech 52 fotografií v největší soutěžní skupině. Na přísně odložených jedincích se při přidání obou žláz k tělu a pigmentu zvýšil počet správných prvních sousedů ze **121 na 127 ze 137**. Mezi snímky pořízenými v různých letech vzrostl z 63 na 68 z 86. Párová průměrná přesnost na všech 29 646 dvojicích se zvýšila z 0,797 na 0,818. Samotné póry dosáhly 0,510. Datum ani jiné snímky v dotazované skupině do párového skóre nevstupují. `retrieval.csv` · `coverage.csv`

Na čtyřech označených panelech hlavní pravidlo správně odstranilo **348 ze 348 různých přerušených párů** a zachovalo všech šest skutečných párů v cílových skupinách. Druhové ARI celých panelů vzrostlo o 0,01402 až 0,02604. Panely sdílejí většinu dotčených fotek. V oddělené čisté kontrole pravidlo zachovalo 113 ze 116 skutečných párů a u dalších fotografií cílových jedinců 52 z 54. `summary.csv` · `panel_ari.csv` · `groups.csv`

Na samotné soutěžní skupině by se rozpojilo 416 vztahů. Když stejný postup dostal jiné okolní fotky a v původní skupině zůstalo 51 společných snímků, v jednom srovnání vybral jen 239 řezů oproti původním 407 na těchto snímcích. Jaccardův index byl 0,429 při předem určeném minimu 0,9. Do fronty jsme toto dělení nezařadili. `stability.csv` · `decision.json`

Po nalezení obou žláz jsme na jedné polovině dlaždic registrovali tmavé póry a na druhé měřili shodu místního šedého vzoru. Obě poloviny se vyměnily. Jako kontrola sloužila opačná, zrcadlená žláza. U fotek bez podkladů pro obě strany se použilo skóre těla. Každý ze tří párových modelů využívá odpovídající adaptér z 151 a vlastní zcela oddělenou kalibraci. [Protokol](protokol.md) · `thresholds.csv`

```bash
export OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=2
python -m experiments.salamander_bilateral_pores
python -m experiments.salamander_bilateral_evaluation
```
