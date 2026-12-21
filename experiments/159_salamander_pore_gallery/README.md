# Ověření identity mloka podle těla a obou příušních žláz

Z 244 fotografií odložených jedinců metoda při dostupnosti galerie přijala **48 přiřazení a všech 48 bylo správných**. Odpovídala 19 různým mlokům. Samotné tělo přijalo 44 správných přiřazení u 18 jedinců a předchozí pravidlo 81 přijalo 34 u 11. Po skrytí všech referencí dotazovaného jedince kombinovaná metoda jednou nesprávně přijala jiné jméno. U obou kontrol se to nestalo. Přiřazení používá shodu jména ze tří obrazových porovnání a náskok vůči konkurenčním jménům v obou směrech. `quality.csv` · `thresholds.json`

Na 391 soutěžních hřbetech přiřadila metoda 74 jmenovaných fotografií. U skupiny 52 snímků prošly jen dva snímky a oba dostaly stejné jméno. Ani mimo tuto skupinu nešlo na základě přijatých jmen spojit dvě celé soutěžní skupiny. U sloučení byl na označených snímcích zcela vyřazených z učení i kalibrace jeden různý nový pár a ten byl správný. V soutěži zůstala původní predikce, bez odevzdání. `summary.csv` · `large_groups.csv` · `evaluation.csv` · [Protokol](protokol.md)

```bash
OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=2 python -m experiments.salamander_pore_gallery
```
