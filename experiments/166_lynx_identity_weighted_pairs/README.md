# Omezení vlivu často fotografovaných jedinců při učení rysí regrese

Při zastropování na ekvivalent dvaceti fotek každého rysa se v učení maskované větve snížil podíl nejčastějšího rysa na váze správných párů z **83,8 % na 21,0 %**. Celkový podíl váhy správných párů přitom zůstal 30,94 %. Změna v naučené regresi způsobila příliš rozsáhlá sloučení. Na dvou úplných panelech po 946 obrázcích kleslo druhové ARI proti 135 o **0,10147 a 0,06616**. Mírnější strop 60 snímků ztratil také na obou panelech. `training_weights.csv` · `evaluation.csv`

Všechny čtyři směsi s reálnými soutěžními sousedy se proti stejnému modelu 135 zhoršily, o 0,03918 až 0,15007. Ve skutečné soutěžní sestavě by primární varianta přidala 54 660 párů a odstranila 1 469. Práh zvolený na pěti kalibračních sestavách zůstal na 0,30 u původního i primárního modelu. Pořadí jednotlivých párů na prvním úplném panelu přitom nepatrně zlepšilo AP z 0,44635 na 0,44875, na druhém kleslo z 0,40947 na 0,38661. Varianty jsme nezařadili do fronty. `mixed_evaluation.csv` · `ranking.csv` · `rules.json` · `decision.json`

Průměrování třídních vah zachovává poměr správných a chybných párů v každé větvi odděleně. U jedince se při modelování omezeného počtu jeho fotek používá výběr bez vracení. Při třech vláknech BLAS se na učící sadě reprodukuje původní regrese a na úplných panelech původní přiřazení. `reproduction.csv` · [Protokol](protokol.md)

```bash
export OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=2
python -m experiments.lynx_identity_weighted_pairs
python -m experiments.lynx_identity_weighted_pairs --mixed
```
