# Markovovo shlukování rysích fotografií

Původní postup 135 jsme přesně obnovili na všech patnácti sestavách včetně čtyř kalibračních variant s vynechanou částí snímků. Podobnosti těl jsme poté použili k výpočtu toku mezi fotografiemi. Na obou úplných odložených sadách po 946 snímcích nové shlukování snížilo druhové ARI o **0,07632 a 0,05711** vůči 135. U rysů mimo původní galerii kleslo o **0,20267**. Soutěžní verze by vytvořila 27 skupin a přidala 23 799 a odebrala 13 309 párových vztahů. Do fronty jsme ji nezařadili. `evaluation.csv` · `reproduction.csv` · `decision.json`

Na pěti překrývajících se kalibračních sadách zvítězilo u obou grafů sousedství 32 a exponent 1,8. Ani nejlepší vážený graf na kalibraci původní metodu nepřekonal. Průměrná změna na celých panelech byla −0,28886, při hodnocení nejvýše dvaceti fotek každého zvířete −0,09586. Jednotkové váhy hran dopadly hůře v obou případech. Samostatnou kontrolou výpočtu jsou dvě oddělené syntetické skupiny s rovnocennými cílovými vrcholy. `settings.csv` · `leave_one_out.csv` · [Protokol](protokol.md)

```bash
OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=2 python -m experiments.lynx_markov_flow
```
