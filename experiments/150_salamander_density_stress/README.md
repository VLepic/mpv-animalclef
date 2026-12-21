# Velké mločí skupiny sestavené shlukováním označených dat

Na 24 sestavách po 689 známých fotografiích vzniklo 25 čistě hřbetních skupin s alespoň 12 snímky. V cíleně obohacených sestavách našel HDBSCAN skupiny až se **43 snímky, 38 skutečnými jedinci a šesti skutečnými páry**. V největší rovnoměrně vzorkované skupině patřilo všech 20 snímků různým mlokům. Sestavy tak dávají ke kontrole velkých zásahů přirozené skupiny se známými štítky. `group_inventory.csv` · `selected_groups.csv` · [Protokol](protokol.md)

| Výběr panelu | Snímky | Různé dny | Skuteční jedinci | Skutečné páry | Páry s alespoň 8 / 24 přímými shodami |
|---|---:|---:|---:|---:|---:|
| Rovnoměrný | 20 | 16 | 20 | 0 | 23 / 0 |
| Podle maskovaného těla | 42 | 27 | 38 | 5 | 122 / 6 |
| Podle dvou embeddingů HSU | 37 | 23 | 33 | 5 | 94 / 6 |
| Společné pořadí podobnosti | 43 | 27 | 38 | 6 | 131 / 7 |
| Skutečná soutěžní skupina | 52 | 30 | neznámé | neznámé | 169 / 16 |

Čtyři předem vybrané skupiny sdílejí většinu fotek. Po odebrání duplicit v nich bylo **44 snímků od 39 jedinců, 939 různých párových vztahů a šest skutečných párů**. Jejich velikost a četnost geometrických shod lze přímo porovnat se soutěžní skupinou. Ověření začátku HDBSCAN na obou panelech 142 dalo přesnou párovou shodu. Pro další test jsou všichni jedinci vybraných skupin vyřazeni z nového učení. `overlap.csv` · [Navazující protokol](../151_salamander_connected_recaptures/protokol.md)

```bash
export PYTHONPATH=/workspace:/workspace/models/lightglue_dependencies
export TORCH_HOME=/config/home/.cache/torch OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=2
python -m experiments.salamander_density_stress
```
