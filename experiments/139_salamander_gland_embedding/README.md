# Učené rozpoznávání žlázy za okem napříč pohledy

Naučený popis žlázy našel při výběru deseti nejlepších kandidátů v každém směru **107 ze 523** pravých dvojic na prvním panelu a **143 z 506** na druhém. Samotné zarovnání map teček našlo 62 a 61. Sjednocením obou výběrů a výběru z modelu na syntetických deformacích získáme 173 a 212 pravých dvojic. Při následném rozhodování o identitě je přesnější detailní geometrie teček. Přidání naučeného vektoru do stejné párové regrese zhoršilo AP na obou panelech. `shortlist.csv` · `retrieval.csv`

| Hodnocení na jiných jedincích | První panel | Druhý panel |
|---|---:|---:|
| AP naučeného vektoru pouze po umělých deformacích | 0,01005 | 0,0175 |
| AP vektoru po učení na skutečných dvojicích | 0,02372 | 0,0228 |
| AP detailní geometrie na společně vybraných kandidátech | 0,04560 | 0,0740 |
| AP geometrie v kombinaci s naučenými vektory | 0,02707 | 0,0473 |

Na jedné kalibraci dosáhla geometrie při opravě alespoň tří různých mloků nejvýše 37,5 % správně doplněných párových vztahů, na druhé 47,4 %. Kombinovaný model dosáhl nejvýše 9,4 % a 33,3 %. Žádná větev nedosáhla požadované 90% přesnosti. Přeskupení pro soutěž nevzniklo. `calibration.csv` · `evaluation.csv` · `decision.json`

Používáme zarovnaný obraz pravé žlázy a masku z měření 102. Síť dostává lokální tmavé detaily a obrys. V každém z dvojice oddělených tréninků viděla nejprve 160 dávek dvou uměle deformovaných kopií stejného výřezu. Dalších 100 dávek kombinuje tento úkol se skutečnými páry stejného zvířete shora a zprava. Pro porovnání původních teček jsme přepočítali všechna zarovnání a na 10 896 uložených soutěžních kandidátech ověřili reprodukci s největší odchylkou 0,00000021. Stejná množina kandidátů slouží všem porovnávaným párovým regresím, ostatní dvojice při vyhledávání dostávají nulu. [Protokol](protokol.md) · `training.csv` · `reproduction.csv`

```bash
export OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=2
python -m experiments.salamander_gland_embedding
python -m experiments.salamander_gland_embedding_eval
```
