# Prostředí při fotografování mloků ve stejný den

Z 9 931 stejně datovaných párů v označeném tréninku a 2 479 v soutěži jsme porovnali barvy prostředí, okolí masky zvířete a geometrické shody SIFT mimo zvíře. Na hlavním holdoutu měla kombinace zvířete a prostředí mírně lepší AP mezi pohledy, ale přidala pět chybných párů a žádný správný. Soutěžní variantu jsme neodeslali.

| Model s vyloučením hodnocených dnů | AP mezi pohledy na hlavním holdoutu | Nové správné / chybné páry na hlavním holdoutu | Změna ARI na hlavní / doplňkové sadě | Nové páry v soutěži |
|---|---:|---:|---:|---:|
| Prostředí | 0,17904 | 0 / 0 | 0,00000 / 0,00000 | 20 |
| Zvíře | 0,25358 | 0 / 6 | −0,00406 / +0,01379 | 30 |
| Zvíře a prostředí | 0,26865 | 0 / 5 | −0,00339 / +0,01862 | 19 |

Na hlavních 384 fotkách bylo 1 012 dvojic ze stejného dne, z toho 75 správných. Mezi různými pohledy to bylo 32 správných z 293 dvojic. Při zvolené kalibrační přesnosti kombinovaný model nepřijal žádný takový mezihledový pár. V rámci všech pohledů přijal 41 správných a tři chybné přímé shody. Přímé shody nově přidané mezi výchozí skupiny a jejich nepřímé vztahy přesto zhoršily ARI. U konzervativní varianty se spojením pouze dvou jednotlivých fotek se na hlavní sadě nic nezměnilo.

Ve třech částech podle dne se trénovací i kalibrační fotky z hodnocených dní úplně vyloučily. Identity zůstaly oddělené podle protokolu 49. Extrakce vynechala dilatovanou SAM masku a body, jejichž okolí sahalo do zvířete. Fotky ze stejného místa mohou ukazovat různé jedince. `evaluation.csv` · `calibration.csv` · `decisions.json` · [Protokol](protokol.md)

Reprodukci spustí `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m experiments.capture_scene` a následně `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python -m experiments.capture_verifier`.
