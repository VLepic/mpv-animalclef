# Kresba štítků na želví hlavě

Na kalibraci nabídla geometrie štítků šest sloučení. První dvě přidala po sedmi správných párech, každé u jiné želvy. Třetí přidalo 21 chybných párů. Žádný práh současně nedosáhl 95% přesnosti a nepomohl třem různým želvám. Soutěžní skupiny jsme podle štítků neupravili. `proposals.csv.gz` · `thresholds.json` · `decision.json`

SAM poskytl použitelnou hlavu u 3 793 ze 4 064 různých snímků. Z 1 564 dříve zpracovaných snímků jsme převzali uložené výsledky a pro 2 500 nových jsme segmentaci dopočítali. Alespoň pět oblastí s měřitelným středem mělo 2 265 fotek. V soutěži měla masku 483 z 500 fotek a pět oblastí 295. Při srovnání 40 hlav s jejich pootočenou a zmenšenou kopií se vždy zarovnaly alespoň dvě další oblasti mimo trojici použitou k odhadu transformace. Medián činil 11,5 dalších oblastí. Po promíchání tvarových příznaků při zachování poloh středů vyhovělo i 38 ze 40 kontrol. `masks.csv` · `region_counts.csv` · `synthetic.csv`

Na celkem 77 442 různých dvojicích jsme spočítali geometrickou shodu i podobnost tělových embeddingů. Ze 3 866 kalibračních párů mělo 557 dostatečný geometrický doklad. AP párového pořadí na těchto stejných 557 dvojicích činilo 0,266 u samotné geometrie, 0,922 u tělových embeddingů a 0,926 při kombinaci. Na panelu 2019–2020 vyšlo ve stejném pořadí 0,443, 0,991 a 0,988. Párová AP hodnotí pořadí dvojic. Sloučení dvou skupin může ovlivnit mnoho dalších vztahů. `pair_quality.csv` · `evaluation.csv`

Učení párového skóre použilo 451 snímků 67 želv a kalibrace 229 snímků 41 jiných želv. Žádná z těchto identit se nevyskytuje mezi 206 různými odloženými jedinci. Tělová kontrola bez požadavku na čitelnou hlavu dosáhla při kalibraci 38/40 správných přidaných párů. Na pěti fotkami oddělených sadách přidala 101/109, 91/110, 53/79, 46/85 a 71/93 správných párů. Její samostatné ověření pokračuje v pokusu 124. [Protokol](protokol.md) · `photos.csv` · [Přenos tělové metody](../124_turtle_reciprocal_body/README.md)

```bash
python -m experiments.turtle_scute_data inventory
/config/home/.venvs/sam3/bin/python -m experiments.turtle_scute_data heads
PYTHONPATH=/workspace:/workspace/models/lightglue_dependencies TORCH_HOME=/config/home/.cache/torch python -m experiments.turtle_scute_data parent
python -m experiments.turtle_scute_regions
python -m experiments.turtle_scute_pairs
python -m experiments.turtle_scute_eval
```
