# Rychlost segmentace SAM 3.1

Měření 17. 11. 2026 během segmentace SeaTurtleID2022 na RTX 5070 Ti.
Současná rychlost byla přibližně 5.8 snímku/s, tedy 172 ms na snímek.

| Krok | Průměrný čas |
|---|---:|
| Načtení zdrojového souboru | 0.79 ms |
| Dekódování RGB | 0.71 ms |
| Komprese RGB výřezu do PNG | 9.65 ms |
| Zápis PNG | 0.64 ms |

Čtení a dekódování: 160 snímků, celkem 2.97 MiB, vybraných před aktuální
pozicí segmentace. Komprese a zápis: 32 skutečných výřezů do dočasné složky
na stejném výstupním share. P95 čtení bylo 1.08 ms, P95 zápisu 0.94 ms.
V osmi jednosekundových vzorcích bylo GPU vytížené průměrně 78.5 %.

**Závěr:** v tomto běhu není disk hlavní brzda; většinu času zabírá inference
a zpracování SAM. PNG komprese je menší část režie. Časy zahrnují systémovou
cache a nejsou benchmarkem surové rychlosti disku ani studeného načítání modelu.
Diagnostické `fsync` trvalo v průměru 25.68 ms; produkční smyčka ho nevolá
po každém snímku, takže tento čas nelze přičítat ke každému běžnému zápisu.

Zdroj: `../outputs/animal_sam_ablation/io_probe.json`.
