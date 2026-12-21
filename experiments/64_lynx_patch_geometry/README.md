# Geometrické ověření srsti na snímcích stejného boku

Na společném holdoutu 384 rysích fotografií obě metody ponechaly výchozí ARI 0,37264. Na doplňkových 512 fotkách přidaly shodně jeden správný a dva chybné páry. Pro soutěžní soubor navrhuje geometrická varianta 62 dalších vztahů, jejich přínos výsledky na označených snímcích nepodporují. Odevzdání jsme nevytvářeli.

Z 3 903 fotografií jsme připravili příznaky DINOv3 ViT-L/16 z vrstev s indexy 8 a 17. Snímky bez úspěšné SAM masky nedodávají lokální korespondence. U platných snímků vybíráme jeden bod s lokálním kontrastem v každém okně 2 × 2 tokeny. Párujeme je vzájemně nejbližšími deskriptory s odstupem od druhé shody, geometrii ověřujeme afinní podobnostní transformací v RANSAC. Model dostává počet korespondencí, inliery, jejich prostorový rozsah, podíl a podobnost.

| Sada | Páry kandidátů | Párové AP základní / s geometrií | Nově spojené páry základní / s geometrií |
|---|---:|---:|---:|
| Společný holdout | 2 252 | 0,83713 / 0,83298 | 0 / 0 |
| Doplňkový holdout | 3 616 | 0,90181 / 0,90223 | 3 / 3 |
| Soutěž | 7 170 | skryté identity | 60 / 62 |

Model a prahy vycházejí z oddělených identit z pokusu 43. Na společném holdoutu používáme archivované soutěžní shlukování, na doplňkové sadě starší samostatné shlukování LoRA. Fotky doplňkové sady leží mimo společný holdout a mimo trénovací a kalibrační identity tohoto pokusu. Oba holdouty mohou obsahovat různé fotky téhož rysa. [Protokol](protokol.md) · `evaluation.csv` · [Extrakce](../lynx_regions.py) · [Model](../lynx_geometry.py)

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python -m experiments.lynx_regions
OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=3 python -m experiments.lynx_geometry
```
