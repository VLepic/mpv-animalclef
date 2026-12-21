# Co o rysovi vypovídá pozadí, tón snímku a kresba srsti

**Ze soutěžních fotek nešlo získat srovnatelné záběry stanoviště.** Ve zdrojové tabulce chybí kamera i lokalita. Žádný z 3 903 souborů nemá EXIF. U 913 z 946 soutěžních fotek je ověřená maska rysa. Ve vzdáleném okolí těchto masek vyšlo průměrně 99,85 % tmavých pixelů, při hranici nejvýše 10 ze 255 ve všech barevných kanálech. U 785 fotek splnily hranici všechny měřené pixely, u 868 alespoň 99 %. Na žádném soutěžním snímku nemělo strukturu potřebných osm buněk pozadí. V tréninkových datech prošlo jen 16 z 2 957 fotek. `image_summary.csv` · `coverage.csv`

Tón těla a silueta se dají změřit přímo v dodaných fotkách. **Hlavní pravidlo** snížilo párové skóre 135, když dvě fotky vykazovaly podobný tón i siluetu a slabou místní shodu srsti. Na prvním úplném panelu přidalo +0,00866 ARI, na druhém ztratilo 0,00026. Na 546 odložených fotkách jedinců mimo galerii nezměnilo žádnou dvojici. V soutěži by přidalo 297 párů a rozpojilo 554. Pro tento výsledek jsme další odevzdání nepřipravili. `evaluation.csv` · `decision.json`

## Hodnocení hlavního pravidla a samostatného tónu

Kontrola **tón a srst** vynechává podmínku podobné siluety. Při vysoké podobnosti tónu a slabé lokální kresbě může původní šanci shody snížit až čtyřikrát. Před vyhodnocením odložených identit byla zapsána jako samostatná kontrola s pevnou silou. V tabulce jsou změny druhového ARI proti 135. Poslední sloupec ukazuje nejhorší změnu této kontroly, pokud se při hodnocení vynechá kterákoli jedna známá identita. [Protokol a čas přidání kontrol](protokol.md) · `leave_one_out.csv`

| Hodnocená sestava | Známé fotky | ARI 135 | Změna hlavního pravidla | Změna pro tón a srst | Tón a srst po vynechání nejvlivnějšího rysa |
|---|---:|---:|---:|---:|---:|
| Úplný panel 135, směs odložených rysů | 946 | 0,34757 | +0,00866 | +0,00547 | −0,00812 |
| Úplný panel 136, omezený počet fotek na zvíře | 946 | 0,29660 | −0,00026 | +0,00905 | +0,00631 |
| Samostatná populace mimo galerii | 546 | 0,57208 | 0 | +0,00177 | −0,00034 |
| Samostatný panel A, 25 rysů | 460 | 0,69437 | −0,00016 | −0,00515 | −0,00564 |
| Samostatný panel B, 23 jiných rysů | 460 | 0,36907 | 0 | +0,00173 | −0,00007 |
| A a 486 soutěžních sousedů, první výběr | 460 | 0,69877 | +0,00004 | +0,01143 | −0,00112 |
| A a 486 soutěžních sousedů, druhý výběr | 460 | 0,67860 | +0,01945 | +0,02498 | +0,00643 |
| B a 486 soutěžních sousedů, první výběr | 460 | 0,40850 | +0,00139 | +0,00146 | +0,00035 |
| B a 486 soutěžních sousedů, druhý výběr | 460 | 0,38758 | +0,00218 | +0,00259 | −0,00035 |

Samotný panel A ztrácel i po vyloučení kteréhokoli rysa, od −0,00564 do −0,00038. V obou jeho směsích získalo naopak přesně stejných 460 označených fotek. Dvě úplné sestavy sdílejí 801 snímků a 48 identit. Přidání soutěžního okolí mění výchozí sousedy a skupiny, proto se čtyři směsi nemohou počítat jako čtyři nové nezávislé populace. Kontrola tónu a srsti na dřívějším 384snímkovém holdoutu také mírně ztratila (−0,00010), na vyváženém panelu ztratila 0,00203. Na skutečné soutěžní sadě by přidala 389 párů a zrušila 1 470. Její přenos lze dále ověřovat při zachování pevného pravidla. `photo_roles.csv.gz` · `test_predictions.csv`

Pro podmnožiny známých zvířat mimo galerii ve čtyřech směsích vyšly změny kontroly tónu a srsti postupně +0,02923, +0,01883, +0,00328 a −0,00332. Původní skupiny zůstaly při těchto měřeních spočtené v celé směsi. Hodnotila se jen označená část. Samotné odstranění dvou původních příznaků zakrytého okolí z párové regrese 135 dalo na obou úplných panelech −0,00071 a +0,01331 a na všech čtyřech směsích postupně +0,03028, −0,02374, −0,04966 a −0,04118. `evaluation.csv`

Po prvním přehrání jsme ověřili zvlášť obě složky tónové kontroly. Samotná penalizace podobného tónu přinesla na prvním a druhém úplném panelu −0,00784 a +0,00125. Samotná penalizace slabé kresby získala −0,00899 a +0,05856. Volně naučená změna logitu ze společného tónu a siluety dala při slabé kresbě kladný koeficient +1,857 a při silné kresbě záporný −0,688. Na úplných panelech změnila ARI o +0,01352 a −0,00180. Jednoduchá interpretace snímkového režimu jako jednotné penalizace se tak nepřenesla. `rules.json` · `evaluation.csv`

## Chybovost při srovnatelném výchozím skóre

U párů se stejnou známou stranou, slabou místní shodou srsti a původním párovým skóre alespoň 0,30 jsme srovnali silnou shodu tónu i siluety s ostatními případy. Kontrolní páry jsme převážili podle pásem původní pravděpodobnosti širokých 0,05 a příslušnosti ke stejné skupině 84. Ve smíšeném úplném panelu bylo chybných 31 ze 76 silných shod (40,8 %), odpovídající kontrola dosáhla 48,0 %. Ve druhém úplném panelu vyšlo 28 z 51 (54,9 %) proti 62,6 %. Samostatně mimo galerii bylo chybných 9 ze 46 (19,6 %) proti 23,6 %. Tyto tři kontroly nepodporují obecné pravidlo, že podobný způsob zobrazení způsobuje při srovnatelném skóre častější záměny. Osvětlení, režim snímače a přirozené zbarvení zvířete se z histogramu samotného oddělit nedají. `matched_error.csv`

## Co bylo skutečně měřitelné

Pro pozadí jsme z každého celého obrazu vynechali kraje, dolní pás a okolí dilatované SAM masky. U buněk obsahujících jen pozadí s dostatečným kontrastem jsme porovnali rozložení jasu a jeho náskok před čtyřmi posunutými přiřazeními sousedních buněk. Ze všech učících párů známých různých rysů byl pro prostorovou kontrolu způsobilý jediný. Kvantilová kalibrace z něj nemohla rozlišit nízkou a vysokou shodu. Na čtyřech směsích 164 i v celé soutěži nebyla měřitelná ani jediná dvojice. Náhodná výměna všech pixelů zvířete ve 40 skutečných snímcích změnila vypočtený příznak pozadí přesně o nulu. U 24 syntetických scén zůstala po změně expozice shoda správně zarovnaného pozadí nejméně 0,99994, po posunutí byla nejvýše 0,03533. `pair_coverage.csv` · `input_controls.csv`

Místní podporu srsti jsme převzali z výpočtu 83 nad maskovanými těly v 64. U dvou snímků téhož známého boku použijeme v každém směru průměr až dvanácti nejlepších shod lokálních deskriptorů a vezmeme slabší směr. Chybějící či protilehlý bok se za slabou shodu nevydává a pravidlo na něj nezasáhne. V soutěžní sadě lze takto porovnat 172 465 dvojic ze 446 985. Původní pokus 86 ověřoval, na které straně hranice masky leží body u přímo přijatých spojení HSU. Zde se zkouší dodatečná informace na všech párech regrese 135, včetně těch, které teprve mohou přispět ke sloučení větších skupin. [Původ lokální kresby](../83_lynx_flank_gallery/README.md) · [Ověření bodů vůči masce](../86_lynx_foreground_merges/README.md) · [Výchozí model](../135_lynx_masked_miew/README.md)

Tón vypočítáváme jako neuspořádaný histogram jasu a barevných složek a podíl téměř šedých pixelů pouze v erodované masce těla. Siluetu reprezentuje obsazenost na mřížce 16 × 16, bez kresby. Kvantily pro škálování měly 57 900 učících párů různých rysů s oběma tělovými příznaky a 21 183 s dostupným porovnáním srsti. Regrese a hranice příznaků se počítaly na 479 snímcích 15 vývojových identit. Síla hlavního pravidla se vybírala na pěti pohledech na dalších 13 kalibračních identit. Vyšla hodnota ln(4). Párový práh 0,30 a průměrná vazba zůstaly podle 135. Učení, kalibraci a hodnocení jsme oddělili po celých zvířatech. Původní rozhodnutí 135 jsme přesně zopakovali na všech pěti kalibračních sestavách a všech čtrnácti dalších predikcích. `training_quantiles.csv` · `calibration_settings.csv` · `reproduction.csv`

```bash
export OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3 OMP_NUM_THREADS=2
export PYTHONPATH=/workspace:/workspace/models/lightglue_dependencies
python -m experiments.lynx_camera_background background
python -m experiments.lynx_camera_background appearance
python -m experiments.lynx_camera_image_checks
python -m experiments.lynx_camera_background_eval
```
