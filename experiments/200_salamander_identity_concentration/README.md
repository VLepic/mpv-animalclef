# Kolik skutečných shod může skrývat skupina 52 mloků?

Ve skupině jsme našli **38 fotografií, z nichž žádnou dvojici dostatečně nespojuje ani jeden ze tří obrazových modelů**. U všech 23 odložených mloků měla taková množina nanejvýš dvě fotky na zvíře. Jestliže tato vlastnost platí i pro každého jedince v soutěžní skupině, skupina obsahuje nejméně 19 jedinců a žádný v ní nemá více než sedm fotografií. Při této podmínce by dělení podle těla a pigmentu z pokusu 149 mohlo mezi 1 289 přerušenými vztahy ztratit nejvýše **56 pravých párů**. Proto podporujeme jeden soutěžní pokus s tímto rozdělením. `stress.csv` · `pair_bounds.csv` · [Kandidát 197](../197_salamander_anchored_large_groups/README.md)

Z těchto 38 fotografií pořízených ve 24 dnech lze utvořit 703 různých dvojic. Ve všech 52 fotografiích přesáhlo společný práh 54 z 1 326 dvojic. `podpora_dvojic.png` · `witness_38.csv` · `witness_pair_support.csv`

## Co se ověřilo na známých jedincích

U každého z modelů 158 jsme použili jeho vlastní vývojovou kalibraci. Pro každého mloka a pro každou trojici jeho hřbetních snímků jsme získali nejlepší z jejích tří párových skóre. Prahem byla nejnižší taková hodnota u kteréhokoli kalibračního jedince. U každého modelu bylo v kalibraci 17 mloků s alespoň třemi snímky. Samostatné modely tento práh na společných 23 odložených zvířatech porušily u 0, 5 a 4 jedinců. Společná mírnější kontrola vyžadovala jedinou přijatelnou dvojici v trojici alespoň podle jednoho modelu. Tu splnilo **146 ze 146 známých trojic**. Ze 74 trojic ze tří odlišných dnů připadlo 56 na mloka 134. Pouze devět zvířat mělo fotografie alespoň ze tří různých dní. Nejdelší známá řada měla osm fotek z osmi dnů, soutěžní skupina zahrnuje 30 dnů. `subset_controls.csv` · `held_longitudinal.csv` · `limits.csv`

Odhad předpokládá přenos společné obrazové podmínky **na každé zvíře ve skupině**. V následné studii 202 jsme nové regrese těla, pigmentu a žláz učili ve třech rotacích. Každého z 69 známých mloků se třemi a více snímky jsme právě jednou zcela vynechali z učení i kalibrace. Tři z nich měly trojici vzájemně slabých záběrů a žádný čtyři. Původní nulová četnost porušení u 23 jedinců se tedy na všech 69 neopakovala. [Nezávislé měření a důsledky pro řez 149](../202_salamander_crossfit_concentration/README.md)

Spočítali jsme i případ, kdy by u jednoho mloka mohly všechny dvojice tří snímků vypadat velmi odlišně. Mezi 52 snímky je při této slabší podmínce možných nejméně 13 zvířat, maximálně deset fotek jednoho jedince a nejvýše 101 přerušených pravých párů pro řez 149. Zcela zmrazené embeddingy samotné k podobnému závěru nevedou. Pokus 201 připouští 47 snímků jediného jedince podle tělového MiewID. `stress.csv` · [Nezávislá kontrola zmrazených embeddingů](../201_salamander_frozen_concentration/README.md)

| Kolik vzájemně obrazově slabých snímků může mít týž mlok | Přípustné množiny jedné identity | Horní mez skutečných párů ze všech 1 326 | Nejvýše přerušených pravých ze 235 u řezu na dvě skupiny | Ze 454 u řezu podle pórů | Z 1 289 u řezu podle těla a pigmentu |
|---|---:|---:|---:|---:|---:|
| Dva | 5 436 | 65 | 17 | 25 | 56 |
| Tři | 153 829 | 111 | 27 | 41 | 101 |

Výpočet zachovává potvrzenou přímou shodu mezi dvěma soutěžními fotkami a odděluje různé referenční identity 105 a 233. Vyjmenovali jsme každou přípustnou množinu, která by mohla představovat jedno zvíře. Pak jsme spočítali horní mez přes všechna jejich možná rozdělení, včetně více současně početných jedinců. Pro počet skutečných párů jde o celočíselnou horní mez z lineární relaxace. Pro velikost jednoho zvířete samostatný celočíselný výpočet našel řešení shodné s horní mezí. `pair_bounds.csv` · `dual_weights.csv`

## Dopad na ARI a rozhodnutí

Pro výpočet jsme použili skutečné počty predikovaných párů mezi zbývajícími 637 soutěžními fotkami po 107 i 146. Jejich správnost a četnost skutečných párů jsme přenesli ze tří různých označených sestav 197. Při dvou povolených vzájemně slabých fotkách vyšla dolní mez změny průměru čtyř druhových ARI od **+0,0149 do +0,0345**, pokud uvnitř a vně skupiny nejsou další fotky téhož zvířete. Při 520 předpokládaných pravých párech přes hranici skupiny byla dolní mez +0,0058 až +0,0196. Při třech slabých záběrech a 520 takových vztazích se dolní mez pohybovala od −0,0030 do +0,0120. Jsou to meze ve výslovně uvažovaných scénářích na celé populaci. Veřejný ani soukromý výsledek tento výpočet neurčuje. `context_bounds.csv` · `../197_salamander_anchored_large_groups/backgrounds.csv`

Ověřili jsme také opačný případ. V 281 sestavených příkladech, kde sedm nebo osm z dvanácti skutečných fotografií patřilo mloku 134 a přímé shody dovolily řez 149, vyšly obrazové horní meze mezi 23 a 39 pravými páry ze 66. Skutečné počty byly mezi 21 a 31 a ve všech příkladech se do odhadnuté meze vešly. Na 276 z těchto 281 sestav řez 149 snížil ARI. Sestavy se mnohokrát opírají o tutéž dlouhou sérii mloka 134. Typ škody, který je tam skutečně vidět, stojí za výpočtem pro celou skupinu 52. `real_mixtures.csv` · `../197_salamander_anchored_large_groups/dominant_149.csv.gz`

Soutěžní řez podle 149 ponechává ve stejné skupině i 5568 a 5594, nejsilnějšího partnera kotvy 233 z oddělené metody 198. Zachovává dvojici 5445 a 5890, kterou společně oddělil dřívější postup 153. U středně silného návrhu 5445 a 5973 se výsledné skupiny liší. `../198_salamander_anchored_peel/test_neighbours.csv` · `../197_salamander_anchored_large_groups/test_partitions.csv`

Dvě fyzicky ověřené různé identity dokazují přímo jen směs. Žádná plně označená velká přirozeně vzniklá skupina v pokusu 197 neměla stejnou dvojici nezávislých referenčních důkazů. Rozšíření místního výsledku na soutěž se opírá také o obrazovou strukturu napříč mnoha fotkami a o samostatné zátěžové testy. Do fronty vybíráme jediný rozsáhlejší řez. [Původní protokol](protokol.md) · [Následné zátěžové kontroly](citlivost_protokol.md) · [Ověření menšího řezu kotvy](../198_salamander_anchored_peel/README.md)

```bash
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
/opt/venv/bin/python -m experiments.salamander_identity_concentration
/opt/venv/bin/python -m experiments.salamander_concentration_stress
/opt/venv/bin/python -m experiments.salamander_concentration_pairs
/opt/venv/bin/python -m experiments.salamander_concentration_mixtures
/opt/venv/bin/python -m experiments.salamander_concentration_figure
```
