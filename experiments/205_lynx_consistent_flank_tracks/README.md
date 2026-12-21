# Lze potvrdit stejnou skvrnu na třech fotografiích rysa?

**Žádné nové sloučení v soutěži nesplnilo obrazovou podmínku na základu 107 ani po 189.** Z 946 soutěžních fotografií vzniklo přes hranici skupin 740 různých způsobilých trojic. U tří se při rozlišení 288 px podařilo samostatně zarovnat každou ze tří dvojic, ale žádný klíčový bod nešel propojit přes všechny tři fotografie ve střední části boku. Po opakované extrakci z originálů při 720 px mělo devět trojic všechna tři párová zarovnání. Sedm z nich nemělo společné místo, dvě měly jedno. K ověření transformací byla třeba dvě prostorově oddělená místa. `candidate_triplet_accuracy.csv` · `720/candidate_triplet_accuracy.csv`

**Geometrii jsme uměli skutečně změřit.** Uvnitř již spojených soutěžních skupin přešlo při nejvolnější toleranci 6 px 28 trojic při 288 px a 37 při 720 px. Na 615 různých trojicích stejného známého odloženého rysa uvnitř skupiny uspěly v prvním měření dvě. Druhé měření prověřilo 235 původně geometricky dostupných z těchto trojic a uspělo u sedmi. Rozdíl mezi úspěchem a selháním lze přezkoumat na uložených souřadnicích obou kontrolních míst a třech transformačních maticích, pokud byly odhadnutelné. `within_triplet_accuracy.csv` · `720/within_triplet_accuracy.csv` · `720/track_examples.json`

## Co bylo nové

Pokus 117 vyžadoval dvě silné dvojice bez společné fotografie. Pokus 193 ověřoval svědky při přesunu snímku. Zde se tři různé fotografie jedné strany těla musí shodnout na stejných dvou bodech v boční části masky zvířete. Každý bod musí mít uzavřenou posloupnost vzájemných RootSIFT shod A–B–C–A. Před odhadem transformací vyřadíme z každé dvojice obě kontrolní místa i jejich okolí o poloměru 5 px. Změříme chybu oboustranné projekce a chybu uzavření transformací ze všech tří pohledů. Body zachycují místní strukturu srsti a nemají ruční anotaci konkrétních skvrn. [Protokol před měřením](protokol.md) · [Pokus 117](../117_lynx_two_geometric_matches/README.md) · [Pokus 193](../193_lynx_two_sided_relocation/README.md)

Kandidát může využít pouze tři skutečné fotografie uvnitř dvou právě hodnocených skupin. Žádná galerie ani třetí skupina neposkytuje náhradní referenci. Zdroj i cíl mají nejvýše šest členů a sloučení přidává nejvýše 16 vztahů. Pro návrhy se používají původní MiewID sousedé a přímé přísné obrazové hrany 194, pokud jsou oba konce přítomny přímo v panelu. Rozhodnutí využívá výhradně původní přidělení skupin, orientaci, obraz a masku. Přijaté skupiny se mohou sloučit jen jednou. [Výpočet obrazových shod](measure.py) · `new_pairs.csv.gz`

## Kalibrace a přenos

Čtyři trénovací sestavy obsahovaly dohromady 15 rysů, čtyři kalibrační sestavy 13 jiných a pět odložených panelů 49 dalších. Kontrola přímo ověřila oddělení těchto tří skupin identit. Oba úplné panely po 946 známých snímcích sdílejí 801 fotografií a 48 identit. Dvě směsi mají po 420 známých a 526 soutěžních snímcích, navzájem různé známé identity a 106 společných soutěžních fotografií. `populations.csv`

| Ověření | Původní RootSIFT na dlaždici 288 px | Nové deskriptory na dlaždici 720 px |
|---|---:|---:|
| Různé trojice mezi skupinami ve všech sestavách | 5 615 | 278 s alespoň dvěma původními hranami |
| Úplně známé odložené trojice stejného rysa přes hranici skupiny | 454 | 103 ze 454 |
| Z nich se všemi třemi platnými párovými transformacemi | 39 | 61 |
| Z nich s oběma vzdálenými stopami a nezávislými fity | 5 | 18 |
| Z nich s vyhovující projekcí i uzavřením do 6 px | 0 | 0 |
| Přijaté soutěžní trojice přes hranici skupiny | 0 | 0 |

Mezi 1 121 různými známými odloženými trojicemi přes hranici skupiny, které obsahovaly různé rysy, neprošla ani jedna již podmínkou dvou původních hran. Sekundární kontrola tak na této sadě neměla samostatné odložené negativní trojice přes hranici. Jako další kontrola uvnitř skupin byly dostupné tři známé negativní trojice se dvěma původními hranami. Ani u jedné neprošel cyklus. Ve dvou směsích 720 px prošly při 6 px tři trojice s neúplně známou příslušností. Nad 107 by vzniklo pět různých párů, po 189 dva. U žádného z těchto přidaných párů jsme neměli oba pravé štítky. `720/candidate_triplet_accuracy.csv` · `720/unique_pair_evaluation.csv`

Na trénovacích rysích nenašel žádný z prahů 2, 4 ani 6 px v obou rozlišeních způsobilé sloučení. Zafixované pravidlo ponechalo oba základy. Změna ARI byla **0** na obou úplných panelech, 546 fotkách mimo galerii a v obou směsích. Přesnost přijatých změn nelze z nulového počtu spočítat. Při vyšším rozlišení měla nejlepší z 18 kompletně odhadnutých známých trojic na plných panelech maximální chybu projekce 7,01 px i přes chybu uzavření pouze 2,93 px. `720/training_choice.csv` · `720/evaluation.csv` · `decision.json`

## Co by navrhly samostatné hrany

Bez požadavku opakování konkrétního místa by pouhé dvě zarovnané dvojice na základu 107 v původním rozlišení přidaly 19 párů a po 189 čtyři. U odložených známých párů by vyšlo 62 správných z 62 nad 107 a 53 z 53 po 189. Na kalibraci po 189 byly chybné tři z 52 párů. Čtyři soutěžní vztahy po 189 jsou již po dvojicích obsaženy v dřívějších přístupech 114 nebo 135. Tři samostatná zarovnání bez uzavřené stopy by po 189 přidala dvě relace, obě jsou součástí 135. Tato srovnání nezískala nové potvrzení z kroku 205. `previous_test_relations.csv` · `unique_pair_evaluation.csv`

Vyšší rozlišení jsme zvolili po negativním primárním výsledku. Znovu se načetlo 1 380 původních fotografií s mediánem 656 bodů na snímek. Tato cílená kontrola nepokrývá trojice bez dvou původních párových shod. U jiných pozic, textur nebo deformací boku zůstává dosažitelnost otevřená. [Protokol sekundární kontroly](protokol_720.md) · `720/feature_coverage.csv`

## Reprodukce

Z kořene projektu se prvními dvěma příkazy znovu spočtou korespondence archivních RootSIFT bodů z pokusu 114 a jejich nezávislá kontrola uvnitř skupin. Všechna měření běží na CPU. Poslední příkaz ověřuje vybrané matice a souřadnice proti uloženým výstupům.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=/workspace
cd /workspace/experiments/205_lynx_consistent_flank_tracks
/opt/venv/bin/python measure.py
/opt/venv/bin/python measure.py --within
/opt/venv/bin/python evaluate.py
/opt/venv/bin/python dense.py
/opt/venv/bin/python verify_tracks.py
```
