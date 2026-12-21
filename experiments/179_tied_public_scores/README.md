# Závěrečný výběr při shodě veřejných skóre

Na **15. prosince od 09:00 do 15:00 UTC** je připravený jeden podmíněný pokus. Uvažuje změnu, která při samostatném měření dostala přesně stejné veřejné skóre jako její předchůdce. Připojit ji lze jen ke stejnému výchozímu přiřazení daného druhu v nejlepší potvrzené obrazové predikci. Změna musí mít kladný přírůstek ARI na obou označených sestavách. Z více vhodných změn téhož druhu zvolíme poslední v pořadí už provedených pokusů. Pokud výsledná kombinace odpovídá některému dřívějšímu odevzdání ve všech druzích, uloží se jeho číslo a pokus propadne. `odevzdani/window.json` · `transfer_support.csv` · `odevzdani/queue.log`

## Aktuální výběr po přidání mločího pokusu 197

Dosud nejlepší skutečný základ je **0,61171** z pokusu 107 (59720272). Závěrečný výběr čeká postupně na mloky 146, želvy 172, rysy 189 a mloky 197. Okno 197 se otevírá **13. prosince v 17:00 UTC**. O vítězi rozhoduje přesné veřejné skóre vůči jeho potvrzenému předchůdci. `current_prefix.csv` · `../197_salamander_anchored_large_groups/odevzdani/window.json`

- **Výhra 197.** Základem se stane potvrzené přiřazení 197 pro všechny čtyři druhy. Má-li dřívější remíza 146 místní podporu, lze k němu připojit změny 146 v jiných mločích skupinách. Porovnání všech dvojic mezi 689 mloky potvrzuje, že obě varianty 197 rozpojí stejných 1 289 vztahů uvnitř jediné skupiny 52 a žádný nepřidají. Všechny změny 146 mají při obou pořadích shodné konce i směr. Stejně lze přenést podporovanou kompatibilní remízu želv nebo rysů. `giant_197_partitions.csv`
- **Remíza 197.** Ponechá se předchozí vítěz, včetně možnosti přidat obvyklé remízové změny 146, 172 a 189. Tři místní smíšené populace poskytly 8, 6 a 17 známých členů dotčené skupiny. Všechny používají stejné dvě soutěžní kotvy, 105 a 233. Chybějí dva plně označené přirozené případy s oddělenými identitami, potřebné pro přenos této remízy. Na 148 záměrně sestavených situacích s jedním početným mlokem řez po 107 ve 146 případech zhoršil celopanelové ARI. `giant_197_tie_evidence.csv` · `../197_salamander_anchored_large_groups/dominant_149_158_same_cases.csv`
- **Prohra nebo ukončení bez výsledku.** Dále se použije dosud nejvyšší ověřené skóre. Pokud 197 skončí pro shodu s již ohodnoceným souborem, obnoví se skutečná reference a skóre z ověřené historie. Kontrolují se lokální soubor a manifest podle SHA-256 a u uvedených referencí shoda všech 2 409 přiřazení až na přejmenování skupin jednotlivých druhů. Dokud některá reference v dokončené historii chybí, 179 čeká. [Implementace výběru](../tied_submission.py)

Offline přehrání vychází ze čtyř přijatých výsledků a 28 tehdy ověřených odevzdání. Tabulka počítá všech **81** sledů, ve kterých každý ze čtyř kroků získá veřejné skóre. Každý řádek zahrnuje 27 možných výsledků předchozích kroků. Počty slouží ke kontrole rozhodnutí. `giant_197_score_branches.csv`

| Veřejný výsledek 197 | Nová kombinace | Již hodnoceno | Ponechá se vítěz |
|---|---:|---:|---:|
| Prohra | 19 | 4 | 4 |
| Remíza | 19 | 4 | 4 |
| Výhra | 23 | 0 | 4 |

Po započtení možnosti, že kterýkoli krok skončí bez použitelných výsledků, má přehrání **256** sledů. Ve 193 vznikla nová kombinace, ve 27 předem známá kombinace a ve 36 zůstal přímo vítěz. Pro všech 192 sledů se skóre 197 se zvlášť přehrává situace, kdy už příslušné přiřazení někdo odevzdal se změněnými názvy shluků a jiným SHA-256. Kontrola ověřuje i číslo vítězné reference, výstupní CSV, čekání na chybějící potvrzení a nově zjištěnou duplicitu hotové kombinace před odesláním. `giant_197_all_branches.csv` · `giant_197_replay.log`

## Předchozí kontrola s posledním krokem 189

Želvy v pokusu 75 zvýšily veřejné skóre na 0,61143, rysi 84 remizovali. Mloci 107 zvýšili skóre na **0,61171** (59720272), rysi 135 klesli na 0,60781. Tehdejší plán obsahoval ještě samostatné výsledky mloků 146, želv 172 a rysů 189. Při výhře 189 se jeho skutečně odevzdaný soubor stane základem. Připojit lze dosud kompatibilní remízové změny 146 nebo 172. Při remíze 189 má novější rysí přiřazení přednost před 84, pokud vychází ze stejného rysího základu, má kladné místní výsledky a kombinace všech druhů ještě nebyla hodnocena. Při prohře 189 zůstává dřívější výběr včetně způsobilé remízy 84. `current_prefix.csv` · `../189_lynx_merge_ari_transfer/manifest.json`

Rysí stav načítáme přímo z vybraného CSV 189 nad potvrzeným 107. Ověřujeme jeho SHA-256, původ všech 946 přiřazení proti zmrazeným predikcím 185 a shodu ostatních 1 463 řádků s vítězem 107. Sloučení přidala 59 vztahů a žádný neodebrala. Na dvou plně označených sestavách po 946 snímcích je změna rysího ARI +0,001184 a +0,001679. Na dvou dalších sestavách stejné velikosti je +0,001872 a +0,003229, v každé je označeno 420 fotografií. Tyto dvě nové sestavy používají přerozdělené dřívější populace. Pro přenos remízy ověřujeme znaménko na všech čtyřech sestavách přepočtem z přiřazení. `lynx_189_support.csv` · [Složení nových panelů](../189_lynx_merge_ari_transfer/protokol.md)

Offline kontrola použila čtyři skutečné výsledky a skutečné přípravné kroky všech tří navazujících odevzdání. Pro každou z 27 kombinací výhry, remízy a prohry ověřila vítězný soubor, složení všech druhů a ochranu proti opakování. Devatenáct větví má novou kombinaci. Ve čtyřech už bylo stejné přiřazení hodnoceno v daném sledu a ve čtyřech nezůstala žádná další kompatibilní remíza. Tato čísla počítají možnosti a neurčují pravděpodobnost zisku. `current_branches.csv` · `current_replay.log`

| Veřejný výsledek 189 | Nová kombinace | Již hodnoceno | Ponechá se vítěz |
|---|---:|---:|---:|
| Prohra | 9 | 0 | 0 |
| Remíza | 5 | 4 | 0 |
| Výhra | 5 | 0 | 4 |

Při zkoušce čekal výběr 179 na každý dosud nevyhodnocený krok. U všech 19 nových kombinací rozpoznala závěrečná kontrola i případ, že někdo totožnou predikci odevzdal mezi přípravou a odesláním. Vnější ověření přes Kaggle načetlo 28 dokončených odevzdání. Čísla nad 100 milionů v tabulce přehrání zastupují simulované výsledky. `verified_history.csv`

## Původní studie šesti pokusů

Pravidla školní soutěže rozlišují denní limit pěti odevzdání a výběr až pěti souborů pro finální hodnocení. Výsledné pořadí určuje soukromá část. [Pravidla soutěže](https://www.kaggle.com/competitions/animal-clef-26-zcu-fav/rules) · `kaggle_final_rules.json`

Přímým důvodem k pokusu je **možný přírůstek na skryté části**. Ze 4 096 místních rozdělení vznikla v 338 dosud společně nehodnocená kombinace. Na skryté části se průměr druhových ARI zlepšil ve 332 z těchto rozdělení, v šesti se nezměnil. Na zaokrouhleném veřejném skóre se zlepšení projevilo jednou o 0,00001. Výsledek proto nedává důvod očekávat podstatný posun veřejného žebříčku. Žádné skutečné výsledky šesti budoucích odevzdání ještě nebyly při vyhodnocení dostupné. `summary.csv` · `draws.csv.gz`

| Co by postup udělal ve 4 096 přehráních | Počet |
|---|---:|
| Ponechal by nejlepší veřejnou predikci | 2 000 |
| Zvolil by jinou, již hodnocenou predikci | 1 758 |
| Sestavil by dosud nehodnocenou kombinaci | 338 |

Sady A a B mají u všech čtyř druhů navzájem různé fotky i jedince. Každá obsahuje 500 želvích, 460 rysích, 689 mločích a 274 ještěřích fotek. Ještěří model byl v celé simulaci pevný. Vybírali jsme čtvrtinu nebo polovinu fotografií, také čtvrtinu či polovinu celých jedinců. Pro každou z osmi kombinací sestavy a způsobu výběru proběhlo 512 opakování. Každá dvojice veřejné a skryté části byla disjunktní. Experiment opakovaně čerpá ze stejných dvou sestav. Výsledky těchto sestav byly známé už při výběru některých soutěžních kandidátů. Poměr 332/338 proto popisuje tento místní přepočet. Skutečná školní soutěž má 946 rysích fotek a neznámé složení veřejné části. `cohorts.csv` · [Protokol před měřením](protokol.md)

Při hlavním měření rozhodovalo ověření na druhé sestavě. Po tomto měření jsme porovnali i variantu pro skutečné odeslání, která vyžaduje zisk na obou. V těchto dvou sestavách vedla k úplně stejným počtům vhodných nových kombinací a jejich zisků. Při shodě veřejných skóre například nelze takto přenést samotné dělení mloků 107, protože na první úplné sestavě nezměnilo žádnou skupinu. Pokud byl novější krok výrazně lepší nebo horší, platí jeho skutečný veřejný výsledek a původní pravidla výběru nejvyššího skóre. `summary.csv` · [Výpočet](../tied_public_scores.py)

Přípravu jsme přehráli při všech 729 možných sledech výhry, remízy a prohry šesti pokusů. Pro 157 různých přechodů se zkontrolovaly skutečné výstupní CSV a přesná přiřazení všech druhů. Počty těchto případů jsou technická kontrola. Předem jsme ověřili celá přiřazení všech tehdejších 24 úspěšných archivních odevzdání účtu. Před případným novým odesláním se seznam znovu načte z Kagglu a přibudou přiřazení pozdějších souborů. Kontrola se provede také těsně před samotným odesláním po restartu nebo čekání na kvótu. U souboru čekajícího na vyhodnocení proces počká na výsledek. Stejnou predikci poznáme i při jiných názvech skupin. Výsledný název CSV vypíše použité druhové metody. Stav účtované kvóty, hash a odeslání s prázdným komentářem kontroluje společný proces. `offline_branches.csv` · `historical_24.csv` · [Výběr a tvorba CSV](../tied_submission.py)

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python -m experiments.tied_public_scores
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python -m experiments.tied_submission history
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python -m experiments.tied_submission_replay historical
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python -m experiments.tied_submission_replay prior189
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python -m experiments.tied_submission_replay live
```
