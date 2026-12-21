# Naučené skvrny jako doplňkový signál k HSU za 0,60411

Použili jsme uložené finální shluky odevzdání **58532464**. Na jejich 384 označených mločích snímcích jsme znovu spočítali párovou podobnost pomocí zmrazeného 64rozměrného embeddingu jednotlivé skvrny. Jde o porovnání fotek uvnitř holdoutu a mezi jeho shluky. Reference z trénovací galerie do těchto párových skóre nevstupují. `../results/08_hsu_full/combined_k80_p512/holdout.csv` · [Trénink embeddingu](LEARNED_SPOTS.md) · [Implementace](hsu_spot_evidence.py)

## Rozlišování správných a chybných spojů

Počítáme dvojice stejného pohledu. Uvnitř HSU shluků bereme všechny páry. Mezi shluky vybíráme dvojici, pokud je alespoň jedna fotka v top 20 druhé podle MiewID nebo má D alespoň osm shod. Hodnoty AP měří kvalitu řazení správných dvojic v každé skupině.

| Dvojice na holdoutu | Celkem | Stejný jedinec | AP pro D | AP pro MiewID | AP pro naučenou skvrnu |
|---|---:|---:|---:|---:|---:|
| Uvnitř shluků HSU | 313 | 166 | 0,870 | 0,813 | **0,939** |
| Uvnitř shluků HSU se slabým D pod 24 shod | 199 | 54 | 0,316 | 0,353 | **0,830** |
| Kandidáti mezi shluky HSU | 7 466 | 26 | **0,726** | 0,003 | 0,072 |

Pro přidávání spojů jsme porovnali logistickou fúzi MiewID a D se stejnou fúzí doplněnou o embedding skvrny. Modely a prahy jsou zvlášť pro snímky shora a zprava. Fit proběhl jen na ladicí části a práh připouští nejvýše jedinou nesprávnou hranu na pohled při ladění. Mezi existujícími shluky holdoutu vzrostl počet správných kandidátů z jednoho na tři a počet chybných klesl ze čtyř na jeden. Při požadavku na souhlas všech dvojic mezi dvěma spojovanými shluky a maximální výsledné velikosti osm fotek se neprovedlo žádné sloučení. Samotné D je pro tuto skupinu párů silná kontrola a má výrazně vyšší AP než obě logistické fúze. `runs/hsu_spot_evidence/metrics.json`

## Kontrola sporného shluku

V samostatné kontrolní variantě znovu prověřujeme spojení uvnitř původních shluků téhož pohledu. Způsobilá je dvojice s méně než 24 shodami D a alespoň pěti dostupnými skvrnami v každé fotce, pro kterou má model nenulové párové skóre. Prověřujeme MiewID a naučenou skvrnu samostatně. Pod druhým nejnižším skóre správných způsobilých dvojic v ladicí části považujeme shodu za slabou. Tím se na ladění může odmítnout nejvýše jedna správná dvojice na každý pohled. Uvnitř HSU shluku ponecháme hrany s potvrzením ze shluku D nebo bez rozporu a z připojených komponent vytvoříme nové shluky. Pravidlo vzniklo po prvním auditu tohoto holdoutu. Číselné prahy pocházejí pouze z ladění a změna ARI je průzkumná.

| Varianta na původním holdoutu | Rozdělené mločí shluky | Odebrané správné / chybné dvojice | Mločí ARI | Celkové lokální ARI |
|---|---:|---:|---:|---:|
| HSU za 0,60411 | 0 | 0 / 0 | 0,45367 | 0,44866 |
| Kontrola pomocí MiewID | 13 | 7 / 25 | 0,45469 | 0,44871 |
| Kontrola pomocí embeddingu skvrny | 8 | **0 / 15** | **0,46317** | **0,44896** |

Při kontrole pomocí skvrny mělo nízké skóre 39 vnitřních dvojic a všechny byly chybně spojené. Zbývající hrany některé fotky dál nepřímo spojovaly, proto se ve výsledných shlucích odebralo 15 dvojic. Celkové lokální ARI se zvýšilo o 0,00031. `runs/hsu_spot_evidence/holdout_partitions.csv` · `runs/hsu_spot_evidence/metrics.json`

## Soutěžní odevzdání

V odevzdání **58559320** jsme spojili výchozí predikce HSU A–F s dodatečnou kontrolou mločích shluků pomocí vlastního kontrastivně trénovaného embeddingu jednotlivé skvrny. Přenesli jsme prahy 0,88867 pro snímky shora a 0,86931 pro snímky zprava. Ochranu silných spojů zajišťují archivované soutěžní predikce metody D. Export má všech 2 409 řádků v pořadí vzoru. Ověřili jsme shodu všech 1 720 řádků ostatních druhů s odevzdáním 58532464. [Sestavení CSV](export_spot_veto.py) · `runs/hsu_spot_evidence/competition/submission_hsu_spot_veto.csv` · `runs/hsu_spot_evidence/competition/submission_manifest.json`

Pravidlo rozdělilo 22 původních mločích shluků, zvýšilo jejich počet z 388 na 412 a odebralo 35 dvojic uvnitř shluků. Přeznačilo 53 mločích snímků a nepřidalo žádný spoj. Největší mločí shluk má 52 snímků. `runs/hsu_spot_evidence/competition/salamander_partitions.csv`

Odevzdání získalo nové nejlepší veřejné ARI **0,60475**, tedy **+0,00064** proti 0,60411. Kaggle vrátilo stav `COMPLETE` a prázdnou poznámku. SHA256 zpětně staženého CSV odpovídá místnímu exportu. [Ověření výsledku a kontrolní součet](runs/hsu_spot_evidence/competition/kaggle_result.json)

## Opakování

```bash
cd /workspace
export PYTHONPATH=/workspace/models/lightglue_dependencies:/workspace
export TORCH_HOME=/config/home/.cache/torch OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
/opt/venv/bin/python -m experiments.spot_segmentation.hsu_spot_evidence
/opt/venv/bin/python -m experiments.spot_segmentation.export_spot_veto
```
