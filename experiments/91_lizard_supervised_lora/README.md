# Učení LoRA na označených opakovaných odchytech ještěrek

Na skutečných odložených odchytech zvýšil nově učený adaptér průměrnou přesnost (AP) z 0,00403 na 0,00575. Mezi 116 dotazy s opakováním našel jako první správné zvíře čtyřikrát. Původní lokální porovnání obrazových bodů našlo správné zvíře 37krát. Kombinace embeddingů a lokálních shod nepřinesla kalibrované sloučení a nezměnila žádnou soutěžní skupinu. `ranking.csv` · `evaluation.csv` · `calibration.csv`

| Model | AP při učení | AP na kalibraci | AP na holdoutu | Správný první soused na holdoutu |
|---|---:|---:|---:|---:|
| Zmrazený MegaDescriptor | 0,01166 | 0,00434 | 0,00403 | 3 ze 116 |
| Adaptér ropušníka z pokusu 60 | 0,01164 | 0,00432 | 0,00404 | 3 ze 116 |
| Adaptér na opakovaných odchytech | 0,03462 | 0,00592 | 0,00575 | 4 ze 116 |
| Lokální skóre HSU | — | 0,18034 | 0,19399 | 37 ze 116 |

AP měří všechny neuspořádané páry uvnitř jedné sady. Trénovací sada má 576 pravých párů ze 73 536, každá hodnoticí sada 96 z 37 401. Pro srovnání mezi modely proto čteme hodnoty ve stejném sloupci. Při měření prvního souseda se dotaz hledá mezi všemi ostatními fotografiemi v panelu. Dotazů s aspoň jedním skutečným protějškem je v každé hodnoticí sadě 116. `split.csv` · `sensitivity.csv`

Vytrénovali jsme dalších 98 304 parametrů ve dvou posledních blocích MegaDescriptoru-L-384 na 384 snímcích 96 ještěrek baleárských. Každý jedinec měl čtyři skutečné odchyty z různých dnů. Z šesti epoch vyšla v kalibraci nejlépe pátá. Pro hodnocení máme 205 jiných jedinců v kalibraci a dalších 205 v holdoutu. Žádný z nich se nepoužil pro učení tohoto adaptéru. `training_photos.csv` · `training.json` · `adapter.pt`

Porovnáváme zmrazený MegaDescriptor, dřívější adaptér ropušníka naučený na úpravách jednotlivých fotografií a nový adaptér. Všechny dostanou stejný čtvercový obraz segmentovaného těla. Soutěžní embeddingy jsme také nově spočítali na tomto vstupu. Výběr epochy i prahů využívá první sadu odložených identit. Pro připojení dvou skupin HSU zkoušíme vzájemně nejbližší skupiny, náskok před ostatními protějšky a lokální obrazovou podporu. [Protokol](protokol.md) · [Trénink](../lizard_recapture_train.py) · [Vyhodnocení](../lizard_recapture_embeddings.py) · [Původní ještěří adaptér](../60_species_lora/lizard/README.md)
