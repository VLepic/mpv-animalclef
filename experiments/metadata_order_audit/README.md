# 44 – Pořadí souborů a metadata v AnimalCLEF

Nejsilnější známku úniku identity přes pořadí řádků má SalamanderID2025. Při vzestupném řazení podle číselného `image_id` leží všech 1 388 označených snímků v 587 souvislých blocích. Každý obsahuje jednoho mloka a čísla jedinců rostou. Na 689 neoznačených snímcích lze stejnou hypotézu ověřovat nepřímo.

Pro každou testovací fotografii jsme podle kosinové podobnosti vybrali nejbližší z 944 označených snímků galerie a holdoutu. Vyhledávání používá pouze obrazový embedding. Z nejsilnější desetiny shod MiewID vyšlo 69 různých referenčních identit. Jejich číselné pořadí se s pořadím testovacích fotografií shoduje přesně (Spearmanovo ρ = 1,000). Například testovací 5302 má jako nejbližší referenci 3908, jedince 3, s kosinem 0,975. U testovací 5327 je nejblíže 3986, jedinec 22, s kosinem 0,976. Archivovaný DINO descriptor ve stejné kontrole vykazuje slabou korelaci ρ = 0,030 (72 snímků včetně shod na hranici kvantilu). Tyto reference jsou odhady. Přesné hranice bloků a ARI na testu z nich nelze přímo odečíst. `miew_ft_matches.csv` · `dino_matches.csv` · [Reprodukce](run.py)

Číslo za podtržítkem je u všech 2 077 mločích JPEGů jejich pořadí od jedné po lexikografickém seřazení názvů napříč train a test. Rozdělení při každém poklesu přípony dává na tréninku ARI 0,29440 a 421 takových poklesů nastalo uvnitř stejné identity. Sledovat má smysl pozici fotky mezi sousedy v číselném `image_id`. Mezi testovacími sousedy sdílí datum 185 ze 688 dvojic (26,9 %), napříč všemi dvojicemi 1,05 %. Výsledek podporuje i seskupení podle fotografické události, která sama může zahrnout více zvířat.

| Druh | Další pozorování |
|---|---|
| Rys | Testovací názvy jsou v pořadí `image_id` lexikograficky rostoucí 64místné hexadecimální řetězce. CSV obsahuje pohled, datum chybí. |
| Želva | U označených fotek často sousedí stejný jedinec, ale 500 testovacích názvů je již globálně seřazeno podle hexadecimálního prefixu a přípony rostou od 0 do 499. |
| Ještěr | Názvy jsou seřazené 16místné hexadecimální řetězce. Ze všech 274 JPEGů jich 270 obsahuje EXIF DateTimeOriginal a 187 obě GPS souřadnice. Do 60 sekund od sebe vzniklo 6 dvojic, z toho 5 má shodný shluk v současné predikci. U ještěrů chybějí místní označené fotografie. |

Případný další experiment může měřit shodu kresby mezi sousedními ID a hledat hranice souvislých úseků. Měl by uvádět využití pořadí exportu odděleně od obrazové reidentifikace. Tento audit pouze vyhodnotil stávající data.
