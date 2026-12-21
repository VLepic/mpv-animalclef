# Která sloučení rysů vysvětluje pozadí?

Na panelu 946 fotek patřilo 108 ze 112 přímo spárovaných dvojic stejnému rysovi. U 105 dvojic šlo vyhodnotit obě segmentace. U každé z nich leželo alespoň 28 odpovídajících bodů na zvířeti nebo při jeho hranici na obou snímcích. Medián byl 84 takových shod a nula shod čistě v pozadí. Pravidlo pro odmítnutí páru kvůli pozadí nezasáhlo žádnou skupinu. I správný přímý pár může spojit další fotografie různých rysů, pokud už některá skupina obsahuje více jedinců. `evidence_summary.csv` · `mixed_evidence.csv`

| Sada | Přímé páry | Obě masky použitelné | Správná identita v páru | Medián shod na zvířeti |
|---|---:|---:|---:|---:|
| Původní holdout | 42 | 36 | 41 | 58,5 |
| Celý panel 946 | 112 | 105 | 108 | 84 |
| Známí jedinci samostatně | 31 | 26 | 28 | 60 |
| Noví jedinci samostatně | 39 | 37 | 38 | 84 |
| Soutěž | 167 | 162 | neznámá | 77 |

Počítáme i více obrazových párů podporujících totéž sloučení. Poslední dvě označené podmnožiny jsou součástí panelu 946 a shlukovaly se znovu samostatně. Na soutěži se u 67 dvojic znovu spočtený celkový počet shod lišil od archivovaného, nejvýše o tři. U každé soutěžní dvojice s použitelnými maskami bylo aspoň 34 shod na zvířeti. Výsledek proto platí i při vypuštění kontroly přesné shody počtů. Přehrání historických spojení reprodukovalo původní rozdělení v každé fázi všech pěti sad. Všechny čtyři varianty zachovaly stejné párové vztahy. `evaluation.csv` · [Protokol](protokol.md) · [Výpočet](../lynx_foreground_merges.py)
