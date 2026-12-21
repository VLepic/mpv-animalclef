# Které shody mločím shlukům chybějí

Na pevném holdoutu experimentu 49 je 228 fotek zprava a 156 shora. Ve výchozích shlucích chybí 258 dvojic téhož jedince. Z nich je 204 shora–zprava, 43 zprava–zprava a 11 shora–shora. Jde o počty dvojic, takže jeden mlok s více fotkami může přispět vícekrát. `holdout.csv`

Pro každou fotku jsme vybrali nejbližší sousedy v holdoutu. Dvojice vstoupila do množiny kandidátů, pokud ji navrhl alespoň jeden směr. Při shodném skóre rozhodovalo pořadí podle hashe obsahu jako v experimentu 49. Výběr používá vizuální skóre z kombinace MiewID a MegaDescriptoru, případně známou orientaci. Pravá identita se používá až pro vyhodnocení.

| Výběr kandidátů | Unikátní kandidátní páry | Z nich mezi různými výchozími shluky | Nalezené z 258 chybějících shod | Nalezené z 204 shora–zprava |
|---|---:|---:|---:|---:|
| Top 12 celkově | 3 405 | 3 215 | 4 | 0 |
| Top 24 celkově | 6 583 | 6 354 | 7 | 0 |
| Top 40 celkově | 10 637 | 10 378 | 17 | 3 |
| Top 12 pouze z druhého pohledu | 3 957 | 3 953 | 36 | 36 |

Při nezávislém rovnoměrném náhodném výběru 12 fotek opačného pohledu na dotaz je očekávaný počet zachycených chybějících mezipo­hledových shod 204 × (1 − (1 − 12/228) × (1 − 12/156)) = 25,6. Obrazové skóre tedy dohledá část shod navíc, velkou část rozdílu oproti běžnému top 12 vysvětluje už omezení na druhý pohled. Jde o diagnostiku výběru kandidátů na opakovaně použitém holdoutu. Spojování kandidátů ani změnu ARI jsme v tomto měření netestovali.

## Doporučený experiment

Začít stejným počtem kandidátů na dotaz, vyhradit místa pro druhý pohled a změřit pokrytí i falešná spojení. Potom porovnat původní MiewID, zamražený encoder s malou projekcí a dotrénování posledního bloku. Použít pohledově vyvážené dávky, párovat skutečné fotografie téhož jedince shora a zprava a učit z těžkých záměn v opačném pohledu. Nový trénink začít od obecného checkpointu a jedince oddělit před tréninkem. Prahy vybírat na kalibraci, dopad měřit v celých shlucích. U snímků bez pohledu zachovat současné hledání. Cílem pro privátní data je přínos i u dosud neviděných jedinců bez využití pořadí souborů.
