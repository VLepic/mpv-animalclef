# 22 – Mloci a pokrytí kandidátů pro reranker

Rozbor z 18. 11. 2026 porovnává, kolik správných dvojic shora–zprava zůstává dostupných po výběru nejpodobnějších kandidátů z existujících skóre.

Pro galerii počítáme známé dotazy s referencí pouze z opačného pohledu, celkem 42 v ladicí sadě i holdoutu. Úspěch znamená alespoň jeden snímek správného jedince mezi prvními `K` kandidáty z opačného pohledu. Pro shlukování počítáme skutečné dvojice stejného jedince mezi snímky shora a zprava. Dvojice zůstane dostupná, pokud je v prvních `K` kandidátech alespoň jednoho konce. Shody metody D s počtem bodových korespondencí nula se do výběru nezapočítávají. Shodná skóre řadíme stabilně podle původního pořadí snímků. Sjednocení dvou seznamů může vybrat až `2K` kandidátů na směr.

## Změřené pokrytí

Čísla v každé buňce odpovídají postupně `K = 5 / 20 / 50 / 100`. Jde o počty pokrytých dotazů nebo dvojic.

| Skóre pro výběr | Galerie tuning (ze 42) | Galerie holdout (ze 42) | Dvojice tuning (z 272) | Dvojice holdout (z 208) |
|---|---:|---:|---:|---:|
| MegaDescriptor na původním RGB | 0 / 1 / 8 / 14 | 0 / 3 / 8 / 17 | 18 / 51 / 120 / 216 | 21 / 56 / 114 / 171 |
| MegaDescriptor na SAM výřezu | 1 / 4 / 11 / 18 | 0 / 2 / 12 / 17 | 5 / 34 / 123 / 203 | 19 / 68 / 118 / 172 |
| DINOv2 CLS | 1 / 6 / 13 / 27 | 0 / 4 / 9 / 20 | 22 / 61 / 121 / 205 | 20 / 44 / 110 / 183 |
| Naučená projekce DINOv2 | 1 / 6 / 16 / 27 | 1 / 5 / 10 / 22 | 21 / 58 / 125 / 204 | 16 / 61 / 120 / 175 |
| Metoda D podle počtu shod | 2 / 3 / 6 / 15 | 0 / 2 / 5 / 12 | 18 / 36 / 79 / 118 | 10 / 38 / 82 / 103 |
| Sjednocení projekce DINOv2 a D | 3 / 9 / 19 / 34 | 1 / 7 / 13 / 27 | 35 / 82 / 161 / 228 | 22 / 83 / 151 / 187 |

Při výběru 20 kandidátů z projekce může následné přeskórování galerijního seznamu zachránit nejvýše 5 ze 42 dotazů holdoutu. Po sjednocení dvou seznamů je dostupný správný snímek pro 7 ze 42. Počet pokrytých dvojic pro shlukování měří dostupnost přímých hran. ARI závisí na celých shlucích a může využít i nepřímá propojení.

## Návrh párového klasifikátoru

Párový klasifikátor vrací skóre pro stejnou identitu a může porovnávat i dříve neviděné jedince. Malá logistická regrese nebo MLP na kosinu, rozdílu a součinu globálních vektorů a počtu lokálních shod umožní levně ohodnotit všech 154 780 dvojic shora–zprava na holdoutu při porovnávání s galerií i uvnitř holdoutu. V trénovací galerii je 190 pozitivních dvojic od 51 jedinců. Těžké negativy vybíráme mezi různými jedinci s vysokým skóre původního vyhledávání. Volbu prahu a případného rozpočtu kandidátů děláme na ladicí sadě. Na holdoutu měříme ARI, správné a chybné spoje a první shodu u dotazů napříč pohledy.

Transformer s cross-attention je kandidát pro lokální patch tokeny nebo jiné lokální deskriptory obou snímků. Posloupnost tokenů mu umožní porovnávat oblasti společné pohledu shora a z boku. [Instance-Level Image Retrieval Using Reranking Transformers](https://openaccess.thecvf.com/content/ICCV2021/papers/Tan_Instance-Level_Image_Retrieval_Using_Reranking_Transformers_ICCV_2021_paper.pdf)

`../../outputs/salamander_ablation/input_rows.csv` · `../../outputs/salamander_ablation/metrics.json` · `../../outputs/salamander_dinov2_cross_view`
