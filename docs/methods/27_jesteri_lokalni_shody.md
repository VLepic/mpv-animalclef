# 27 – Ještěři a lokální shody břišních skvrn

Zero-shot experiment na 274 soutěžních snímcích TexasHornedLizards. Každou z 37 401 neuspořádaných dvojic jsme ohodnotili na dvou výřezech. Kontrola obnovila přesně původní rozdělení MegaDescriptoru při cosine prahu 0,35 z odevzdání 58482708. Skutečné identity v metadatech chybí, takže místní ARI z těchto snímků nemáme. [Původní odevzdání](../KAGGLE_RESULTS.md)

## Výřezy a skóre

1. Porovnali jsme středový výřez 72 % šířky a 56 % výšky a vnitřní výřez 84 % šířky a 66 % výšky obdélníku kolem zvířete. Pro druhý výřez našel SAM 3.1 masku těla v 272 případech, zbývající dva použily elipsu uvnitř středového výřezu. ALIKED počítal body z barevných pixelů. Maska u druhého výřezu vyřadila body u okraje siluety a mimo zvíře.
2. ALIKED-n16 používá nejvýše 512 bodů při delší straně 512 px. Předtrénovaný LightGlue vybral vzájemné shody s jistotou od 0,65. V FP32 běžel bez flash attention a s vypnutým adaptivním vyřazováním vrstev a bodů. RANSAC odhaduje transformaci s posunem, rotací a jednotným měřítkem. Bod musí sedět v obou směrech do 3,5 px při přepočtu na delší stranu 512 px. Potvrzené body musí tvořit aspoň polovinu shod a jejich konvexní obal pokrýt v obou výřezech aspoň 1,8 % plochy.
3. Při zrakové kontrole se objevily páry s mnoha zarovnanými šupinami a odlišnou kresbou. Přidali jsme kontrolu kosinové podobnosti map tmavých skvrn po zarovnání. Mapa vychází z kladného rozdílu dvou Gaussových rozostření se sigma 10 a 2,3. Porovnává se jen překryv uvnitř masek. Kandidát vyžaduje podobnost alespoň 0,50 a minimálně 12 geometricky potvrzených bodů. Complete linkage vyžaduje splnění podmínky u každé dvojice uvnitř shluku. [Lokální shody na AnimalCLEF](https://clef-staging.pages.dev/paper372.pdf) · [Studie břišní kresby](https://pmc.ncbi.nlm.nih.gov/articles/PMC11932728/)

## Výsledky

| Varianta | Shluky | Samostatné snímky | Největší shluk | Dvojice uvnitř shluků |
|---|---:|---:|---:|---:|
| MegaDescriptor, cosine 0,35 a average linkage | 14 | 4 | 150 | 14 512 |
| Středový výřez, geometrická kontrola a práh 12 | 264 | 254 | 2 | 10 |
| Maska těla, geometrická kontrola a práh 12 | 257 | 240 | 2 | 17 |
| Maska těla, geometrie a kontrola skvrn | **262** | 250 | 2 | **12** |

U masky těla při prahu 12 prošlo geometrií 23 přímých hran. Z nich 13 prošlo i kontrolou skvrn a při shlukování vzniklo 12 dvojic. Pět dvojic dřívější MegaDescriptor nespojoval. Změna prahu skvrn na 0,42 zachovala 12 spojených dvojic, změna na 0,58 jich dala 11. V auditovaném vzorku je mimo jiné dvojice 15286 / 15407 se 76 geometrickými shodami a viditelně rozdílnou hustotou a polohou skvrn. Kosinus 0,388 ji vyřadil. Dvojice 15299 / 15434 se shoduje v několika výrazných skvrnách i přes jiné nasvícení a nečistotu a dosáhla kosinu 0,692. Pozorování na účelově vybraných párech neudává přesnost na celé sadě. Complete linkage může rozdělit sérii stejného jedince, pokud se nepodaří zarovnat všechny její dvojice. `../../outputs/lizard_local/visual_review/sample.csv` · `../../outputs/lizard_local/visual_review/aligned_06.jpg` · `../../outputs/lizard_local/comparison.csv` · `../../outputs/lizard_local/spot_agreement.csv`

Na RTX 5070 Ti trvalo skórování přibližně 115 sekund pro každý výřez. Kontrolní geometrická transformace zachovala 26 známých shod a odmítla 10 odlehlých bodů. Kontrola exportu ověřila formát, pořadí a druhové prefixy všech 2 409 řádků. Kandidát s kontrolou skvrn vychází z odevzdání 58482708 a mění 274 ještěřích predikcí. SHA256 je `b713c98c4fc775551f7eb54a1ad67080760605e9b8fbf559155fe9ae024c7285`. `../../outputs/lizard_local/submission_spot_checked.csv` · `../../outputs/lizard_local/pair_scores.csv` · `../../outputs/lizard_local/spot_check_summary.json`

## Reprodukce

```bash
PYTHONPATH=/workspace/models/sam3_runtime_dependencies /config/home/.venvs/sam3/bin/python tools/prepare_lizard_crops.py
PYTHONPATH=/workspace/models/lightglue_dependencies python tools/run_lizard_local.py
PYTHONPATH=/workspace/models/lightglue_dependencies python tools/check_lizard_spots.py
python tools/review_lizard_pairs.py
```
