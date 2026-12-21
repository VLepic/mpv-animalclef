# Podobnost validačních a soutěžních fotek

U želv dokázala regrese rozlišit soutěžní a označené fotografie podle původního embeddingu s AUC **0,82964**. Převážení lokálních dvojic podle této podobnosti ovšem dvě důležité chyby ve výběru modelu nespravilo. U dřívějšího želvího grafu, který na Kagglu výrazně zhoršil skóre, rozdíl ARI na holdoutu dokonce vzrostl. Váženou metriku proto nepoužíváme jako samostatnou podmínku pro odevzdání.

| Druh | AUC určení domény mimo trénovací fold | Efektivní počet fotek z 384 po převážení |
|---|---:|---:|
| Rys | 0,62893 | 92,7 |
| Mlok | 0,41334 | 140,6 |
| Mořská želva | 0,82964 | 85,2 |

Pět foldů odděluje jedince označeného tréninku a predikované skupiny soutěžních fotek. Vážené ARI používá pro každou dvojici součin vah jejích členů. Při jednotkových vahách jsme ověřili shodu s ARI ze scikit-learn. U mloků směr rozlišení domén v této dělené validaci nedosáhl ani náhodného pořadí. Váhy proto nelze vykládat jako spolehlivé pravděpodobnosti přenosu. `domains.csv` · [Protokol](protokol.md)

| Izolované odevzdání | Lokální změna ARI | Vážená změna ARI | Veřejná změna |
|---|---:|---:|---:|
| Želva, graf 59 | +0,21200 | +0,26426 | −0,04773 |
| Želva, LoRA 60 | +0,00307 | −0,00003 | +0,00031 |
| Želva, shoda 61 | +0,01035 | +0,00001 | 0,00000 |
| Rys, kosinus 43 | +0,04421 | +0,01813 | −0,01215 |
| Mlok, obrazové skvrny 49 | +0,00065 | +0,00012 | 0,00000 |
| Mlok, narovnání 63 | +0,01264 | +0,01320 | +0,00055 |

U poslední mločí opravy neklesla nevážená změna po vynechání žádného jednotlivého mloka pod +0,01019. To je jiná situace než u želví LoRA 60, kde vynechání jediného jedince dokáže obrátit směr lokální změny. Výsledky na Kagglu byly při provedení této kontroly známé. Jde o zpětné srovnání šesti izolovaných změn, nikoli odhad neveřejného ARI. `retrospective.csv` · [Implementace](../domain_validation.py)

Reprodukce používá uložené původní embeddingy. Z kořene projektu spusťte `OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=2 python -m experiments.domain_validation`.
