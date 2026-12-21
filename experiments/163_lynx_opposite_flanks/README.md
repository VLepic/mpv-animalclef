# Rysí LoRA učená mezi opačnými boky

Na smíšeném panelu 946 snímků našla LoRA po zrcadlení levého boku správného rysa jako prvního v **309 z 814** dotazů mezi fotkami opačné strany. Bez přeučení dosáhlo stejné zrcadlení 307, původní adaptér 135 dosáhl 333. Na druhém panelu po zastropování počtu fotek získaly stejné tři metody **262, 258 a 270 ze 710**. Na smíšené sadě vzrostla párová AP zrcadlením a učením na 0,301, na zastropované klesla proti samotnému zrcadlení z 0,300 na 0,289. `retrieval.csv`

Pět kalibračních sestav pro hlavní variantu vybralo nulovou váhu změny. Při pevné poloviční váze se na dvou úplných sadách změnilo druhové ARI o +0,00018 a +0,00168. U zcela negalerijních rysů změna činila −0,01319 a na původním holdoutu −0,01631. Variantě s poloviční vahou by se v soutěži změnilo 2 802 párových vztahů. Ve frontě zůstává dříve vybrané rysí přiřazení. `evaluation.csv` · `settings.csv` · `decision.json`

Na 3 075 snímcích s bočním pohledem a použitelnou maskou jsme vypočetli původní a orientačně zarovnané příznaky. Kontrolní přepočet původních vektorů má minimální kosinus 0,99956. V učící části bylo 358 bočních fotek čtrnácti rysů, z toho osm rysů s oběma stranami. Oba nové adaptéry obsahují 19 840 učených parametrů a trénovaly se na stejných 96 dávkách. Hodnocené populace jsou oddělené od učících i kalibračních identit. Dvě úplné sady částečně sdílejí fotky. `overlap.csv` · `reproduction.csv` · [Protokol](protokol.md)

```bash
export OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=2
python -m experiments.lynx_opposite_flanks
python -m experiments.lynx_opposite_evaluation
```
