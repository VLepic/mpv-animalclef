# Přenos opakovaného dělení na nové sestavy stejně velké jako soutěž

Na dvou nově sestavených panelech jsme ověřili kandidáty 107 a 108. Každý obsahuje 689 fotek, z toho 391 hřbetních. Obě poloviny jsou navzájem oddělené podle identity a dohromady obsahují 1 378 různých označených fotografií. Na první jsme našli 14 chybných párů v malých skupinách a žádnou opravu středních skupin. Na druhé jsme opravili 18 z 18 vztahů ve středních skupinách a deset z dvanácti v malých. Všechny výsledky v následující tabulce počítáme po dřívějším rozdělení malých skupin podle kresby hřbetu. `panels.csv` · `removed_pairs.csv`

| Panel a hodnocení | Správně odstraněné / odstraněné páry | Změna ARI |
|---|---:|---:|
| První, pouze střední skupiny z 107 | 0/0 | 0 |
| Druhý, pouze střední skupiny z 107 | 18/18 | +0,00481 |
| První, přírůstek malých skupin z 108 vůči 107 | 14/14 | +0,00264 |
| Druhý, stejný přírůstek malých skupin | 10/12 | +0,00084 |
| První, přírůstek malých skupin jen u zvířat mimo galerii MiewID | 2/2 | +0,00128 |
| Druhý, přírůstek malých skupin jen u zvířat mimo galerii MiewID | 0/2 | −0,00441 |

Oba chybně přerušené páry ve druhém panelu patří jednomu mlokovi ve tříčlenné skupině. Předem stanovených 95 % správných řezů pro rozšíření o malé skupiny druhý panel nedosáhl. V prvním panelu byly čtyři skutečně smíšené střední skupiny a 22 chybných párů, které konzervativní pravidlo ponechalo spolu. Přestože 107 dosud správně rozpojilo **92 ze 92 různých dotčených označených párů** napříč dřívějšími a novými panely, v prvním novém panelu se ARI nezvýšilo. U malých skupin je stejný souhrn 84 z 88. Veřejný přínos obou variant zůstává otevřený. Po tomto měření obě CSV zůstala místními rezervami. Následující ověření 110 se smíšenou galerií vedlo k výběru samotného pravidla 107 do fronty. [Následné měření](../110_salamander_reference_overlap/README.md) [Podmínky rozhodnutí](protokol.md) · `groups.csv` · `evaluation.csv`

První vyhovující náhodný výběr podle předem daného počtu snímků měl seed 10923. V první polovině zbyly fotografie 293 různých jedinců, ve druhé 291. Snímky byly už použity v dřívějších panelech. Pro nový panel jsme z dotazů znovu spočítali původní HDBSCAN a jedenáct rozšířených sad. V dodatečné bance jsou jen identity nepřítomné v příslušném panelu. Pro krok 63 jsme naučili regresi a stanovili práh na různých jedincích z protější poloviny. Při výpočtu samostatného původního kroku 63 z jeho archivního rozdělení bylo všech 73 536 rozhodnutí o dvojicích na holdoutu a všech 237 016 rozhodnutí na soutěži shodných s archivem. Na nových panelech aplikujeme tento krok na samotný HDBSCAN. Úplná soutěžní predikce obsahuje ještě další předchozí fáze. `reproduction.csv` · `pattern_fit.csv.gz` · [Výpočet](../salamander_density_transfer.py)

```bash
export PYTHONPATH=/workspace:/workspace/models/lightglue_dependencies
export TORCH_HOME=/config/home/.cache/torch HF_HOME=/config/home/.cache/huggingface HF_HUB_OFFLINE=1
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=2 python -m experiments.salamander_density_transfer
```
