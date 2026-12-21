# Druhové adaptéry LoRA pro MegaDescriptor-L-384

**Výsledek na Kaggle** · Veřejné ARI 0.60979 · [Odevzdání 59514731](kaggle_result.json)

Želví adaptér při opravě výchozích shluků zvýšil veřejné soutěžní ARI z **0,60948 na 0,60979**. Odevzdání 59514731 používá původní obrazové predikce ostatních tří druhů. Kaggle vrací jedno skóre za odevzdání. Organizátoři původního ročníku počítají průměr čtyř druhových ARI. Soukromé skóre zatím není k dispozici. [Výsledek a kontrolní součet](kaggle_result.json) · `autonomous.csv` · [Výchozí odevzdání 58883201](../salamander_unordered/kaggle_result.json)

## Porovnání na odložených fotkách

První dva číselné sloupce ukazují, co se stane se samostatným shlukováním při přechodu ze zmrazeného modelu na LoRA. Poslední dva srovnávají dřívější soutěžní metodu s opravou jejích shluků pomocí podobnosti z adaptéru. Každý řádek používá stejných 384 označených snímků ve všech čtyřech sloupcích.

| Druh | Zmrazený model | LoRA | Soutěžní metoda | Po opravě pomocí LoRA |
|---|---:|---:|---:|---:|
| [Rys](lynx/README.md) | 0,15602 | 0,25995 | 0,37264 | 0,37265 |
| [Mlok](salamander/README.md) | 0,08510 | 0,10575 | 0,46382 | 0,45576 |
| [Mořská želva](turtle/README.md) | 0,86203 | 0,85699 | 0,75985 | 0,76292 |

U želv vychází pořadí samostatného shlukování na celém holdoutu 2 748 fotek opačně. LoRA dosáhla 0,79833 a zmrazený model 0,78857. Při opravách soutěžních shluků na společných 384 fotkách přibylo 16 správných párů jedné želvy a ubyly tři správné páry jiné želvy. V odeslaném CSV pravidlo přidalo 61 a odebralo 55 vztahů mezi fotkami. Počet želvích shluků klesl ze 183 na 175. Druhá vyzkoušená varianta se shodou LoRA a MiewID změnila jediný soutěžní shluk a získala 0,60948. `turtle/evaluation.csv` · [Porovnání s MiewID](../61_lora_consensus/README.md)

U rysů opravné pravidlo na holdoutu přidalo jednu správnou a dvě chybné dvojice. Souhlas LoRA s MiewID přidal 26 správných dvojic, ale na soutěžních datech ponechal původní přiřazení všech rysů. U mloků oprava pět správných a čtyři chybné vazby odebrala a zhoršila ARI. Predikce obou druhů jsme proto převzali z výchozího odevzdání.

U [ještěrů](lizard/README.md) chybějí označené trénovací fotografie. Adaptér se učil na 191 zdrojových snímcích z neoznačené soutěžní sady, výběr epochy využil dalších 41 a syntetická kontrola zbývajících 42. LoRA i zmrazený model přiřadily upravený obrázek k jeho originálu ve 42 případech ze 42. Skutečné ARI pro různé fotografie stejného jedince z tohoto měření určit nelze. Ještěří adaptér jsme do soutěžní predikce nezapojili.

## Trénink a reprodukce

Každý druh má vlastní uložený adaptér s 98 304 parametry a svůj seznam trénovacích a vyhodnocovacích snímků. Učí se projekce Q a V ve dvou posledních blocích Swin-L s rankem 8 a alpha 16. Zbytek MegaDescriptoru je zmrazený. U tří označených druhů trénink kombinuje kosinovou klasifikační ztrátu s marginem a párovou kontrastivní ztrátu. Ladicí sada pro výběr epochy a prahů neobsahuje žádného jedince ze společného holdoutu. Trénovací galerie může zahrnovat jiné fotografie některých odložených jedinců. Druhové záznamy uvádějí také výsledek pro jedince mimo galerii. [Protokol](protokol.md) · [Trénink](../lora_train.py) · [Vyhodnocení](../lora_evaluate.py)

Příkazy se spouštějí z kořene projektu s jeho archivovanými výřezy, galerií, původní revizí modelu a GPU.

```bash
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=3
python -m experiments.lora_data
python -m experiments.lora_train
python -m experiments.lora_evaluate
python -m experiments.lora_report lynx salamander turtle lizard
python -m experiments.lora_consensus
```

Soubor `adapter.pt` každého druhu obsahuje identifikaci a revizi základního modelu, vybranou epochu, rank, alpha a stav učených projekcí. Následující příklad načte želví adaptér a připojí ho k celému encoderu pro vstupní RGB výřez 384 × 384 s normalizací 0,5/0,5.

```python
import torch
from experiments.lora_data import OUT, backbone
from experiments.lora_train import Tail

model = backbone()
tail = Tail(model).cuda()
checkpoint = torch.load(OUT / 'turtle' / 'adapter.pt', map_location='cpu', weights_only=True)
expected = {name for name, param in tail.named_parameters() if param.requires_grad}
assert set(checkpoint['weights']) == expected
tail.load_state_dict(checkpoint['weights'], strict=False)
model.eval()
# S jedním nebo více připravenými výřezy v images na GPU:
# with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
#     vectors = torch.nn.functional.normalize(model(images).float())
```
