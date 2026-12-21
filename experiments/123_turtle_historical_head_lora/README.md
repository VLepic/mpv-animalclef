# LoRA naučená na hlavách želv z dřívějších let

Nová LoRA zvýšila párovou AP proti zmrazenému MegaDescriptoru při poznávání želv mezi roky na všech pěti 500snímkových panelech. Po přidání obou reprezentací ke stejné tělové metodě však LoRA na označených sadách nezískala žádný další správný pár a ztratila 20 různých správných párů zachycených zmrazeným modelem. Na samostatně shlukované polovině B snížila ARI o 0,00269 proti připravenému základu 75. Jejích 18 soutěžních sloučení představuje 99 nových párů. CSV jsme neodeslali. `comparison_with_frozen.json` · `evaluation.csv` · `decision.json`

| Odložený panel | Skutečné páry stejné želvy mezi roky | AP zmrazeného modelu | AP adaptéru 74 | AP nové LoRA |
|---|---:|---:|---:|---:|
| 2019–2020 | 182 | 0,460 | 0,509 | 0,505 |
| 2021–2022 | 867 | 0,384 | 0,415 | 0,424 |
| Řidší výběr | 77 | 0,131 | 0,141 | 0,150 |
| Výběr podle setkání | 436 | 0,257 | 0,278 | 0,283 |
| Pátý plný panel | 1 389 | 0,447 | 0,473 | 0,469 |

AP v tabulce používá všechny dvojice použitelných hlav z různých let. Ve třech posledních panelech bylo z tréninku staršího adaptéru známo 36, 28 a 24 želv. Novější adaptér žádné hodnoticí zvíře při učení ani výběru epochy neviděl. Při kalibraci skupin přidal správně 38/38 vztahů, na panelu podle setkání 38/80 a na půlce B jen 8/29. `all_pairs.csv` · `coverage.csv` · `added_pairs.csv`

Z 1 667 vybraných historických snímků do roku 2018 posloužilo 1 366 použitelných hlav 158 želv pro učení a 178 hlav dalších 20 želv pro volbu epochy. MegaDescriptor-L-384 měl 98 304 učených parametrů v projekcích Q a V posledních dvou bloků, rank 8. Pátá z šesti epoch zvýšila výběrové skóre z 0,341 na 0,386. Starší adaptér jsme na rozšířené sadě znovu spočítali a porovnali s 1 466 uloženými vektory, nejnižší kosinus činil 0,9999995. [Protokol](protokol.md) · `training.json` · `adapter.pt` · `reproduction.json`

```bash
python -m experiments.turtle_historical_head_lora selection
/config/home/.venvs/sam3/bin/python -m experiments.turtle_historical_head_lora heads
HF_HOME=/config/home/.cache/huggingface HF_HUB_OFFLINE=1 python -m experiments.turtle_historical_head_lora train
python -m experiments.turtle_historical_head_eval
```
