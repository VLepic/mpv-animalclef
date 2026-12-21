# LoRA na výřezech hlav rysů

LoRA mírně zlepšila párovou průměrnou přesnost (AP) při hledání stejného rysa podle hlavy. Na všech třech níže uvedených sadách rozlišovaly jedince nejlépe znaky celého těla. Kombinace adaptované hlavy a těla nezměnila na žádné z pěti označených sad ani jediný pár v plánované predikci 84. Pro soutěž by přidala dva páry připojením jednoho snímku. Tento pokus jsme neodeslali. `evaluation.csv` · `attachments.csv`

| Sada | Použitelné hlavy / fotky | AP hlavy před učením | AP hlavy po učení | AP těla | AP těla s adaptovanou hlavou |
|---|---:|---:|---:|---:|---:|
| Hlavní holdout | 184 / 384 | 0,199 | 0,209 | 0,603 | 0,498 |
| Smíšený panel | 571 / 946 | 0,119 | 0,124 | 0,393 | 0,306 |
| Z toho jedinci mimo původní galerii těla | 330 / 546 | 0,259 | 0,275 | 0,621 | 0,544 |

AP ve všech sloupcích počítáme na stejných použitelných fotkách. Ve smíšeném panelu vzrostlo AP hlavy pro dvojice s různým pohledem z 0,114 na 0,119. Skupinové ARI se počítá na celé příslušné sadě. `pair_quality.csv`

Ze 3 903 rysích fotek mělo 3 491 způsobilý čelní či boční pohled. Na 1 930 z nich prošel výřez hlavy kontrolou velikosti a masky. V soutěži prošlo 521 z 895 způsobilých fotek (27 z 37 čelních, 227 ze 418 levých a 267 ze 440 pravých). Adaptér MegaDescriptor-L-384 má 98 304 učených parametrů. K učení bylo k dispozici 192 výřezů od 14 z 15 vyčleněných rysů. Na 24 výřezech pěti dalších rysů vyšla nejlépe třetí ze šesti epoch. Pro kalibraci zbylo 187 dalších výřezů osmi jedinců. `masks.csv` · `photo_roles.csv` · `training.json` · `adapter.pt`

Ve 30 opakovaných výběrech galerie z osmi kalibračních rysů prošlo s adaptovanou hlavou 30 z 30 přidaných párů správně, při kombinaci s tělem 79 z 79. Jedna dvojice se v těchto úlohách může objevit opakovaně. Po přechodu na skutečné skupiny plánované metody měla na smíšeném panelu samostatná adaptovaná hlava dva přidané páry správně a dva chybně. Kombinace těla se zmrazenou hlavou správně přidala šest z deseti na smíšeném panelu a žádný ze čtyř na hlavním holdoutu. Prostor k opravám přitom existoval. Na hlavním holdoutu mělo 26 samostatných snímků k dispozici správnou čistou skupinu s alespoň dvěma použitelnými referencemi, na smíšeném panelu jich bylo 74. `calibration.csv` · `opportunities.csv` · `added_pairs.csv`

Z kořene projektu se nejprve spustí segmentace v prostředí SAM a pak trénink a vyhodnocení v prostředí projektu. Pro opakování pouze vyhodnocení z uložených embeddingů podporuje druhý příkaz přepínač `--evaluate-only`. [Protokol](protokol.md) · [Výpočet výřezů](../lynx_head_crops.py) · [Trénink a vyhodnocení](../lynx_head_lora.py)

```bash
export PYTHONPATH=/workspace:/workspace/models/sam3_runtime_dependencies
export TORCH_HOME=/config/home/.cache/torch HF_HOME=/config/home/.cache/huggingface HF_HUB_OFFLINE=1
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 /config/home/.venvs/sam3/bin/python -m experiments.lynx_head_crops
OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=2 /opt/venv/bin/python -m experiments.lynx_head_lora
```
