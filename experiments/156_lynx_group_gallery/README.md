# Přiřazování celých rysích skupin k pojmenované galerii

Žádný práh splňující požadavek na správná sloučení u alespoň tří různých rysů na oddělené kalibraci nevyšel. Při prahu 0,70 bylo správných **4 197 z 4 283** přidaných párů po deduplikaci. Všechny správné vztahy ale pocházely od jediného rysa. Při prahu 0,60 už bylo správně jen 40,6 % přidaných párů. Pevná kontrola 0,95 na soutěžních fotografiích nepřiřadila s dostatečnou jistotou žádnou skupinu. Do fronty jsme tuto metodu nezařadili. `calibration.csv` · `decision.json`

Na čtyřech trénovacích a čtyřech kalibračních panelech jsme obnovili celý postup 84 a maskované přeskupení 135 jen mezi dotazovanými fotkami. Zbývající snímky příslušných vývojových zvířat mohly sloužit jako reference. Použili jsme 15 trénovacích a 13 dalších kalibračních zvířat. Galerie byla postupně úplná, s jednou nebo s druhou polovinou skrytých jmen. Pro hodnocení mimo vývoj jsme přidali kontrolu s vynecháním úplně všech skutečně přítomných jmen. `episodes.csv` · `inventory.csv`

Při znalosti správných štítků by propojení úplně čistých skupin podle doložitelného jména přidalo na dvou úplných panelech **259 a 195 správných vztahů**, se ziskem druhového ARI 0,00385 a 0,00409 proti 135. Použitá regrese nedokázala takové skupiny spolehlivě vybrat. Při plné galerii a prahu 0,95 získalo na devíti označených měřeních jméno pouze šest výskytů fotografií. `evaluation.csv` · `votes.csv.gz` · [Protokol](protokol.md)

```bash
export PYTHONPATH=/workspace:/workspace/models/lightglue_dependencies
export TORCH_HOME=/config/home/.cache/torch OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=2
python -m experiments.lynx_group_gallery_panels
python -m experiments.lynx_group_gallery
```
