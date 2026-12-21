# Spuštění a orientace v projektu

## Baseline

Použil jsem Linux, Python 3.12 a GPU NVIDIA s CUDA. V kontejneru připojte kořen repozitáře do `/workspace` a rozbalená [soutěžní data](https://www.kaggle.com/competitions/animal-clef-26-zcu-fav/data) do `/data/animal-clef-26-zcu-fav`. Příkazy spouštějte z kořene projektu v samostatném prostředí Pythonu.

```bash
python -m pip install --extra-index-url https://download.pytorch.org/whl/cu128 -r requirements.lock
python tools/run_baseline.py run --data-root /data/animal-clef-26-zcu-fav --output ./outputs/baseline
```

[Baseline](../tools/run_baseline.py) používá MegaDescriptor-L-384. Při prvním spuštění potřebuje přístup k vahám modelu. Počítá lokální validaci a ukládá výsledky do `outputs/baseline/`. [Notebook](../notebooks/01_megadescriptor_baseline.ipynb) načítá i výstupy dalších experimentů.

[Fotografický atlas](../dataset_browser/README.md) umožňuje procházet lokálně připojené snímky podle druhu, jedince a pohledu.

## Testy

```bash
python -m pip install --no-deps -r requirements-salamander.txt
python -m pytest -q tests
```

Testy párování při prvním spuštění stahují váhy LightGlue pro SuperPoint a ALIKED. Testy lze spustit bez soutěžních fotografií.

## Experimenty a výsledky

- [Metody 00–40](methods/README.md) zahrnují základní model, segmentaci, lokální shody a dotrénování. [Původní přehled](METHODS_AND_RESULTS.md) zachycuje postup vývoje.
- [Srovnávací pokusy 01–09](../experiments/COMPARISONS.md) zahrnují mimo jiné [adaptaci přístupu HSU Lab](methods/34_hsu_lab_reprodukce_a_f.md) podle [Chen, Shen a Hsu (2026)](https://ceur-ws.org/Vol-4283/paper327.pdf). [Rejstřík experimentů](../experiments/README.md) odkazuje na postupy a výsledky pokusů 41–205.
- Větev **bez pořadí souborů** využívá [narovnání vzoru mloků](../experiments/63_salamander_pattern/README.md), [shodu dvou ze tří adaptérů](../experiments/146_salamander_majority/README.md) a [ověření želv](../experiments/172_turtle_stable_head_merges/README.md).
- Větev **s pořadím souborů** vychází ze stejného základu s ARI 0,60948. U mloků [hledá hranice skupin](../experiments/salamander_boundary/README.md) v pořadí exportu. Při náhodném přejmenování snímků by se tato informace ztratila.

Repozitář obsahuje zdrojové kódy, protokoly a vybrané metriky. Úplná reprodukce finálních výsledků vyžaduje postupné vytvoření mezivýsledků, například masek, embeddingů a dřívějších predikcí. Historické záznamy popisují stav v době experimentu. [Přehled skóre](KAGGLE_RESULTS.md) zahrnuje i pozdější odevzdání.

Pro segmentaci je třeba samostatně získat váhy SAM 3.1 do `models/sam3.1_multiplex.pt`. Nastavení odděleného prostředí popisuje [requirements-salamander.txt](../requirements-salamander.txt). Vybrané experimenty používají také MiewID, PEFT, FAISS, pyhesaff a kompilátor g++ s OpenMP. Některé kontroly historických odevzdání vyžadují přístup k původnímu účtu Kaggle. Automatické odesílání je v této kopii vypnuté.
