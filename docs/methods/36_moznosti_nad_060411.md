# 36 – Kde zlepšit odevzdání s veřejným ARI 0,60411

Výchozí bod je odevzdání 58532464. Pro kontrolu používáme jeho uložené predikce a pravé identity stejných 1 152 validačních fotek jako v pokusu 34. Při změně jedné větve počítáme celkové ARI ze všech těchto fotek dohromady. [Ověřené odevzdání](../../experiments/results/08_hsu_full/combined_k80_p512/kaggle_result.json) · `../../experiments/results/10_hsu_next_steps/diagnostics.json`

## Želvy a spojování rozdělených identit

Varianta za 0,60411 už u želv vynechává spojování podle reprezentantů ve fázi A. Na 384 fotkách má na konci 1 367 správně spojených dvojic, nula chybně spojených a 1 913 vynechaných správných. Ověřili jsme proto možnost doplnit spoje starším MegaDescriptorem. Používáme archivované RGB embeddingy, average linkage a kosinový práh 0,35 z původního ladění. Shlukování proběhlo znovu přímo na 384 validačních a samostatně na 500 soutěžních fotkách. [Výchozí pipeline](../../experiments/hsu_reproduction/run.py) · `../../outputs/baseline/parameters.json`

Pravidlo pro doplnění spojů pracuje s celými shluky HSU. Ke spojení jsou způsobilé ty, jejichž všechny fotky MegaDescriptor přiřadí do jedné skupiny. V rámci jedné skupiny MegaDescriptoru spojíme způsobilé shluky, pokud alespoň jeden z nich obsahuje dvě nebo více fotek. Tím se zachovají všechny původní spoje HSU.

| Želví větev | Želví ARI | Celkové lokální ARI | Správné / chybné dvojice u želv | Přidané / odebrané dvojice na soutěžních fotkách |
|---|---:|---:|---:|---:|
| Výchozí 58532464 | 0,57724 | 0,44866 | 1 367 / 0 | 0 / 0 |
| Doplnění spojů MegaDescriptorem | 0,83063 | 0,51071 | 2 364 / 5 | 66 / 0 |
| Celá želví větev z MegaDescriptoru | 0,89395 | 0,53017 | 2 706 / 39 | 237 / 304 |

Z 997 správných doplnění na holdoutu připadlo 844 na páry z různých dnů a 967 na pouhé dvě identity. Po vyřazení obou identit z hotových predikcí se želví ARI zvýšilo z 0,82959 na 0,84216. Na soutěžních fotkách je 46 z 66 doplněných dvojic z různých dnů. Největší želví shluk má v obou variantách s HSU 12 fotek. První následný test proto doporučujeme na dalších označených identitách s více dny pozorování a se stejným prahem. Veřejné ARI obou nových kombinací zůstává neověřené. `../../experiments/results/10_hsu_next_steps/diagnostics.json`

## Mloci a sporné spoje

Na stejných 384 označených fotkách jsme srovnali dvojice spojené výchozím HSU a archivovanou metodou D se žlutými skvrnami. Kde se obě metody shodly, bylo 120 správných dvojic a jedna chybná. Spoje pouze z HSU obsahovaly 50 správných a 146 chybných dvojic. Pouze D našla 25 správných a 17 chybných. Srovnáváme hotové shluky po zarovnání na ID, tedy včetně nepřímých spojů. [Metoda D](05_D_spots_superpoint_lightglue.md) · `../../experiments/results/10_hsu_next_steps/diagnostics.json`

Další pokus bych zaměřil na spoje mezi skupinami, které D odděluje, ale HSU sjednotilo. Přezkoušel bych nejslabší propojení mezi nimi podle geometrie odpovídajících žlutých skvrn na těle. Na ladicí sadě by se měřilo, kolik chybných a správných dvojic zmizí po rozdělení skupiny. Ram Lab také uvádí přínos lokálních shod na segmentované žluté kresbě v původním AnimalCLEF. [Ram Lab](https://clef-staging.pages.dev/paper372.pdf)

## Rysi a změny pohledu

Na holdoutu spojil výchozí HSU při stejném pohledu 2 118 ze 4 528 správných dvojic. Mezi rozdílnými pohledy spojil 1 777 z 9 253. Jako další pokus bych použil galerijní identity zachycené z více pohledů. Dvě soutěžní skupiny mohou dostat návrh na spojení, když každá silně odpovídá jiné fotce stejného galerijního rysa ve svém pohledu. Přínos lze ověřit zvlášť na známých a nových identitách, zejména zda se nové identity mylně nepřipojují ke známým. `../../experiments/results/10_hsu_next_steps/diagnostics.json`

## Návrh segmentace kresby

U mloků lze ručně opravit část masek žlutého vzoru z metody D. U rysů lze na výřezech stejného boku označit středy teček, případně celé skvrny, pokud potřebujeme porovnávat obrysy. Výřez má zahrnout i okolní srst. Nečitelné oblasti lze vyloučit z tréninkové ztráty. Pro středy by malá síť předpovídala mapu s maximem v každé anotované tečce, pro obrysy pravděpodobnost kresby pro každý pixel. [Dosavadní izolace žlutého vzoru](05_D_spots_superpoint_lightglue.md) · [Architektura U-Net](https://arxiv.org/abs/1505.04597)

První kontrola by porovnala původní párování a párování s ručně opravenými maskami na stejných validačních dvojicích stejného pohledu. Dvojice různých, vzhledově podobných zvířat vybereme mezi kandidáty HSU. Detaily porovnáváme v původním obrazu a vážíme je podle pravděpodobnosti kresby. Ověřujeme prostorovou shodu několika různých skvrn v překrývající se části těla. Pokud opravené masky pomohou při stejné míře chybných spojení, má smysl dotrénovat segmentátor a na odložených identitách změřit, kolik z tohoto zisku zachová. [Geometrické ověření kresby při reidentifikaci](https://link.springer.com/article/10.1007/s11263-024-02071-1)
