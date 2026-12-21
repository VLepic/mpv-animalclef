"""Write per-species Markdown experiment records from the stored measurements."""
import json
from pathlib import Path
import pandas as pd
from experiments.lora_data import OUT

TITLES={'lynx':'Rys','turtle':'Mořská želva','salamander':'Mlok','lizard':'Ještěr'}
METHODS={'direct':'Samostatné shlukování','corrected':'Oprava výchozích shluků','base':'Výchozí obrazová metoda'}
NAMES={'frozen':'Zmrazený encoder','adapted':'LoRA','older_finetune':'Dotrénované poslední dva bloky'}


def write_report(kind):
    folder=OUT/kind
    t=json.loads((folder/'training.json').read_text())
    d=json.loads((folder/'decision.json').read_text())
    lines=[f'# 60 – {TITLES[kind]} a adaptér LoRA přímo v MegaDescriptoru','',
           f'Trénink zahrnul {t["fit"]} fotografií a {t["train_classes"]} '+('zdrojových fotografií použitých jako třídy.' if kind=='lizard' else 'identit.'),
           f'Na {t["selection"]} ladicích fotkách byla vybrána epocha {t["selection_epoch"]} ze šesti. Adaptér má {t["parameters"]:,} učených parametrů.'.replace(',',' '),'']
    if kind=='lizard':
        lines += [f'Pro kontrolu jsme oddělili {t["synthetic_test_photos"]} dalších zdrojových fotografií. Pro každou z nich hledáme originál podle synteticky změněného obrazu. Pořadí výsledku určuje kosinus embeddingů. Neznámé opakované snímky stejného ještěra mohou v tomto úkolu vystupovat jako různé třídy.','',
                  '| Encoder | Ladicí MRR | Kontrolní MRR | Top 1 na kontrole | Medián odstupu od nejlepší záměny |',
                  '|---|---:|---:|---:|---:|']
        for name in ('frozen','adapted'):
            lines += [f'| {NAMES[name]} | {t[name+"_selection"]:.5f} | {t[name+"_test_mrr"]:.5f} | {t[name+"_test_top1"]:.5f} | {t[name+"_test_margin"]:.5f} |']
        lines+=['','Samostatné ještěří ARI nelze v těchto datech změřit. Pro soutěž zůstává dřívější obrazové párování.']
    else:
        ev=pd.read_csv(folder/'evaluation.csv')
        lines += [f'Párové AP na ladění se změnilo z {t["frozen_selection"]:.5f} na {t["adapted_selection"]:.5f}. Prah a váhu podpory galerie vybíráme zvlášť pro každý encoder na stejné sadě. Část ladicích dat se v druhém měření převzorkuje na jedno až čtyři setkání reprezentovaná fotkami na identitu.'.replace('setkání reprezentovaná fotkami','snímky'),'',
                  '| Varianta | Metoda | ARI na společných 384 | ARI u jedinců mimo galerii | Počet shluků |','|---|---|---:|---:|---:|']
        for r in ev.query("split=='common'").itertuples():
            if r.method=='base' and r.encoder!='frozen':continue
            label='Archiv' if r.method=='base' else NAMES[r.encoder]
            lines.append(f'| {label} | {METHODS[r.method]} | {r.ari:.5f} | {r.new_ari:.5f} | {r.clusters} |')
        n=len(pd.read_csv(folder/'full_clusters.csv'))
        lines+=['',f'Na všech {n} odložených fotkách vyšlo pro samostatné shlukování následující ARI. Společných 384 snímků je podmnožinou této sady.','']
        for r in ev.query("split=='full'").itertuples():
            lines.append(f'- {NAMES[r.encoder]} dosáhl {r.ari:.5f}, na nových jedincích {r.new_ari:.5f}.')
        selection={'keep_existing':'Žádná z těchto variant nesplnila číselné podmínky výběru.',
                   'direct':'Číselnými podmínkami výběru prošlo samostatné shlukování LoRA.',
                   'corrected':'Číselnými podmínkami výběru prošla oprava výchozích shluků pomocí LoRA.'}
        lines+=['',selection[d['action']],'Konečné rozhodnutí zahrnuje i kontrolu změněných párů a porovnání s druhým obrazovým modelem. [Výběr pro Kaggle](../README.md)',
                '','[Kalibrace a prahy](thresholds.json) · [Všechna srovnání](evaluation.csv) · [Predikce na holdoutu](common_clusters.csv)']
    lines+=['','[Protokol experimentu](../protokol.md) · [Průběh tréninku](training.json) · [Uložené váhy adaptéru](adapter.pt) · [Rozdělení snímků](split.csv) · [Trénovací skript](../../lora_train.py)','']
    (folder/'README.md').write_text('\n'.join(lines))


if __name__=='__main__':
    import sys
    for kind in sys.argv[1:]:write_report(kind)
