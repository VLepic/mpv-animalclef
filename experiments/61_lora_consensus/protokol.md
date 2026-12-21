# 61 – Sloučení shluků přes identitu potvrzenou dvěma modely

U rysů, mloků a želv porovnáme MiewID se zmrazeným MegaDescriptorem a MiewID s druhovým adaptérem z experimentu 60. Oba modely musí pro fotku vybrat stejnou identitu v označené galerii. Jistotu určí nejslabší ze čtyř hodnot v porovnání s jejich ladicím rozdělením. Pro každý model použijeme nejlepší kosinus a jeho odstup od druhé identity.

Na ladění vybereme nejširší pokrytí s přesností alespoň 97 %, nejméně deseti přijetími a třemi přijatými identitami. Na odložených a soutěžních fotkách povolíme sloučení přes tutéž galerijní identitu, pokud každý shluk obdržel jednoznačné hlasy a hlasuje alespoň polovina jeho členů. Každý shluk může být sloučen jednou. Jedno sloučení smí přidat nejvýše 64 párů.

Pro samostatnou soutěžní zkoušku má taková úprava zvýšit ARI alespoň o 0,002 proti původnímu shlukování, překonat kontrolu se zmrazeným modelem a na holdoutu přidat více správných než chybných párů. Na soutěžních datech musí dojít ke změně a počet přiřazených párů smí narůst nejvýše o čtvrtinu. Novou kontrolu porovnáme s přímým použitím LoRA prověřeným v experimentu 60. Ladění a holdout pro výběr slučovacího pravidla mají vzájemně různé identity.
