# Volatility risk premium e strategie in opzioni su S&P 500

Risultati della ricerca sulle option chain end-of-day delle opzioni SPX dal 2010 al 2023 (fonte: [OptionsDX](https://www.optionsdx.com/), dataset SPX Option Chains; opzioni su indice S&P 500 di stile europeo, cash-settled, quotate al Cboe): esistenza del volatility risk premium, backtest di dieci famiglie di strategie non direzionali, rassegna della letteratura.

## Contenuto

| Percorso | Contenuto |
|---|---|
| `paper/paper_it.pdf`, `paper/paper_en.pdf` | documento completo in italiano e in inglese (sorgenti `.tex` accanto) |
| `paper/figure/` | figure in PDF, nelle due lingue |
| `dati/` | risultati: `vrp.json`, `sito.json` (configurazioni e serie mensili), `garch_strike.json` (strike scelti dalla densità GARCH), `garch_ev.json` (combinazione scelta per valore atteso massimo), `garch_tp.json` (take profit con le regole GARCH sui put credit spread a 45 giorni), `esempio_ev.json` (esempio della scelta per valore atteso), `distribuzioni.json` (forma della distribuzione dei rendimenti), parametri GARCH, controlli di qualità |
| `codice/` | pipeline Python completa e modelli dei documenti |
| `option_chain/` | option chain di partenza: 22 archivi `spx_eod_*.7z` del dataset SPX Option Chains di OptionsDX, end-of-day 2010–2023, 693 MB; impronte SHA-256 in `SHA256SUMS` |
| `intermedi/` | file intermedi in Parquet: operazioni simulate una per una (`operazioni.parquet` backtest principale, `operazioni_garch.parquet` strike scelti per probabilità GARCH, `operazioni_ev.parquet` combinazione scelta per valore atteso, `operazioni_tp_garch.parquet` le stesse operazioni a 45 giorni con take profit), pannello giornaliero di volatilità implicita e realizzata (`pannello.parquet`), serie per scadenza obiettivo (`serie_*.parquet`), sottostante (`sottostante.parquet`), previsioni GARCH (`garch.parquet`) |
| `materiale/overleaf/` | PDF del progetto Overleaf da cui è partito il lavoro |

## Risultati principali

- Volatilità implicita model-free a 30 giorni meno realizzata: +3,45 punti (t 6,48). Volatilità at-the-money meno realizzata: +0,72 punti (t 1,36). Il premio è nelle wing.
- Premio at-the-money significativo nel 2010–2014, nullo nel 2015–2019 e nel 2020–2023.
- 434 configurazioni, 1.310.509 operazioni simulate. Sharpe mediano +0,39 ai prezzi mid e −0,40 ai prezzi bid-ask.
- Configurazioni con alfa positivo significativo rispetto all'indice: 16,4% ai prezzi mid, 2,5% ai prezzi bid-ask.
- Filtro di sospensione sulla volatilità realizzata (HV21 oltre il 25%): Sharpe mediano da −0,30 a −0,34, mese peggiore invariato. Gli strike scelti per delta si allargano già con la volatilità implicita.
- Distribuzione dei rendimenti: skewness per operazione negativa nel 96% delle configurazioni, normalità della serie mensile rifiutata (Jarque-Bera, 1%) nel 92%. Short put delta 0,16 a 45 giorni: skewness −9,5 ed excess kurtosis 108 per operazione, contro −1,1 e 4,8 dell'indice sullo stesso orizzonte.
- Configurazioni a rendimento cumulato più alto per famiglia (ladder, prezzi bid-ask): put credit spread Δ0,30/0,05 a 7 giorni +798% (Sharpe 0,43, mese peggiore −147% del capitale impegnato), short put Δ0,30 a 30 giorni +298% (Sharpe 0,85), iron condor Δ0,30/0,05 a 45 giorni con take profit 50% +105%, long put Δ0,30 a 45 giorni −4.409%. Nessuna ha distribuzione normale.
- Strike scelti dalla densità GARCH invece che dal delta (96 configurazioni appaiate, 2012–2023): Sharpe più alto solo nel 32% dei casi. Short put: Sharpe mediano 0,90 contro 0,84 ma drawdown mai più basso; put credit spread: peggiore in 16 configurazioni su 16.
- Combinazione scelta per valore atteso massimo sotto la densità GARCH (24 configurazioni, 2012–2023): put credit spread con Sharpe più alto di ogni livello di delta a tutte le scadenze (mediana 0,82 contro 0,70) ma differenza non significativa; short call peggiore (−0,94 contro −0,60, t tra −3,0 e −2,8). Valori attesi calibrati sul lato put, non sul lato call (densità senza deriva) né per le opzioni comprate.
- Take profit al 50% con le regole GARCH sulle tre configurazioni con alfa significativo (put credit spread a 45 giorni, put venduta a delta 0,16, 0,20 e 0,30, wing a delta 0,05; 2012–2023, prezzi bid-ask): regola delta Sharpe 1,15, 1,13 e 1,01, alfa significativo; strike per probabilità GARCH Sharpe 0,64, 0,64 e 0,68, drawdown massimo dal 25% al 76% al livello 0,16, alfa non significativo, differenza degli Sharpe con t tra −1,5 e −2,1 (Ledoit-Wolf). Regola EV 0,85, ma il risultato dipende da 14 operazioni su 2.352 con margine sotto l'1% del forward: con un vincolo di margine minimo all'ingresso 1,31, differenza non significativa e vincolo introdotto a posteriori.

## Riproduzione

Dati di partenza: gli archivi in `option_chain/` (controllo di integrità: `cd option_chain && sha256sum -c SHA256SUMS`). Sono gli stessi file del repository `finance-thinking/options_strategy`, branch `strategies_backtest`, cartella `data/option_chain_data/SPX_OPTION_DATA_ZIP`. I file più pesanti generati lungo la pipeline (Parquet mensili, 648 MB; catena arricchita, circa 550 MB) non sono inclusi: si rigenerano dagli archivi con i primi tre passi.

```bash
pip install numpy pandas scipy pyarrow py7zr arch matplotlib
S=codice; mkdir -p pq raw out/fig
python $S/converti.py option_chain pq raw                     # 7z -> Parquet mensili
python $S/prepara.py pq out                                   # catena compatta, serie del sottostante
for y in $(seq 2010 2023); do python $S/arricchisci.py out $S $y; done   # forward, IV, delta
python $S/pannello.py out                                     # IV ATM, varianza model-free, varianza realizzata
python $S/garch.py out                                        # GJR-GARCH-t senza informazioni future
python $S/vrp.py out $S                                       # statistiche sul premio
python $S/bt.py out && python $S/cal.py out                   # backtest
python $S/stat_bt.py out $S && python $S/filtro_vol.py out $S # sintesi, filtro sulla volatilità realizzata
python $S/distribuzioni.py out $S                             # distribuzione dei rendimenti e code
python $S/distanza_strike.py out --scrivi                    # distanza degli strike per livello di IV, in filtro_vol.json
python $S/bt_garch.py out $S && python $S/fig_garch.py out    # strike scelti dalla densità GARCH
python $S/bt_ev.py out $S && python $S/fig_ev.py out          # combinazione scelta per valore atteso massimo GARCH
python $S/fig_esempio_ev.py out $S                            # esempio di una seduta: payoff e mappa del valore atteso
python $S/bt_tp_garch.py out $S && python $S/fig_tp_garch.py out   # take profit con le regole GARCH, put credit spread a 45 giorni
python $S/sintesi.py out                                      # sito.json (dati per tabelle e figure), figure
python $S/costruisci_paper.py out $S/modelli build            # i due paper in LaTeX e PDF
```

Tempo complessivo: circa mezz'ora; memoria necessaria circa 6 GB.

## Scaricare il branch

Gli archivi delle option chain portano il branch a circa 0,7 GB. Per scaricare solo codice, risultati e paper:

```bash
git clone --branch option-trading --single-branch --filter=blob:none --sparse https://github.com/giordanomargotti/trading
cd trading && git sparse-checkout set opzioni/codice opzioni/dati opzioni/paper
```

Chi lavora solo sull'app del branch `main` può clonare quel branch da solo con `git clone --branch main --single-branch`, senza scaricare questi file.

## Autori

Giordano Margotti, Alex Crescentini, Alessandro Celani, Giulio Sciacchitano (gruppo di lavoro finance-thinking).

## Fonti non incluse

La option chain XSP (IVolatility, 2014–2026) del repository `AlexCrescentini/backtest_put_credit_spread` è archiviata con Git LFS e non è inclusa nell'archivio ZIP esaminato; il codice di quel repository non è incluso in attesa del consenso dell'autore. Il materiale della cartella Google Drive del progetto (script, snapshot giornalieri, documenti) non è ancora integrato.

I dati OptionsDX restano soggetti alle condizioni d'uso del fornitore.

Documento di ricerca. Non costituisce consulenza in materia di investimenti.
