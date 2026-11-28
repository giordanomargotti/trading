"""Take profit al 50% sui put credit spread a 45 giorni con gli strike scelti dalla densità GJR-GARCH.

Domanda: le tre configurazioni del backtest principale con alfa significativo rispetto all'indice ai prezzi bid-ask
(put credit spread con put venduta a delta 0,16, 0,20 e 0,30, wing a delta 0,05, scadenza a 45 giorni, take profit al
50% del credito) migliorano se gli strike si scelgono con la densità GARCH invece che con il delta di mercato?

Regole a confronto, sulle stesse operazioni di bt_garch.py e bt_ev.py (stesse sedute di ingresso, stessi strike):
- delta: put venduta al delta di mercato più vicino a p, wing a delta 0,05 (la regola di bt.py);
- garch: put venduta allo strike con probabilità p di finire in the money sotto la densità GARCH, wing allo strike con
  probabilità 0,05 (bt_garch.py);
- ev: put credit spread con valore atteso massimo per contratto sotto la densità GARCH, aperto se il valore atteso è
  positivo (bt_ev.py); non ha un livello p.
Uscite: tenuta a scadenza (hold) e take profit al 50% del credito (tp50), con lib.esiti, la stessa funzione di bt.py:
chiusura alla prima seduta in cui il P&L al prezzo medio di chiusura raggiunge metà del credito, pagando di nuovo il
semi-spread e le commissioni di ogni gamba.

Ipotesi dichiarate:
- la scelta degli strike è quella di bt_garch.py e bt_ev.py, fatta sul payoff a scadenza: la regola ev non conosce
  l'uscita anticipata (il valore atteso di una posizione chiusa prima della scadenza richiederebbe un modello della
  superficie di volatilità lungo le traiettorie simulate, che qui non si introduce);
- quotazioni lette in precisione a 32 bit come in bt.py e bt_garch.py; i prezzi della catena sono già memorizzati a
  32 bit da converti.py, quindi la lettura non li altera e anche le operazioni ev coincidono con quelle di bt_ev.py;
- stesse commissioni (1 dollaro per gamba, in apertura e in chiusura) e stessa scala a capitale costante di stat_bt.py.

Confronti appaiati, rendimenti mensili ai prezzi bid-ask: garch contro delta sulle sedute in cui entrambe le regole
aprono un'operazione (come in bt_garch.py); ev contro delta su tutte le sedute della regola delta (come in bt_ev.py) e,
separatamente, delta sulle sole sedute in cui la regola ev apre un'operazione. Per ogni confronto: differenza delle
medie con t di Newey-West (3 ritardi) e differenza degli Sharpe con t di Ledoit e Wolf (2008, lib.diff_sharpe, stessi
3 ritardi); alfa rispetto all'indice S&P 500 sugli stessi mesi.

Sensibilità della regola ev: la regola sceglie liberamente la larghezza e, in poche sedute con quotazioni molto larghe e
non coerenti tra strike vicini (soprattutto nel marzo 2020), apre spread stretti con credito medio quasi pari alla
larghezza, cioè con margine vicino a zero: è il meccanismo per cui il rapporto tra valore atteso e margine diverge
(bt_ev.py). Su queste operazioni il rendimento sul margine vale diverse volte il capitale e pesa sull'intera serie. Le
statistiche della regola ev si riportano quindi anche senza le operazioni con margine inferiore all'1% del forward
(soglia MARG_MIN; nessuna operazione delta o garch è sotto il 2%), con la stabilità rispetto alle soglie in SOGLIE.
Controlli: la regola delta con take profit riproduce le operazioni tp50 di operazioni.parquet (put credit spread, wing
d05, 45 giorni); le operazioni tenute a scadenza riproducono il P&L di operazioni_garch.parquet e operazioni_ev.parquet.
Uso: python bt_tp_garch.py <cartella out> <cartella src>
"""
import sys, glob, json, numpy as np, pandas as pd
from scipy import stats
sys.path.insert(0, sys.argv[2])
from lib import hac_mean, diff_sharpe, capm, vicino, matrici, esiti, rendimenti_operazioni, rendimenti_mensili_spx, scala_mensile, statistiche_mensili

out = sys.argv[1]
FEE = 1.0                                   # dollari per gamba e per contratto, come in stat_bt.py
D = 45                                      # scadenza obiettivo delle tre configurazioni
LIV = [0.16, 0.20, 0.30]                    # delta (regola delta) o probabilità ITM (regola garch) della put venduta
USCITE = (('tp50', 0.5, None),)             # take profit al 50% del credito, senza stop loss, come in bt.py
GEST = ('hold', 'tp50')
TOL_K = 1e-6                                # tolleranza nel ritrovare uno strike registrato tra gli strike quotati
MARG_MIN = 0.01                             # sensibilità ev: margine minimo in quota del forward
SOGLIE = (0.005, 0.01, 0.02, 0.03)          # soglie alternative, per verificare che il risultato non dipenda dalla scelta

u = pd.read_parquet(out + '/sottostante.parquet').close
ud = u.index.values
giorno = lambda t: np.datetime64(t, 'D')

# ---------------------------------------------------------------- operazioni di partenza: ingresso e strike di bt_garch.py e bt_ev.py
COLS = ['regola', 'par', 't', 'E', 'k_put', 'k_ala_put', 'margine', 'credito', 'pnl_mid']
g = pd.read_parquet(out + '/operazioni_garch.parquet')
g = g[(g.fam == 'PCS') & (g.D == D) & g.par.round(2).isin(LIV)].assign(par=lambda x: x.par.round(2))
v = pd.read_parquet(out + '/operazioni_ev.parquet')
v = v[(v.fam == 'PCS') & (v.D == D)].assign(regola='ev', par=0.0, k_ala_put=lambda x: x.k_put - x.larghezza)   # par = 0: nessun livello
op = pd.concat([g[COLS], v[COLS]], ignore_index=True).rename(columns={'margine': 'margine_rif', 'credito': 'credito_rif', 'pnl_mid': 'pnl_rif'})
print('operazioni di partenza', op.groupby(['regola', 'par']).size().to_dict(), flush=True)
per_E = {giorno(E): x for E, x in op.groupby('E')}

# ---------------------------------------------------------------- catena delle sole scadenze usate, stessa precisione di bt.py
cols = ['QUOTE_DATE', 'EXPIRE_DATE', 'STRIKE', 'F', 'UNDERLYING_LAST', 'C_BID', 'C_ASK', 'P_BID', 'P_ASK', 'P_DX', 'C_DX']
ch = pd.concat([pd.read_parquet(f, columns=cols).astype({c: 'float32' for c in cols[2:] if c != 'UNDERLYING_LAST'}) for f in sorted(glob.glob(out + '/c2/*.parquet'))], ignore_index=True)
ch = ch[ch.EXPIRE_DATE.isin(list(op.E.unique()))].sort_values(['EXPIRE_DATE', 'QUOTE_DATE', 'STRIKE']).reset_index(drop=True)

# ---------------------------------------------------------------- stesse posizioni, esiti con e senza take profit
rec, scarti = [], []
for E, gE in ch.groupby('EXPIRE_DATE', sort=False):
    x = per_E.get(giorno(E))
    if x is None: continue
    dts, Ks, M, mid, hsp, Frow, Srow = matrici(gE)
    ST = u.values[np.searchsorted(ud, np.datetime64(E), side='right') - 1]
    quotati = np.isfinite(Ks)
    for r in x.itertuples(index=False):
        i = int(np.searchsorted(dts, np.datetime64(r.t)))
        j = vicino(Ks, r.k_put, quotati, TOL_K); w = vicino(Ks, r.k_ala_put, quotati, TOL_K)
        if i >= len(dts) or dts[i] != np.datetime64(r.t) or j < 0 or w < 0:
            raise ValueError(f'operazione non ritrovata nella catena: {r}')
        legs = [('P', j, -1), ('P', w, 1)]
        v0 = sum(q * mid[s][i, k] for s, k, q in legs); h0 = sum(hsp[s][i, k] for s, k, q in legs)
        credit = -v0; margin = (Ks[j] - Ks[w]) - credit
        pay = sum(q * max(Ks[k] - ST, 0.0) for s, k, q in legs)
        scarti.append((r.regola, abs((pay - v0) - r.pnl_rif), abs(margin - r.margine_rif)))
        base = (r.regola, r.par, r.t, E, len(legs), margin, credit, Srow[i], Frow[i], ST, Ks[j], Ks[w], abs(M['P_DX'][i, j]), abs(M['P_DX'][i, w]))
        for esito in esiti(mid, hsp, legs, i, v0, h0, credit, pay, dts, r.t, E, USCITE):
            rec.append(base + esito)
tr = pd.DataFrame(rec, columns=['regola', 'par', 't', 'E', 'gambe', 'margine', 'credito', 'S', 'F', 'ST', 'k_put', 'k_ala_put', 'delta_put', 'delta_ala',
                                'gest', 'pnl_mid', 'hs', 'gambe_chiusura', 'giorni', 'uscita'])
tr.to_parquet(out + '/operazioni_tp_garch.parquet', index=False)
print('operazioni', len(tr), tr.groupby(['regola', 'gest']).size().to_dict(), flush=True)

# ---------------------------------------------------------------- controlli
sc = pd.DataFrame(scarti, columns=['regola', 'pnl', 'margine'])
ctrl = {'hold_' + k: dict(pnl=float(d.pnl.max()), margine=float(d.margine.max()), n=int(len(d))) for k, d in sc.groupby('regola')}
rif = pd.read_parquet(out + '/operazioni.parquet')
rif = rif[(rif.fam == 'PCS') & (rif.ala == 'd05') & (rif.D == D) & rif.par.round(2).isin(LIV) & (rif.gest == 'tp50')].assign(par=lambda x: x.par.round(2))
a = tr[(tr.regola == 'delta') & (tr.gest == 'tp50')].merge(rif, on=['par', 't', 'E'], suffixes=('', '_rif'))
ctrl['tp50_delta'] = dict(confrontate=int(len(a)), attese=int(((tr.regola == 'delta') & (tr.gest == 'tp50')).sum()),
                          scarto_pnl=float((a.pnl_mid - a.pnl_mid_rif).abs().max()), scarto_hs=float((a.hs - a.hs_rif).abs().max()),
                          giorni_diversi=int((a.giorni != a.giorni_rif).sum()), uscite_diverse=int((a.uscita != a.uscita_rif).sum()))
print('controlli:', ctrl, flush=True)

# ---------------------------------------------------------------- statistiche
tr = rendimenti_operazioni(tr, FEE)
mesi = pd.period_range(tr.mese.min(), tr.mese.max(), freq='M')
rbm = rendimenti_mensili_spx(u); rbm.index = rbm.index.to_period('M'); rb = rbm.reindex(mesi).values
assert np.isfinite(rb).all(), 'rendimenti mensili dell\'indice mancanti nel periodo'
def sintesi(x):
    """Scala mensile ai prezzi bid-ask di un insieme di operazioni e sue statistiche (Sharpe anche ai prezzi medi)."""
    R = scala_mensile(x, 'rho1', D, mesi); m = statistiche_mensili(R); c = capm(R, rb)
    return R, dict(sharpe=m['sharpe'], sharpe_mid=statistiche_mensili(scala_mensile(x, 'rho0', D, mesi))['sharpe'], media_annua=m['media_annua'],
                   vol_annua=m['vol_annua'], t=m['t'], max_dd=m['max_dd'], mese_peggiore=m['mese_peggiore'], alfa_annuo=c['alfa_annuo'],
                   t_alfa=c['t_alfa'], beta=c['beta'], operazioni=int(len(x)), rho=float(x.rho1.mean()), vincenti=float((x.rho1 > 0).mean()),
                   peggiore=float(x.rho1.min()), asimmetria=float(stats.skew(x.rho1)), quota_tp=float((x.uscita == 1).mean()),
                   giorni=float(x.giorni.mean()), credito_su_margine=float((x.credito / x.margine).mean()), spread_su_margine=float(x.b.mean()),
                   delta_put=float(x.delta_put.mean()),
                   delta_ala=float(x.delta_ala.mean()), dist_put=float((1 - x.k_put / x.F).mean() * 100),
                   larghezza_pct=float(((x.k_put - x.k_ala_put) / x.F).mean() * 100))
def differenza(Ra, Rb):
    """Serie Ra meno serie Rb: differenza della media annua (t di Newey-West) e degli Sharpe (t di Ledoit e Wolf)."""
    dm, se, tt = hac_mean(Ra - Rb, 3); ds, ts = diff_sharpe(Ra, Rb, 3)
    return dict(media_annua=float(12 * dm), t=float(tt), sharpe=ds, t_sharpe=ts)
piccolo = lambda x, s: x.margine < s * x.F                          # operazioni con margine sotto la soglia s del forward
C, SER = {}, {}
for gest in GEST:
    y = tr[tr.gest == gest]; o = {}
    e = y[y.regola == 'ev']; Re, se_ = sintesi(e)
    ef = e[~piccolo(e, MARG_MIN)]; Ref, sef = sintesi(ef)
    for p in LIV:
        d = y[(y.regola == 'delta') & (y.par == p)]; q = y[(y.regola == 'garch') & (y.par == p)]
        comuni = set(d.t) & set(q.t)
        Rd, sd = sintesi(d[d.t.isin(comuni)]); Rg, sg = sintesi(q[q.t.isin(comuni)])
        Rda, sda = sintesi(d)                                       # delta su tutte le sue sedute: riferimento della regola ev
        _, sds = sintesi(d[d.t.isin(set(e.t))])                     # delta sulle sole sedute in cui la regola ev apre
        o[f'{p:.2f}'] = dict(sedute=len(comuni), delta=sd, garch=sg, garch_meno_delta=differenza(Rg, Rd), delta_tutte=sda, delta_sedute_ev=sds,
                             ev_meno_delta=differenza(Re, Rda), ev_filtrata_meno_delta=differenza(Ref, Rda))
        SER[f'{gest}|delta|{p:.2f}'] = [round(float(z), 6) for z in Rd]; SER[f'{gest}|garch|{p:.2f}'] = [round(float(z), 6) for z in Rg]
    o['ev'] = se_; o['ev_filtrata'] = sef
    o['ev_soglie'] = {f'{s:.3f}': dict(escluse=int(piccolo(e, s).sum()), **{k: v for k, v in sintesi(e[~piccolo(e, s)])[1].items() if k in ('sharpe', 'sharpe_mid', 'max_dd', 'mese_peggiore')})
                      for s in SOGLIE}
    SER[f'{gest}|ev'] = [round(float(z), 6) for z in Re]; SER[f'{gest}|ev_filtrata'] = [round(float(z), 6) for z in Ref]
    C[gest] = o
# operazioni ev escluse nella sensibilità: rendimento sul margine ai prezzi bid-ask nelle due gestioni e percentile della
# volatilità implicita ATM a 45 giorni della seduta di ingresso, tra le sedute del periodo
xe = tr[(tr.regola == 'ev') & piccolo(tr, MARG_MIN)]
iv = pd.read_parquet(out + f'/serie_{D}.parquet').iv_atm; iv = iv[iv.index >= tr.t.min()].rank(pct=True)
ESC = [dict(t=str(t.date()), E=str(pd.Timestamp(E).date()), k_put=float(k), k_ala_put=float(ka), margine_pct=float(100 * m / F), credito_su_larghezza=float(c / (k - ka)),
            percentile_iv=float(iv.get(t, np.nan)), **{'rho_' + g: float(xe[(xe.gest == g) & (xe.t == t)].rho1.iloc[0]) for g in GEST})
       for t, E, k, ka, m, F, c in xe[xe.gest == 'hold'][['t', 'E', 'k_put', 'k_ala_put', 'margine', 'F', 'credito']].itertuples(index=False)]
# effetto del take profit dentro ogni regola: tp50 meno hold, stesse operazioni
TP = {}
for k in ['delta|' + f'{p:.2f}' for p in LIV] + ['garch|' + f'{p:.2f}' for p in LIV] + ['ev', 'ev_filtrata']:
    TP[k] = differenza(np.array(SER[f'tp50|{k}']), np.array(SER[f'hold|{k}']))
tot = dict(dal=str(tr.t.min().date()), al=str(tr.t.max().date()), mesi=len(mesi), primo_mese=str(mesi[0]), ultimo_mese=str(mesi[-1]),
           operazioni=int((tr.gest == 'hold').sum()), fee=FEE, D=D, livelli=LIV, marg_min=MARG_MIN, soglie=list(SOGLIE),
           margine_min_pct={k: float(100 * (d.margine / d.F).min()) for k, d in tr[tr.gest == 'hold'].groupby('regola')})
json.dump(dict(config=C, effetto_tp=TP, serie=SER, mesi=[str(m) for m in mesi], totale=tot, controllo=ctrl, ev_escluse=ESC),
          open(out + '/garch_tp.json', 'w'), separators=(',', ':'))

def riga(regola, p, s, dd):
    """Riga del riepilogo a schermo: statistiche s di una regola e confronto dd con la regola delta (vuoto per la delta)."""
    return dict(regola=regola, p=p, n=s['operazioni'], dput=s['delta_put'], dala=s['delta_ala'], largh=s['larghezza_pct'], cm=s['credito_su_margine'],
                spr=s['spread_su_margine'], tp=s['quota_tp'], gg=s['giorni'], vinc=s['vincenti'], ann=s['media_annua'], sh=s['sharpe'], sh_mid=s['sharpe_mid'],
                dd=s['max_dd'], peg=s['mese_peggiore'], alfa=s['alfa_annuo'], t_alfa=s['t_alfa'], t_media=dd.get('t', np.nan), t_sharpe=dd.get('t_sharpe', np.nan))

def stampa():
    pd.set_option('display.width', 250)
    lv = [f'{p:.2f}' for p in LIV]
    for gest in GEST:
        Cg = C[gest]
        rows = [riga(r, p, Cg[p][r], Cg[p]['garch_meno_delta'] if r == 'garch' else {}) for p in lv for r in ('delta', 'garch')]
        rows += [riga('ev', '-', Cg['ev'], Cg['0.20']['ev_meno_delta']), riga('ev_filtrata', '-', Cg['ev_filtrata'], Cg['0.20']['ev_filtrata_meno_delta'])]
        print(gest); print(pd.DataFrame(rows).round(3).to_string())
        for k in ('ev_meno_delta', 'ev_filtrata_meno_delta'):
            print(' ', k, 'per livello, t medie / t Sharpe:', {p: (round(Cg[p][k]['t'], 2), round(Cg[p][k]['t_sharpe'], 2)) for p in lv})
        print('  Sharpe delta su tutte le sedute:', {p: round(Cg[p]['delta_tutte']['sharpe'], 3) for p in lv},
              '| delta sulle sedute ev:', {p: round(Cg[p]['delta_sedute_ev']['sharpe'], 3) for p in lv},
              '| ev per soglia (escluse, Sharpe):', {k: (v['escluse'], round(v['sharpe'], 3)) for k, v in Cg['ev_soglie'].items()})
    print('effetto del take profit, t medie / t Sharpe:', {k: (round(v['t'], 2), round(v['t_sharpe'], 2)) for k, v in TP.items()})
    print(tot)
stampa()
