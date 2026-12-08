"""Esempio della scelta per valore atteso sotto la densità GJR-GARCH, per la sezione sulla combinazione a valore atteso
massimo (bt_ev.py): il put credit spread a 45 giorni dell'ultima seduta del campione in cui la regola EV ne apre uno.

La scelta è ricostruita con le funzioni di bt_ev.py (valore_atteso.py) e con la stessa densità (densita_garch.simula,
stessi numeri casuali: hmax è quello dell'insieme di orizzonti di bt_ev.py) e rappresentata come nel laboratorio di
analisi del progetto (OptionPricing6multiple(PutCreditSpread)Garch.py):
- a sinistra, in alto, payoff a scadenza dello spread scelto in dollari per contratto (moltiplicatore 100) con le
  metriche del laboratorio: valore atteso, ROI, max win, max loss, probabilità di max win; in basso, la densità GARCH
  del prezzo a scadenza che pesa il payoff;
- a destra, mappa del valore atteso di tutti i put credit spread candidati della seduta per classi di ROI e di
  probabilità di max win (N_CLASSI classi per asse, media aritmetica delle combinazioni di ogni cella), con lo spread
  scelto.
Differenze dal laboratorio, per coerenza con il backtest: prezzi di esecuzione bid-ask e commissioni invece dei prezzi
medi; densità GJR-GARCH a innovazioni t simulata, con media del prezzo a scadenza pari al forward (nessuna deriva);
media aritmetica nelle celle della mappa.
Metriche ai prezzi di esecuzione: credito = bid della put venduta - ask della put comprata - commissioni; max win =
credito; max loss = larghezza - credito; ROI = max win / max loss; probabilità di max win = P(S_T >= strike venduto);
valore atteso = E_GARCH[payoff] - costo di apertura, cioè l'EV di bt_ev.py, uguale alla somma di guadagno atteso (parte
positiva del payoff) e perdita attesa (parte negativa). Nella mappa compaiono gli spread con credito di esecuzione
positivo; lo spread scelto ha EV positivo e quindi credito positivo.
Controllo: lo spread a valore atteso massimo coincide con quello registrato in operazioni_ev.parquet.
Uso: python fig_esempio_ev.py <cartella out> <cartella src>
"""
import sys, json, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.ticker
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
sys.path.insert(0, sys.argv[2])
from densita_garch import simula, orizzonti, sedute
from valore_atteso import candidate, prezzi_simulati, attese_opzioni, spread

out = sys.argv[1]
FEEP = 0.01                       # commissione per gamba in punti indice (1 dollaro), come bt_ev.py
DMIN = 0.02                       # delta minimo delle candidate, come bt_ev.py
NSIM, SEED = 20000, 20261114      # come bt_ev.py e bt_garch.py
D = 45                            # scadenza obiettivo dell'esempio
MOLT = 100                        # moltiplicatore del contratto SPX
N_CLASSI = 20                     # classi per asse nella mappa, come nel laboratorio

u = pd.read_parquet(out + '/sottostante.parquet').close
g = pd.read_parquet(out + '/garch.parquet')
pp = pd.read_csv(out + '/garch_parametri.csv', parse_dates=['data']).set_index('data')
ud = u.index.values

# ---------------------------------------------------------------- seduta dell'esempio: ultimo put credit spread a 45 giorni della regola EV
ev_op = pd.read_parquet(out + '/operazioni_ev.parquet')
ex = ev_op[(ev_op.fam == 'PCS') & (ev_op.D == D)].sort_values('t').iloc[-1]
t, E = pd.Timestamp(ex.t), pd.Timestamp(ex.E)
cols = ['QUOTE_DATE', 'EXPIRE_DATE', 'STRIKE', 'F', 'UNDERLYING_LAST', 'C_BID', 'C_ASK', 'P_BID', 'P_ASK', 'P_DX', 'C_DX']
x = pd.read_parquet(out + f'/c2/{t.year}.parquet', columns=cols)
x = x[(x.QUOTE_DATE == t) & (x.EXPIRE_DATE == E)]
c = candidate(x, DMIN)

# ---------------------------------------------------------------- densità della seduta, con le traiettorie di bt_ev.py
want = {}                         # come in bt_ev.py: stesso insieme di orizzonti, quindi stesso hmax e stessi numeri casuali
for Dk in (7, 14, 30, 45):
    s = pd.read_parquet(out + f'/serie_{Dk}.parquet')
    for tk, Ek in zip(s.index, s.E):
        want.setdefault(Ek, []).append((tk, Dk))
hmax = max(max(v) for v in orizzonti(want, ud).values())
h = sedute(ud, t, E)
Q = simula(g, pp, {t: {h}}, lambda tt, hh, cum: prezzi_simulati(cum), NSIM, SEED, hmax=hmax)
xs, cs = Q[(t, h)]
attese_opzioni(c, xs, cs)
F, S = c['F'], c['S']; ST_sim = F * xs

# ---------------------------------------------------------------- tutti i put credit spread candidati e le metriche del laboratorio
I, J, ev, cr, w = spread(c['Kp'], c['bp'], c['ap'], c['fp'], 'P', FEEP)
k = int(np.argmax(ev))
KI, KJ = c['Kp'][I], c['Kp'][J]
assert KI[k] == ex.k_put and abs((KI[k] - KJ[k]) - ex.larghezza) < 1e-9 and abs(ev[k] - ex.ev) < 1e-9, 'scelta diversa da operazioni_ev.parquet'
cred = c['bp'][I] - c['ap'][J] - 2 * FEEP                          # credito di esecuzione, in punti
pmw = 1 - np.searchsorted(xs, KI / F, side='left') / len(xs)       # P(S_T >= strike venduto)
roi = 100 * cred / (w - cred)
ok = cred > 0
assert ok[k]
# payoff dello spread scelto su ogni traiettoria: guadagno e perdita attesi
pay = cred[k] - np.maximum(KI[k] - ST_sim, 0) + np.maximum(KJ[k] - ST_sim, 0)
guad, perd = float(np.mean(np.maximum(pay, 0))), float(np.mean(np.minimum(pay, 0)))
assert abs(guad + perd - ev[k]) < 1e-9
ST = float(u.values[np.searchsorted(ud, np.datetime64(E), side='right') - 1])
esito = cred[k] - max(KI[k] - ST, 0) + max(KJ[k] - ST, 0)
be = KI[k] - cred[k]

# ---------------------------------------------------------------- mappa: media del valore atteso per classi di ROI e probabilità
xr, yr = roi[ok], 100 * pmw[ok]; zr = MOLT * ev[ok]
xb = np.linspace(xr.min(), xr.max(), N_CLASSI + 1); yb = np.linspace(yr.min(), yr.max(), N_CLASSI + 1)
xi = np.clip(np.digitize(xr, xb) - 1, 0, N_CLASSI - 1); yi = np.clip(np.digitize(yr, yb) - 1, 0, N_CLASSI - 1)
somma = np.zeros((N_CLASSI, N_CLASSI)); n = np.zeros((N_CLASSI, N_CLASSI))
np.add.at(somma, (yi, xi), zr); np.add.at(n, (yi, xi), 1)
heat = np.where(n > 0, somma / np.where(n > 0, n, 1), np.nan)

R = dict(data=str(t.date()), scadenza=str(E.date()), giorni=int((E - t).days), sedute=h, S=S, F=F,
         candidate=int(ok.sum()), positive=int((ev[ok] > 0).sum()), k_put=float(KI[k]), k_ala=float(KJ[k]),
         delta_put=float(c['dp'][I[k]]), delta_ala=float(c['dp'][J[k]]), credito=float(MOLT * cred[k]),
         max_loss=float(MOLT * (w[k] - cred[k])), roi=float(roi[k]), prob_max_win=float(100 * pmw[k]),
         prob_profitto=float(100 * np.mean(pay > 0)), ev=float(MOLT * ev[k]), guadagno_atteso=float(MOLT * guad),
         perdita_attesa=float(MOLT * perd), breakeven=float(be), ST=ST, esito=float(MOLT * esito),
         corr_roi_prob=float(np.corrcoef(xr, yr)[0, 1]))
# dove si trova il valore atteso positivo: quota di spread con EV positivo nella metà superiore e inferiore della probabilità
alta = yr >= np.median(yr)
R.update(quota_pos_prob_alta=float(np.mean(zr[alta] > 0)), quota_pos_prob_bassa=float(np.mean(zr[~alta] > 0)),
         roi_medio_pos=float(np.mean(xr[zr > 0])), roi_medio_neg=float(np.mean(xr[zr <= 0])))
json.dump(R, open(out + '/esempio_ev.json', 'w'), indent=1)
print(json.dumps(R, indent=1))

# ---------------------------------------------------------------- figura
C = ['#2a78d6', '#eb6834', '#1baf7a']                    # colori delle altre figure
plt.rcParams.update({'font.size': 7.5, 'font.family': 'serif', 'axes.spines.top': False, 'axes.spines.right': False,
                     'legend.frameon': True, 'figure.dpi': 120})
diverg = LinearSegmentedColormap.from_list('ev', ['#b2182b', '#f4a582', '#f2f2ef', '#92c5a0', '#1a7a3c'])
L = {'it': dict(x='Prezzo a scadenza $S_T$', y='P&L a scadenza (\\$ per contratto)', d='Densità GARCH', roi='ROI (%)',
                pr='Probabilità di max win (%)', cb='Valore atteso (\\$ per contratto)', pay='Payoff a scadenza',
                mw='Max win', ml='Max loss', be='Breakeven', ks='Put venduta', kl='Put comprata', sp='Indice', sc='Spread scelto',
                ev='Valore atteso', pm='Prob. max win'),
     'en': dict(x='Price at expiry $S_T$', y='P&L at expiry (\\$ per contract)', d='GARCH density', roi='ROI (%)',
                pr='Max win probability (%)', cb='Expected value (\\$ per contract)', pay='Payoff at expiry',
                mw='Max win', ml='Max loss', be='Breakeven', ks='Short put', kl='Long put', sp='Index', sc='Chosen spread',
                ev='Expected value', pm='Max win prob.')}
sep = {'it': lambda v, d=0: f'{v:,.{d}f}'.replace(',', ' ').replace('.', ',').replace(' ', '.'), 'en': lambda v, d=0: f'{v:,.{d}f}'}
lo, hi = min(KJ[k], np.quantile(ST_sim, 0.002)) - 0.01 * F, max(S, F) * 1.10
for lang, Lb in L.items():
    fm = sep[lang]
    fig = plt.figure(figsize=(6.8, 3.4))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.05, 1], height_ratios=[2.6, 1], wspace=0.32, hspace=0.08)
    a1 = fig.add_subplot(gs[0, 0]); a2 = fig.add_subplot(gs[1, 0], sharex=a1); a3 = fig.add_subplot(gs[:, 1])
    xg = np.linspace(lo, hi, 600)
    a1.plot(xg, MOLT * (cred[k] - np.maximum(KI[k] - xg, 0) + np.maximum(KJ[k] - xg, 0)), color=C[0], lw=1.6, label=Lb['pay'])
    a1.axhline(0, color='#52514e', lw=0.6)
    a1.axhline(MOLT * cred[k], color='#1a7a3c', ls='--', lw=0.8, label=f"{Lb['mw']} = {fm(MOLT * cred[k])} \\$")
    a1.axhline(-MOLT * (w[k] - cred[k]), color='#b2182b', ls='--', lw=0.8, label=f"{Lb['ml']} = {fm(-MOLT * (w[k] - cred[k]))} \\$")
    for ax in (a1, a2):
        ax.axvline(be, color=C[1], ls=':', lw=1.0, label=f"{Lb['be']} = {fm(be, 1)}" if ax is a1 else None)
        ax.axvline(KI[k], color='#7a7a76', ls='--', lw=0.7, label=f"{Lb['ks']} = {fm(KI[k])}" if ax is a1 else None)
        ax.axvline(KJ[k], color='#7a7a76', ls=':', lw=0.7, label=f"{Lb['kl']} = {fm(KJ[k])}" if ax is a1 else None)
        ax.axvline(S, color='#6b3fa0', lw=1.0, label=f"{Lb['sp']} = {fm(S, 1)}" if ax is a1 else None)
    tit = '\n'.join([f"{Lb['ev']}: {fm(MOLT * ev[k])} \\$", f"ROI: {fm(roi[k], 2)}%", f"{Lb['mw']}: {fm(MOLT * cred[k])} \\$",
                     f"{Lb['ml']}: {fm(MOLT * (w[k] - cred[k]))} \\$", f"{Lb['pm']}: {fm(100 * pmw[k], 2)}%"])
    a1.legend(title=tit, title_fontsize=5.9, fontsize=5.7, loc='lower right', framealpha=0.95)
    a1.set_ylabel(Lb['y']); a1.tick_params(labelbottom=False); a1.grid(alpha=0.25)
    a1.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: fm(v)))
    dens, bordi = np.histogram(ST_sim, bins=160, range=(lo, hi), density=True)
    a2.fill_between(0.5 * (bordi[1:] + bordi[:-1]), dens, color=C[0], alpha=0.35, lw=0)
    a2.set_yticks([]); a2.set_ylabel(Lb['d'], fontsize=6.5); a2.set_xlabel(Lb['x']); a2.set_xlim(lo, hi)
    a2.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: fm(v)))
    a2.spines['left'].set_visible(False)
    im = a3.imshow(heat, origin='lower', aspect='auto', extent=[xb[0], xb[-1], yb[0], yb[-1]], cmap=diverg,
                   norm=TwoSlopeNorm(vmin=np.nanmin(heat), vcenter=0.0, vmax=np.nanmax(heat)) if np.nanmin(heat) < 0 < np.nanmax(heat) else None)
    a3.plot(roi[k], 100 * pmw[k], marker='*', ms=11, mfc='white', mec='black', mew=0.9, ls='none', label=Lb['sc'])
    a3.set_xlabel(Lb['roi']); a3.set_ylabel(Lb['pr']); a3.legend(fontsize=6.3, loc='upper right', framealpha=0.92)
    cb = fig.colorbar(im, ax=a3, fraction=0.05, pad=0.03); cb.set_label(Lb['cb'], fontsize=6.8); cb.ax.tick_params(labelsize=6.3)
    fig.savefig(f'{out}/fig/esempio_ev_{lang}.pdf', bbox_inches='tight'); plt.close(fig)
print('figure scritte')
