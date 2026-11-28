"""Figura della sezione sul take profit con le regole GARCH (bt_tp_garch.py): rendimento cumulato del ladder mensile ai
prezzi bid-ask, put credit spread a 45 giorni con take profit al 50%, una colonna per livello (delta 0,16, 0,20, 0,30 o
probabilità GARCH corrispondente); la regola EV, che non ha livello, compare in tutte e tre, senza e con il vincolo sul
margine minimo. Uso: python fig_tp_garch.py <cartella out>"""
import sys, json, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
out = sys.argv[1]
T = json.load(open(out + '/garch_tp.json'))
C = ['#2a78d6', '#eb6834', '#1baf7a']                     # stessi colori delle altre figure: delta, GARCH, EV
plt.rcParams.update({'font.size': 8, 'font.family': 'serif', 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True,
                     'grid.color': '#e4e4e0', 'grid.linewidth': 0.6, 'axes.axisbelow': True, 'legend.frameon': False, 'figure.dpi': 120})
soglia = f"{100 * T['totale']['marg_min']:.0f}%"
L = {'it': dict(y='Rendimento cumulato sul margine (%)', d='Regola delta', g='Regola GARCH', e='Regola EV', f=f'Regola EV, margine ≥ {soglia}', liv='Livello {}'),
     'en': dict(y='Cumulative return on margin (%)', d='Delta rule', g='GARCH rule', e='EV rule', f=f'EV rule, margin ≥ {soglia}', liv='Level {}')}
x = pd.PeriodIndex(T['mesi'], freq='M').to_timestamp(how='end')
S = T['serie']
for lang, Lb in L.items():
    fig, axs = plt.subplots(1, 3, figsize=(6.8, 2.6), sharey=True)
    for ax, p in zip(axs, ('0.16', '0.20', '0.30')):
        for k, col, ls, lab in ((f'tp50|delta|{p}', C[0], '-', Lb['d']), (f'tp50|garch|{p}', C[1], '-', Lb['g']), ('tp50|ev', C[2], '-', Lb['e']),
                                ('tp50|ev_filtrata', C[2], '--', Lb['f'])):
            ax.plot(x, 100 * np.cumsum(S[k]), color=col, ls=ls, lw=1.1, label=lab)
        ax.axhline(0, color='#52514e', lw=0.6)
        ax.set_title(Lb['liv'].format(p.replace('.', ',') if lang == 'it' else p), fontsize=8)
        ax.xaxis.set_major_locator(matplotlib.dates.YearLocator(4)); ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter('%Y'))
    axs[0].set_ylabel(Lb['y'], fontsize=7.5); axs[0].legend(fontsize=6.5, loc='upper left')
    plt.tight_layout(); plt.savefig(f'{out}/fig/garch_tp_{lang}.pdf'); plt.close()
print('figura scritta')
