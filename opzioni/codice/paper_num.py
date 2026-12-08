"""Numeri e tabelle per i documenti LaTeX, nelle due lingue."""
import json, numpy as np
def load(out):
    S = json.load(open(out + '/sito.json')); S['fvol'] = json.load(open(out + '/filtro_vol.json')); return S
def fmt(x, d, lang, sign=False):
    s = f'{x:+.{d}f}' if sign else f'{x:.{d}f}'
    s = s.replace('-', '$-$')
    return s.replace('.', '{,}') if lang == 'it' else s
def integer(n, lang):
    s = f'{int(n):,}'
    return s.replace(',', '.') if lang == 'it' else s
_F = {'SP': 'Short put', 'STRG': 'Short strangle', 'STRD': 'Short straddle ATM', 'PCS': 'Put credit spread', 'CCS': 'Call credit spread', 'IC': 'Iron condor',
      'IFLY': 'Iron butterfly', 'LP': 'Long put', 'DPS': 'Debit put spread', 'CAL': 'Long calendar ATM'}
FAM = {'it': _F, 'en': dict(_F, STRD='Short ATM straddle', CAL='Long ATM calendar')}
GEST_TXT = {'it': {'hold': 'a scadenza', 'tp50': 'take profit 50%', 'tp50sl200': 'take profit 50% e stop loss 200%'},
            'en': {'hold': 'held to expiry', 'tp50': '50% take profit', 'tp50sl200': '50% take profit and 200% stop loss'}}

def etichetta(key, lang, tex=False, nome=True):
    """Descrizione di una configurazione (famiglia, delta o ATM, wing, giorni, gestione) per tabelle, testo e figure.
    Il calendar vende la scadenza D e compra quella a circa 2D giorni."""
    fam, par, ala, D, gest = key.split('|'); p = float(par)
    d = r'$\Delta$' if tex else 'Δ'
    if fam in ('STRD', 'CAL'):
        ps = ''                                     # il nome della famiglia contiene già ATM
    elif fam == 'IFLY':
        ps = f'ATM/{d}{p:.2f}'
    else:
        ps = f'{d}{p:.2f}' + ('/0.05' if ala == 'd05' else (', wing 1%' if ala == 'w1' else ''))
    gg = 'gg' if lang == 'it' else 'd'
    dur = f'{D}/{2 * int(D)} {gg}' if fam == 'CAL' else f'{D} {gg}'
    s = ', '.join(x for x in (ps, dur, GEST_TXT[lang][gest]) if x)
    if tex:
        s = s.replace('%', r'\%')
    if lang == 'it':
        s = s.replace('0.', '0{,}' if tex else '0,')
    return (FAM[lang][fam] + ' ' + s) if nome else s
def numbers(S, lang):
    V = S['vrp']; T = S['test']; o = V['obiettivi']; K = {}
    f = lambda x, d=2, sign=False: fmt(x, d, lang, sign)
    for D in ('7', '14', '21', '30', '45', '60'):
        a = o[D]
        K[f'iv{D}'] = f(a['iv_atm_media'] * 100); K[f'mf{D}'] = f(a['mfvol_media'] * 100); K[f'rv{D}'] = f(a['rvol_media'] * 100)
        K[f'vrp{D}'] = f(a['vrp_vol']['media'] * 100, 2, True); K[f'vrpt{D}'] = f(a['vrp_vol']['t_hac']); K[f'vrpmed{D}'] = f(a['vrp_vol']['mediana'] * 100, 2, True)
        K[f'vrppos{D}'] = f(a['vrp_vol']['quota_positiva'] * 100, 1); K[f'vrpsk{D}'] = f(a['vrp_vol']['asimmetria'], 1); K[f'vrpmin{D}'] = f(a['vrp_vol']['minimo'] * 100, 1)
        K[f'mfvrp{D}'] = f(a['vrp_mfvol']['media'] * 100, 2, True); K[f'mfvrpt{D}'] = f(a['vrp_mfvol']['t_hac']); K[f'mfpos{D}'] = f(a['vrp_mfvol']['quota_positiva'] * 100, 1)
        K[f'var{D}'] = f(a['vrp_var']['media'] * 1e4, 0, True); K[f'vart{D}'] = f(a['vrp_var']['t_hac'])
        K[f'mza{D}'] = f(a['mz_atm']['a'] * 100, 2); K[f'mzb{D}'] = f(a['mz_atm']['b'], 3); K[f'mzse{D}'] = f(a['mz_atm']['es_b'], 3); K[f'mzr{D}'] = f(a['mz_atm']['r2'], 2)
        K[f'mzp{D}'] = f(a['mz_atm']['p_wald'], 3); K[f'mzbmf{D}'] = f(a['mz_mf']['b'], 3); K[f'n{D}'] = integer(a['giorni'], lang); K[f'nn{D}'] = integer(a['non_sovrapposto']['n'], lang)
        K[f'nnt{D}'] = f(a['non_sovrapposto']['vrp_vol']['t_hac'])
    a = o['30']
    for k, nm in (('2010-2014', 'pa'), ('2015-2019', 'pb'), ('2020-2023', 'pc')):
        K[nm] = f(a['per_periodo'][k]['media'] * 100, 2, True); K[nm + 't'] = f(a['per_periodo'][k]['t_hac'])
    pr = a['previsioni']['modelli']
    for k, nm in (('IV ATM', 'fiv'), ('Model-free', 'fmf'), ('GJR-GARCH-t', 'fga'), ('HV21', 'fhv')):
        K[nm + 'rmse'] = f(pr[k]['rmse'] * 100); K[nm + 'ql'] = f(pr[k]['qlike'], 3); K[nm + 'bias'] = f(pr[k]['errore_medio'] * 100, 2, True); K[nm + 'corr'] = f(pr[k]['corr'], 2)
    K['fn'] = integer(a['previsioni']['n'], lang)
    e = a['encompassing']
    for i, nm in enumerate(('ec', 'eiv', 'ega', 'ehv')):
        K[nm] = f(e['coef'][i], 2, True); K[nm + 't'] = f(e['t'][i])
    K['er2'] = f(e['r2'], 2)
    for q in a['segnale_gap']:
        K[f"gq{q['quintile']}"] = f(q['vrp_vol'] * 100, 2, True); K[f"gg{q['quintile']}"] = f(q['gap_medio'] * 100, 1, True)
    K['gapb'] = f(a['segnale_gap_reg']['b'], 2); K['gapt'] = f(a['segnale_gap_reg']['t_b']); K['gapr2'] = f(a['segnale_gap_reg']['r2'] * 100, 1)
    K['rr25'] = f(a['skew']['rr25'] * 100); K['p10atm'] = f(a['skew']['p10_meno_atm'] * 100)
    K['sedute'] = integer(V['meta']['sedute'], lang); K['coppie'] = integer(V['meta']['coppie'], lang)
    K['ncfg'] = str(T['n_config']); K['shmid'] = f(T['sharpe_mediano_mid'], 2, True); K['shba'] = f(T['sharpe_mediano_ba'], 2, True)
    K['posmid'] = f(T['quota_sharpe_pos_mid'] * 100, 0); K['posba'] = f(T['quota_sharpe_pos_ba'] * 100, 0)
    K['amid'] = f(T['quota_talfa2_mid'] * 100, 1); K['aba'] = f(T['quota_talfa2_ba'] * 100, 1); K['aneg'] = f(T['quota_talfa_neg2_ba'] * 100, 1)
    K['best'] = f(T['sharpe_migliore']); K['sr0'] = f(T['sharpe_atteso_massimo_sotto_h0']); K['dsr'] = f(T['dsr'], 3)
    K['rho'] = f(T['corr_meta']); K['toph1'] = f(T['top20_h1_media_h1']); K['toph2'] = f(T['top20_h1_media_h2']); K['medh2'] = f(T['mediana_h2'], 2, True)
    R = S['riferimento']; K['spxsh'] = f(R['sharpe']); K['spxann'] = f(R['media_annua'] * 100, 1); K['spxdd'] = f(R['max_dd'] * 100, 0)
    by = {c['key']: c for c in S['config']}
    K['ntrade'] = integer(sum(c['n'] for c in S['config']), lang)
    for nm, key in (('sp', 'SP|0.16|-|45|hold'), ('pcs', 'PCS|0.20|d05|30|hold'), ('pcsw', 'PCS|0.20|w1|30|hold'), ('ic', 'IC|0.16|d05|30|hold'), ('strd', 'STRD|0.50|-|30|hold'), ('ccs', 'CCS|0.16|d05|30|hold')):
        c = by[key]
        K[nm + 'win'] = f(c['t1']['vincenti'] * 100, 0); K[nm + 'usd'] = integer(round(c['t1']['media_usd']), lang).replace('-', '$-$'); K[nm + 'worst'] = integer(round(-c['t1']['peggiore_usd']), lang)
        K[nm + 'sh0'] = f(c['p0']['sharpe'], 2, True); K[nm + 'sh1'] = f(c['p1']['sharpe'], 2, True); K[nm + 'alfa'] = f(c['capm1']['alfa_annuo'] * 100, 1, True); K[nm + 'ta'] = f(c['capm1']['t_alfa'], 2, True)
        K[nm + 'beta'] = f(c['capm1']['beta']); K[nm + 'dd'] = f(c['p1']['max_dd'] * 100, 0); K[nm + 'sc'] = f(c['spread_su_credito'] * 100, 0)
        K[nm + 'fg'] = f(c['filtri'].get('gap>0', {}).get('sharpe', float('nan')), 2, True); K[nm + 'fn'] = f(c['filtri']['nessuno']['sharpe'], 2, True)
    ins = {(i['D'], i['delta']): i for i in S['assicurazione']}
    for D in (7, 14, 30, 45):
        for dl in (0.10, 0.30):
            K[f'ins{D}_{int(dl * 100)}'] = f(ins[(D, dl)]['rapporto'], 2)
    cr = [c for c in S['config'] if c['fam'] not in ('LP', 'DPS', 'CAL')]
    fn = np.array([c['filtri']['nessuno']['sharpe'] for c in cr]); fg = np.array([c['filtri'].get('gap>0', {}).get('sharpe', np.nan) for c in cr])
    K['filtq'] = f(np.nanmean(fg > fn) * 100, 0); K['filtn'] = f(np.median(fn), 2, True); K['filtg'] = f(np.nanmedian(fg), 2, True)
    for g in ('hold', 'tp50', 'tp50sl200'):
        x = [c for c in cr if c['gest'] == g]
        K['g0' + g] = f(np.median([c['p0']['sharpe'] for c in x]), 2, True); K['g1' + g] = f(np.median([c['p1']['sharpe'] for c in x]), 2, True)
    W = S['fvol']; fl = W['filtri']
    for nm, k in (('f20', 'hv21<=20'), ('f25', 'hv21<=25'), ('f30', 'hv21<=30'), ('f90', 'hv21<=p90'), ('fhi', 'solo_hv21>25')):
        K[nm + 'sh'] = f(fl[k]['sharpe_mediano'], 2, True); K[nm + 'q'] = f(fl[k]['quota_operazioni'] * 100, 0); K[nm + 'better'] = f(fl[k]['quota_sharpe_migliore'] * 100, 0); K[nm + 'dd'] = f(fl[k]['quota_dd_minore'] * 100, 0)
    K['f0sh'] = f(fl['nessuno']['sharpe_mediano'], 2, True)
    sp = W['selezione']['SP|0.16|-|45|hold']
    K['fsp0'] = f(sp['nessuno']['sharpe'], 2, True); K['fsp25'] = f(sp['hv21<=25']['sharpe'], 2, True); K['fsphi'] = f(sp['solo_hv21>25']['sharpe'], 2, True)
    K['fspw0'] = f(-sp['nessuno']['peggiore'] * 100, 1); K['fspw25'] = f(-sp['hv21<=25']['peggiore'] * 100, 1)
    K['fsprho0'] = f(sp['nessuno']['rho'] * 100, 1); K['fsprhohi'] = f(sp['solo_hv21>25']['rho'] * 100, 1)
    ic = W['selezione']['IC|0.16|d05|30|hold']; K['fic0'] = f(ic['nessuno']['sharpe'], 2, True); K['fic25'] = f(ic['hv21<=25']['sharpe'], 2, True)
    ds = W['distanza_strike']
    for i, nm in enumerate(('dlo', 'dmi', 'dhi')):
        K[nm] = f(ds['terzili'][i]['dist'] * 100, 1); K[nm + 'iv'] = f(ds['terzili'][i]['iv'] * 100, 1)
    K['dcorr'] = f(ds['corr'], 2)
    K.update(numeri_code(S, lang)); K.update(numeri_migliori(S, lang))
    hb = W['vrp_per_hv']; K['hvlo'] = f(hb[0]['vrp_atm'] * 100, 2, True); K['hvhi'] = f(hb[-1]['vrp_atm'] * 100, 2, True); K['hvmid'] = f(hb[4]['vrp_atm'] * 100, 2, True)
    return K
def tab_fvol(S, lang):
    f = lambda x, d=2, s=False: fmt(x, d, lang, s)
    lab = {'it': {'nessuno': 'Nessun filtro', 'hv21<=20': r'HV21 $\le$ 20\%', 'hv21<=25': r'HV21 $\le$ 25\%', 'hv21<=30': r'HV21 $\le$ 30\%', 'hv21<=p90': r'HV21 $\le$ 90° percentile', 'hv10<=25': r'HV10 $\le$ 25\%', 'solo_hv21>25': r'Solo HV21 $>$ 25\%'},
           'en': {'nessuno': 'No filter', 'hv21<=20': r'HV21 $\le$ 20\%', 'hv21<=25': r'HV21 $\le$ 25\%', 'hv21<=30': r'HV21 $\le$ 30\%', 'hv21<=p90': r'HV21 $\le$ 90th percentile', 'hv10<=25': r'HV10 $\le$ 25\%', 'solo_hv21>25': r'Only HV21 $>$ 25\%'}}[lang]
    rows = []
    for k, v in S['fvol']['filtri'].items():
        g = lambda n, d=0: f(v[n] * 100, d) if n in v else '--'
        rows.append(' & '.join([lab[k], f(v['quota_operazioni'] * 100, 0), f(v['sharpe_mediano'], 2, True), g('quota_sharpe_migliore'), f(v['dd_mediano'] * 100, 0), g('quota_dd_minore'), f(v['peggiore_mediano'] * 100, 0)]) + r' \\')
    return '\n'.join(rows)
def tab_hv(S, lang):
    f = lambda x, d=2, s=False: fmt(x, d, lang, s)
    names = [r'$\le$ 10', '10--15', '15--20', '20--25', '25--30', r'$>$ 30']
    return '\n'.join(' & '.join([names[i], integer(b['n'], lang), f(b['iv'] * 100), f(b['rv'] * 100), f(b['vrp_atm'] * 100, 2, True), f(b['t']), f(b['vrp_mf'] * 100, 2, True), f(b['quota_pos'] * 100, 0), f(b['p5'] * 100, 1), f(b['minimo'] * 100, 0)]) + r' \\'
                     for i, b in enumerate(S['fvol']['vrp_per_hv']))
def tab_orizzonti(S, lang):
    o = S['vrp']['obiettivi']; f = lambda x, d=2, s=False: fmt(x, d, lang, s)
    rows = []
    for D in ('7', '14', '21', '30', '45', '60'):
        a = o[D]
        rows.append(' & '.join([D, integer(a['giorni'], lang), f(a['iv_atm_media'] * 100), f(a['mfvol_media'] * 100), f(a['rvol_media'] * 100),
                                f(a['vrp_vol']['media'] * 100, 2, True), f(a['vrp_vol']['t_hac']), f(a['vrp_vol']['quota_positiva'] * 100, 0),
                                f(a['vrp_mfvol']['media'] * 100, 2, True), f(a['vrp_mfvol']['t_hac']), f(a['vrp_vol']['asimmetria'], 1), f(a['vrp_vol']['minimo'] * 100, 0)]) + r' \\')
    return '\n'.join(rows)
def tab_mz(S, lang):
    o = S['vrp']['obiettivi']; f = lambda x, d=2, s=False: fmt(x, d, lang, s)
    rows = []
    for D in ('7', '14', '21', '30', '45', '60'):
        a = o[D]; m = a['mz_atm']; g = a['mz_mf']
        rows.append(' & '.join([D, f(m['a'] * 100, 2, True), f(m['b'], 3), f(m['es_b'], 3), f(m['r2'], 2), f(m['p_wald'], 3), f(g['b'], 3), f(g['p_wald'], 3)]) + r' \\')
    return '\n'.join(rows)
def tab_anni(S, lang):
    f = lambda x, d=2, s=False: fmt(x, d, lang, s)
    return '\n'.join(' & '.join([str(a['anno']), str(a['n']), f(a['iv'] * 100), f(a['rv'] * 100), f(a['vrp_vol'] * 100, 2, True), f(a['quota_positiva'] * 100, 0), f(a['minimo'] * 100, 1)]) + r' \\'
                     for a in S['vrp']['obiettivi']['30']['per_anno'])
def tab_famiglie(S, lang):
    f = lambda x, d=2, s=False: fmt(x, d, lang, s)
    rows = []
    order = [('SP', '-'), ('STRG', '-'), ('PCS', 'd05'), ('PCS', 'w1'), ('STRD', '-'), ('IC', 'd05'), ('IC', 'w1'), ('IFLY', '-'), ('CCS', 'd05'), ('CCS', 'w1'), ('CAL', '-'), ('DPS', '-'), ('LP', '-')]
    wl = {'it': {'d05': r', wing $\Delta$ 0{,}05', 'w1': r', wing 1\% dello spot', '-': ''}, 'en': {'d05': r', $\Delta$ 0.05 wing', 'w1': r', 1\% of spot wing', '-': ''}}[lang]
    for fam, ala in order:
        x = [c for c in S['config'] if c['fam'] == fam and c['ala'] == ala and c['gest'] == 'hold']
        med = lambda g: float(np.median([g(c) for c in x]))
        rows.append(' & '.join([FAM[lang][fam] + wl[ala], str(len(x)), f(med(lambda c: c['p0']['sharpe']), 2, True), f(med(lambda c: c['p1']['sharpe']), 2, True),
                                f(med(lambda c: c['capm1']['beta']), 2, True), f(med(lambda c: c['capm0']['t_alfa']), 2, True), f(med(lambda c: c['capm1']['t_alfa']), 2, True),
                                f(med(lambda c: c['spread_su_credito']) * 100, 0), f(med(lambda c: c['t1']['vincenti']) * 100, 0)]) + r' \\')
    return '\n'.join(rows)
# configurazioni rappresentative: tabella di selezione e tabella delle code
SEL_RAPPR = [('SP|0.10|-|7|hold', r'$\Delta$0.10, 7'), ('SP|0.16|-|45|hold', r'$\Delta$0.16, 45'), ('STRG|0.16|-|30|hold', r'$\Delta$0.16, 30'), ('PCS|0.20|d05|30|hold', r'$\Delta$0.20/0.05, 30'),
             ('PCS|0.20|w1|30|hold', r'$\Delta$0.20, 1\%, 30'), ('PCS|0.20|d05|30|tp50', r'$\Delta$0.20/0.05, 30, TP50'), ('PCS|0.20|d05|30|tp50sl200', r'$\Delta$0.20/0.05, 30, TP50/SL200'),
             ('STRD|0.50|-|30|hold', 'ATM, 30'), ('IC|0.16|d05|30|hold', r'$\Delta$0.16/0.05, 30'), ('IC|0.16|w1|30|hold', r'$\Delta$0.16, 1\%, 30'), ('IFLY|0.10|-|30|hold', r'ATM/$\Delta$0.10, 30'),
             ('CCS|0.16|d05|30|hold', r'$\Delta$0.16/0.05, 30'), ('CAL|0.50|-|30|hold', 'ATM, 30/60'), ('LP|0.10|-|30|hold', r'$\Delta$0.10, 30')]
def tab_selezione(S, lang):
    f = lambda x, d=2, s=False: fmt(x, d, lang, s)
    by = {c['key']: c for c in S['config']}
    gg = 'gg' if lang == 'it' else 'd'
    rows = []
    for key, lab in SEL_RAPPR:
        c = by[key]
        if lang == 'it': lab = lab.replace('0.', '0{,}')
        rows.append(' & '.join([FAM[lang][c['fam']], lab + ' ' + gg, f(c['t1']['vincenti'] * 100, 0), integer(round(c['t1']['media_usd']), lang).replace('-', '$-$'), integer(round(c['t1']['peggiore_usd']), lang).replace('-', '$-$'),
                                f(c['p0']['sharpe'], 2, True), f(c['p1']['sharpe'], 2, True), f(c['p1']['max_dd'] * 100, 0), f(c['capm1']['beta'], 2, True), f(c['capm1']['alfa_annuo'] * 100, 1, True), f(c['capm1']['t_alfa'], 2, True)]) + r' \\')
    return '\n'.join(rows)
def tab_ins(S, lang):
    f = lambda x, d=2, s=False: fmt(x, d, lang, s)
    ins = {(i['D'], i['delta']): i for i in S['assicurazione']}
    return '\n'.join(' & '.join([str(D)] + [f(ins[(D, dl)]['rapporto']) for dl in (0.10, 0.16, 0.20, 0.30)] + [f(ins[(D, dl)]['quota_itm'] * 100, 1) for dl in (0.10, 0.30)]) + r' \\' for D in (7, 14, 30, 45))
def tab_filtri(S, lang):
    f = lambda x, d=2, s=False: fmt(x, d, lang, s)
    cr = [c for c in S['config'] if c['fam'] not in ('LP', 'DPS', 'CAL')]
    rows = []
    for fam in ('SP', 'STRG', 'PCS', 'STRD', 'IC', 'IFLY', 'CCS'):
        x = [c for c in cr if c['fam'] == fam]
        med = lambda k: float(np.nanmedian([c['filtri'].get(k, {}).get('sharpe', np.nan) for c in x]))
        rows.append(' & '.join([FAM[lang][fam], str(len(x)), f(med('nessuno'), 2, True), f(med('gap>0'), 2, True), f(med('gap<=0'), 2, True), f(med('iv_alta'), 2, True), f(med('iv_bassa'), 2, True)]) + r' \\')
    return '\n'.join(rows)

def numeri_code(S, lang):
    """Numeri del testo sulla distribuzione dei rendimenti (sezione sulle code)."""
    f = lambda x, d=2, sign=False: fmt(x, d, lang, sign)
    Z = S['code']; C = Z['config']; I = Z['indice']; T = Z['totale']
    sp, pcs, pcsl, icw, lp, cal = (C[k] for k in ('SP|0.16|-|45|hold', 'PCS|0.20|d05|30|hold', 'PCS|0.20|d05|30|tp50sl200', 'IC|0.16|w1|30|hold', 'LP|0.10|-|30|hold', 'CAL|0.50|-|30|hold'))
    return dict(csp_sk=f(sp['op']['asimmetria'], 1), csp_ku=f(sp['op']['curtosi_ecc'], 0), csp_r3=f(sp['op']['rapp_3s_sx'], 1), csp_es=f(sp['op']['rapp_es1'], 1),
                csp_msk=f(sp['mese']['asimmetria'], 1), csp_mku=f(sp['mese']['curtosi_ecc'], 0),
                ci45_sk=f(I['D45']['asimmetria'], 1), ci45_ku=f(I['D45']['curtosi_ecc'], 1), ci30_es=f(I['D30']['rapp_es1'], 1),
                cim_sk=f(I['mensile']['asimmetria'], 2), cim_ku=f(I['mensile']['curtosi_ecc'], 2), cim_jbp=f(I['mensile']['jb_p'], 2),
                cq_asneg=f(T['quota_asim_op_negativa'] * 100, 0), cq_jb=f(T['quota_jb_1'] * 100, 0), cq_kuspx=f(T['quota_curt_mese_sopra_spx'] * 100, 0),
                chill30=f(I['D30']['hill_sx'], 1), chillmin=f(I['D30']['hill_min'], 1), chillmax=f(I['D30']['hill_max'], 1),
                cpcs_ku=f(pcs['op']['curtosi_ecc'], 1), cpcs_r3=f(pcs['op']['rapp_3s_sx'], 1), cpcsl_ku=f(pcsl['op']['curtosi_ecc'], 1),
                cicw_p90=f(icw['perdita_90']['osservata'] * 100, 1), cicw_p90n=f(icw['perdita_90']['normale'] * 100, 1), cicw_ku=f(icw['op']['curtosi_ecc'], 2),
                clp_sk=f(lp['op']['asimmetria'], 1), clp_ku=f(lp['op']['curtosi_ecc'], 0), ccal_jb=f(cal['mese']['jb_p'], 2))

def tab_code(S, lang):
    """Tabella della distribuzione dei rendimenti: configurazioni rappresentative e indice."""
    f = lambda x, d=2, s=False: fmt(x, d, lang, s)
    Z = S['code']; C = Z['config']; I = Z['indice']
    gg = 'gg' if lang == 'it' else 'd'
    pj = lambda p: '$<$' + f(0.001, 3) if p < 0.001 else f(p, 3)
    rows = []
    for key, lab in SEL_RAPPR:
        o = C[key]; fam = key.split('|')[0]
        if lang == 'it': lab = lab.replace('0.', '0{,}')
        rows.append(' & '.join([FAM[lang][fam], lab + ' ' + gg, f(o['op']['asimmetria'], 2), f(o['op']['curtosi_ecc'], 1), f(o['op']['rapp_3s_sx'], 1), f(o['op']['rapp_es1'], 2),
                                f(o['op']['minimo'] * 100, 0), f(o['mese']['asimmetria'], 2), f(o['mese']['curtosi_ecc'], 1), pj(o['mese']['jb_p'])]) + r' \\')
    i30, im = I['D30'], I['mensile']
    rows.append(r'\midrule')
    rows.append(' & '.join([r'S\&P 500', '30 ' + gg, f(i30['asimmetria'], 2), f(i30['curtosi_ecc'], 1), f(i30['rapp_3s_sx'], 1), f(i30['rapp_es1'], 2), f(i30['minimo'] * 100, 0),
                            f(im['asimmetria'], 2), f(im['curtosi_ecc'], 1), pj(im['jb_p'])]) + r' \\')
    return '\n'.join(rows)

ORD_FAM = ['SP', 'STRG', 'STRD', 'PCS', 'IC', 'IFLY', 'CCS', 'CAL', 'DPS', 'LP']

def numeri_migliori(S, lang):
    """Numeri del testo sulle configurazioni a miglior rendimento cumulato (put credit spread, iron condor, short put, long put)."""
    f = lambda x, d=2, sign=False: fmt(x, d, lang, sign)
    MG = S['code']['migliori']; by = {c['key']: c for c in S['config']}; Z = S['code']['config']; K = {}
    for fam, p in (('PCS', 'mpcs'), ('IC', 'mic'), ('SP', 'msp'), ('LP', 'mlp')):
        k = MG[fam]['key']; c = by[k]; o = Z[k]
        K.update({p + '_cfg': etichetta(k, lang, tex=True, nome=False), p + '_tot': f(MG[fam]['totale'] * 100, 0, True), p + '_ann': f(c['p1']['media_annua'] * 100, 1, True),
                  p + '_sh': f(c['p1']['sharpe'], 2, True), p + '_dd': f(c['p1']['max_dd'] * 100, 0), p + '_wm': f(c['p1']['mese_peggiore'] * 100, 0, True),
                  p + '_sk': f(o['op']['asimmetria'], 1, True), p + '_ku': f(o['op']['curtosi_ecc'], 0), p + '_min': f(o['op']['minimo'] * 100, 0, True),
                  p + '_max': f(o['op']['massimo'] * 100, 0, True), p + '_vinc': f(c['t1']['vincenti'] * 100, 0)})
    return K

def tab_migliori(S, lang):
    """Configurazione a miglior rendimento cumulato (ladder, prezzi bid-ask) per ogni famiglia."""
    f = lambda x, d=2, s=False: fmt(x, d, lang, s)
    MG = S['code']['migliori']; by = {c['key']: c for c in S['config']}; Z = S['code']['config']
    rows = []
    for fam in ORD_FAM:
        k = MG[fam]['key']; c = by[k]; o = Z[k]
        rows.append(' & '.join([FAM[lang][fam], etichetta(k, lang, tex=True, nome=False), f(MG[fam]['totale'] * 100, 0, True), f(c['p1']['media_annua'] * 100, 1, True),
                                f(c['p1']['sharpe'], 2, True), f(c['p1']['max_dd'] * 100, 0), f(c['p1']['mese_peggiore'] * 100, 0, True), f(c['t1']['vincenti'] * 100, 0),
                                f(o['op']['asimmetria'], 2, True), f(o['op']['curtosi_ecc'], 1), f(o['mese']['asimmetria'], 2, True), f(o['mese']['curtosi_ecc'], 1)]) + r' \\')
    return '\n'.join(rows)

# ---------------------------------------------------------------- strike scelti dalla densità GARCH (bt_garch.py)
FAM_GS = {'SP': 'Short put', 'SC': 'Short call', 'PCS': 'Put credit spread', 'IC': 'Iron condor', 'LP': 'Long put', 'LC': 'Long call'}
RAPPR_GS = ['SP|0.16|45', 'SC|0.16|30', 'PCS|0.20|30', 'IC|0.16|30', 'LP|0.10|30', 'LC|0.16|30']

def carica_gs(out):
    return json.load(open(out + '/garch_strike.json'))

def numeri_gs(G, lang):
    """Numeri del testo della sezione sugli strike scelti dalla densità GARCH."""
    f = lambda x, d=2, sign=False: fmt(x, d, lang, sign)
    C = G['config']; F = G['famiglie']; cal = G['calibrazione']; T = G['totale']; K = {}
    K.update(gs_n=str(T['n']), gs_op=integer(T['operazioni'], lang), gs_best=f(T['quota_garch_migliore'] * 100, 0), gs_sig=f(T['quota_diff_signif'] * 100, 0),
             gs_ctrl=integer(G['controllo']['confrontate'], lang),
             gs_p16_itm_d=f(cal['SP|0.16']['delta'] * 100, 1), gs_p16_itm_g=f(cal['SP|0.16']['garch'] * 100, 1), gs_p16_dm=f(cal['SP|0.16']['delta_mercato_garch'], 2),
             gs_c16_itm_d=f(cal['SC|0.16']['delta'] * 100, 1), gs_c16_itm_g=f(cal['SC|0.16']['garch'] * 100, 1), gs_c16_dm=f(cal['SC|0.16']['delta_mercato_garch'], 2))
    for fam in FAM_GS:
        x = F[fam]; p = 'gs_' + fam.lower()
        K.update({p + '_sd': f(x['sharpe_delta'], 2, True), p + '_sg': f(x['sharpe_garch'], 2, True), p + '_q': f(x['quota_garch_migliore'] * 100, 0),
                  p + '_dd': f(x['quota_dd_minore'] * 100, 0)})
    sp, pcs = C['SP|0.16|45'], C['PCS|0.20|30']
    K.update(gs_sp_dist_d=f(sp['delta']['dist_put'] * 100, 1), gs_sp_dist_g=f(sp['garch']['dist_put'] * 100, 1), gs_sp_ann_d=f(sp['delta']['media_annua'] * 100, 1),
             gs_sp_ann_g=f(sp['garch']['media_annua'] * 100, 1), gs_sp_shd=f(sp['delta']['sharpe'], 2), gs_sp_shg=f(sp['garch']['sharpe'], 2),
             gs_sp_ddd=f(sp['delta']['max_dd'] * 100, 0), gs_sp_ddg=f(sp['garch']['max_dd'] * 100, 0), gs_sp_t=f(sp['diff']['t'], 1),
             gs_pcs_shd=f(pcs['delta']['sharpe'], 2), gs_pcs_shg=f(pcs['garch']['sharpe'], 2), gs_pcs_ddd=f(pcs['delta']['max_dd'] * 100, 0),
             gs_pcs_ddg=f(pcs['garch']['max_dd'] * 100, 0), gs_pcs_cm_d=f(pcs['delta']['credito_su_margine'] * 100, 1), gs_pcs_cm_g=f(pcs['garch']['credito_su_margine'] * 100, 1))
    return K

def tab_gs_fam(G, lang):
    """Mediane per famiglia: Sharpe con le due regole, quota di configurazioni in cui la regola GARCH è migliore."""
    f = lambda x, d=2, s=False: fmt(x, d, lang, s)
    rows = []
    for fam, nome in FAM_GS.items():
        x = G['famiglie'][fam]
        rows.append(' & '.join([nome, str(int(x['n'])), f(x['sharpe_mid_delta'], 2, True), f(x['sharpe_mid_garch'], 2, True), f(x['sharpe_delta'], 2, True), f(x['sharpe_garch'], 2, True),
                                f(x['quota_garch_migliore'] * 100, 0), f(x['quota_dd_minore'] * 100, 0), f(x['quota_diff_signif'] * 100, 0)]) + r' \\')
    return '\n'.join(rows)

def tab_gs_cfg(G, lang):
    """Configurazioni rappresentative: due righe per configurazione (regola delta e regola GARCH) sulle stesse sedute."""
    f = lambda x, d=2, s=False: fmt(x, d, lang, s)
    gg = 'gg' if lang == 'it' else 'd'
    rows = []
    for key in RAPPR_GS:
        fam, par, D = key.split('|'); o = C = G['config'][key]
        lab = f'{float(par):.2f}, {D} {gg}'
        if lang == 'it': lab = lab.replace('0.', '0{,}')
        for regola, nome in (('delta', 'delta'), ('garch', 'GARCH')):
            x = o[regola]; put = fam in ('SP', 'PCS', 'IC', 'LP')
            dist = x['dist_put'] if put else x['dist_call']; dm = x['delta_put'] if put else x['delta_call']
            rows.append(' & '.join([FAM_GS[fam] if regola == 'delta' else '', lab if regola == 'delta' else '', nome, f(dist * 100, 1), f(dm, 2), f(x['itm'] * 100, 1),
                                    f(x['vincenti'] * 100, 0), f(x['media_annua'] * 100, 1, True), f(x['sharpe'], 2, True), f(x['max_dd'] * 100, 0), f(x['mese_peggiore'] * 100, 0, True),
                                    f(o['diff']['t'], 1, True) if regola == 'garch' else '']) + r' \\')
    return '\n'.join(rows)

# ---------------------------------------------------------------- combinazione scelta per massimo valore atteso (bt_ev.py)
def carica_ev(out):
    return json.load(open(out + '/garch_ev.json'))

def numeri_ev(G, lang):
    """Numeri del testo della sezione sulla combinazione a valore atteso massimo. Le affermazioni qualitative del testo
    (ordinamenti, segni, significatività) sono verificate qui: se i dati cambiano, la compilazione si ferma."""
    f = lambda x, d=2, sign=False: fmt(x, d, lang, sign)
    F = G['famiglie']; C = G['config']; T = G['totale']; cal = G['calibrazione']; rp = T['rapporto_pcs']
    sc = (7, 14, 30, 45)
    t = {fam: [C[f'{fam}|{D}']['diff_t'] for D in sc] for fam in FAM_GS}
    assert F['PCS']['sopra_max_delta'] == 4 and F['SP']['sharpe_ev_med'] > F['SP']['sharpe_delta_med']
    assert all(abs(v) < 1.96 for v in t['SP'] + t['PCS']) and all(v < -1.96 for v in t['SC'])
    assert F['SC']['sharpe_ev_med'] < F['SC']['sharpe_delta_med'] and F['LP']['sharpe_ev_med'] > F['LP']['sharpe_delta_med']
    assert C['LP|30']['delta_rif_stesse_sedute']['sharpe'] < C['LP|30']['delta_rif']['sharpe']
    assert np.all(np.diff(cal['SC']['rho']) < 0) and np.argmin(cal['LP']['rho']) == 4 and np.all(np.diff(cal['LC']['rho']) > 0)
    assert T['diff_signif_pos'] == sum(v > 1.96 for v in t['LP'])
    K = dict(ev_op=integer(T['operazioni'], lang), ev_n=str(T['n_config']), ev_excl=str(T['escluse']['ic_margine_non_positivo']),
             ev_rp_med=f(rp['mediana'] * 100, 1), ev_rp_1=f(rp['quota_sopra_1'] * 100, 2), ev_rp_max=f(rp['massimo'], 0),
             ev_sopra_med=str(T['sopra_mediana_delta']), ev_sopra_max=str(T['sopra_max_delta']), ev_sig=str(T['diff_signif']), ev_sigpos=str(T['diff_signif_pos']),
             ev_sp_d=f(F['SP']['delta_put'], 2), ev_sp_q=f(F['SP']['quota'] * 100, 0), ev_pcs_d=f(F['PCS']['delta_put'], 2), ev_pcs_wd=f(F['PCS']['delta_wing'], 2),
             ev_pcs_wlon=f(F['PCS']['wing_lontana'] * 100, 0), ev_pcs_lmin=f(min(C[f'PCS|{D}']['larghezza_pct'] for D in sc), 1),
             ev_pcs_lmax=f(max(C[f'PCS|{D}']['larghezza_pct'] for D in sc), 1), ev_sc_d=f(F['SC']['delta_call'], 2), ev_sc_vic=f(F['SC']['vicina_forward'] * 100, 0),
             ev_ic_dc=f(F['IC']['delta_call'], 2), ev_lp_d=f(F['LP']['delta_put'], 2), ev_lp_q=f(F['LP']['quota'] * 100, 0), ev_lc_d=f(F['LC']['delta_call'], 2),
             ev_lp_ss=f(C['LP|30']['delta_rif_stesse_sedute']['sharpe'], 2, True), ev_lp_all=f(C['LP|30']['delta_rif']['sharpe'], 2, True),
             ev_sp_q1=f(cal['SP']['rho'][0] * 100, 1), ev_sp_q5=f(cal['SP']['rho'][4] * 100, 1), ev_sp_e5=f(cal['SP']['er'][4] * 100, 1),
             ev_sp_corr=f(F['SP']['corr'], 2), ev_pcs_corr=f(F['PCS']['corr'], 2), ev_sc_er=f(F['SC']['er'] * 100, 1), ev_sc_rho=f(F['SC']['rho'] * 100, 1, True),
             ev_sc_q5=f(cal['SC']['rho'][4] * 100, 1, True), ev_ic_er=f(F['IC']['er'] * 100, 1), ev_ic_rho=f(F['IC']['rho'] * 100, 1, True),
             ev_lp_er=f(F['LP']['er'] * 100, 1), ev_lp_rho=f(F['LP']['rho'] * 100, 1, True), ev_lp_q5=f(cal['LP']['rho'][4] * 100, 1, True),
             ev_lp_e5=f(cal['LP']['er'][4] * 100, 1), ev_lc_er=f(F['LC']['er'] * 100, 1), ev_lc_rho=f(F['LC']['rho'] * 100, 1, True),
             ev_lc_q1=f(cal['LC']['rho'][0] * 100, 1, True), ev_lc_q5=f(cal['LC']['rho'][4] * 100, 1, True),
             ev_lp30_rho=f(C['LP|30']['rho'] * 100, 1, True), ev_lp30_rhod=f(C['LP|30']['delta_rif']['rho'] * 100, 1, True))
    for fam in FAM_GS:
        p = 'ev_' + fam.lower()
        K.update({p + '_sh': f(F[fam]['sharpe_ev_med'], 2, True), p + '_shd': f(F[fam]['sharpe_delta_med'], 2, True), p + '_shx': f(F[fam]['sharpe_delta_max'], 2, True),
                  p + '_tmin': f(min(t[fam]), 1, True), p + '_tmax': f(max(t[fam]), 1, True)})
    return K

def _delta_ev(o, fam, lang):
    f = lambda x, d=2: fmt(x, d, lang)
    if fam == 'IC': return f(o['delta_put']) + '/' + f(o['delta_call'])
    return f(o['delta_put'] if fam in ('SP', 'PCS', 'LP') else o['delta_call'])

def tab_ev_fam(G, lang):
    """Per famiglia: quota di sedute con operazione, gamba principale, larghezza, rendimento atteso e realizzato, Sharpe
    della regola EV (mediana delle quattro scadenze) e della regola delta (mediana e massimo dei sedici casi)."""
    f = lambda x, d=2, s=False: fmt(x, d, lang, s)
    rows = []
    for fam, nome in FAM_GS.items():
        o = G['famiglie'][fam]
        rows.append(' & '.join([nome, f(o['quota'] * 100, 0), _delta_ev(o, fam, lang), f(o['larghezza_pct'], 1) if fam in ('PCS', 'IC') else '--',
                                f(o['er'] * 100, 1, True), f(o['rho'] * 100, 1, True), f(o['sharpe_ev_mid_med'], 2, True), f(o['sharpe_ev_med'], 2, True),
                                f(o['sharpe_delta_med'], 2, True), f(o['sharpe_delta_max'], 2, True), str(o['sopra_mediana_delta'])]) + r' \\')
    return '\n'.join(rows)

def tab_ev_cfg(G, lang):
    """Configurazioni rappresentative: regola EV, regola delta di riferimento su tutte le sedute e sulle sole sedute
    in cui la regola EV apre un'operazione."""
    f = lambda x, d=2, s=False: fmt(x, d, lang, s)
    gg = 'gg' if lang == 'it' else 'd'
    rows = []
    for key in RAPPR_GS:
        fam, par, D = key.split('|'); o = G['config'][f'{fam}|{D}']; lv = f(float(par), 2)
        r1 = 'Delta ' + lv; r2 = 'Delta ' + lv + (', sedute EV' if lang == 'it' else ', EV sessions')
        stat = lambda x: [f(x['vincenti'] * 100, 0), f(x['media_annua'] * 100, 1, True), f(x['sharpe'], 2, True), f(x['max_dd'] * 100, 0), f(x['mese_peggiore'] * 100, 0, True)]
        rows.append(' & '.join([FAM_GS[fam] + f', {D} {gg}', 'EV', integer(o['operazioni'], lang), _delta_ev(o, fam, lang),
                                f(o['larghezza_pct'], 1) if fam in ('PCS', 'IC') else '--', f(o['er'] * 100, 1, True), f(o['rho'] * 100, 1, True)] + stat(o) + [f(o['diff_t'], 1, True)]) + r' \\')
        for nome, x in ((r1, o['delta_rif']), (r2, o['delta_rif_stesse_sedute'])):
            rows.append(' & '.join(['', nome, integer(x['operazioni'], lang), lv, '--', '--', f(x['rho'] * 100, 1, True)] + stat(x) + ['']) + r' \\')
    return '\n'.join(rows)

# ---------------------------------------------------------------- take profit con le regole GARCH (bt_tp_garch.py)
LIV_TP = ('0.16', '0.20', '0.30')

def carica_tp(out):
    return json.load(open(out + '/garch_tp.json'))

def numeri_tp(T, S, G, lang):
    """Numeri del testo della sezione sul take profit con le regole GARCH sui put credit spread a 45 giorni. Le
    affermazioni qualitative del testo (segni, ordinamenti, significatività) sono verificate qui: se i dati cambiano, la
    compilazione si ferma. S: sito.json (backtest principale); G: garch_strike.json."""
    f = lambda x, d=2, sign=False: fmt(x, d, lang, sign)
    H, P, E, tot = T['config']['hold'], T['config']['tp50'], T['effetto_tp'], T['totale']
    pcs = [o for o in S['config'] if o['fam'] == 'PCS']
    assert sorted(o['key'] for o in pcs if o['capm1']['t_alfa'] > 2) == [f'PCS|{p}|d05|45|tp50' for p in LIV_TP]
    assert G['famiglie']['PCS']['quota_garch_migliore'] == 0 and G['famiglie']['PCS']['n'] == 16
    d = {p: P[p]['delta'] for p in LIV_TP}; g = {p: P[p]['garch'] for p in LIV_TP}; gd = {p: P[p]['garch_meno_delta'] for p in LIV_TP}
    # regola GARCH: Sharpe più basso, drawdown più alto e alfa non significativo a ogni livello; differenza degli Sharpe
    # negativa e significativa al 5% solo al livello 0,30; differenza delle medie positiva e non significativa
    assert all(g[p]['sharpe'] < d[p]['sharpe'] and g[p]['max_dd'] > d[p]['max_dd'] and g[p]['t_alfa'] < 1.96 < d[p]['t_alfa'] for p in LIV_TP)
    assert all(gd[p]['t_sharpe'] < 0 for p in LIV_TP) and [abs(gd[p]['t_sharpe']) > 1.96 for p in LIV_TP] == [False, False, True]
    assert all(0 < gd[p]['t'] < 1.96 for p in LIV_TP)
    assert all(gd[p]['sharpe'] < H[p]['garch_meno_delta']['sharpe'] < 0 for p in LIV_TP)     # svantaggio più ampio con il take profit
    # take profit: migliora la regola delta e peggiora la regola GARCH ai prezzi bid-ask, migliora la regola GARCH ai prezzi
    # mid, con meno uscite anticipate e più lente; in nessuna regola cambia lo Sharpe in modo significativo
    assert all(d[p]['sharpe'] > H[p]['delta']['sharpe'] and g[p]['sharpe'] < H[p]['garch']['sharpe'] < H[p]['garch']['sharpe_mid'] < g[p]['sharpe_mid'] for p in LIV_TP)
    assert all(g[p]['quota_tp'] < d[p]['quota_tp'] and g[p]['giorni'] > d[p]['giorni'] and g[p]['spread_su_margine'] > d[p]['spread_su_margine'] for p in LIV_TP)
    assert all(abs(v['t_sharpe']) < 1.96 for v in E.values())
    # regola EV: senza vincolo sotto la regola delta con il take profit e sopra a scadenza, differenze non significative;
    # con il vincolo sul margine sotto a scadenza e sopra tutti i livelli con il take profit, alfa significativo, differenze
    # non significative; operazioni escluse tutte in utile a scadenza, in perdita nel complesso con il take profit
    e, eh, ef, efh = P['ev'], H['ev'], P['ev_filtrata'], H['ev_filtrata']
    dt, dth = P['0.20']['delta_tutte'], H['0.20']['delta_tutte']
    assert e['sharpe'] < dt['sharpe'] and efh['sharpe'] < dth['sharpe'] < eh['sharpe'] and e['t_alfa'] < 1.96 < ef['t_alfa']
    assert all(abs(P[p]['ev_meno_delta']['t_sharpe']) < 1.96 and 0 < P[p]['ev_filtrata_meno_delta']['t_sharpe'] < 1.96 for p in LIV_TP)
    assert ef['sharpe'] > max(P[p]['delta_tutte']['sharpe'] for p in LIV_TP) and ef['max_dd'] < d['0.20']['max_dd']
    esc = T['ev_escluse']; larg = [x['k_put'] - x['k_ala_put'] for x in esc]; pct = [x['percentile_iv'] for x in esc]
    assert all(x['rho_hold'] > 0 for x in esc) and sum(x['rho_tp50'] for x in esc) < 0 and min(pct) > 0.5
    sog = P['ev_soglie']; sh_sog = [v['sharpe'] for v in sog.values()]
    assert min(sh_sog) > max(P[p]['delta_tutte']['sharpe'] for p in LIV_TP)
    K = dict(tp_mesi=str(tot['mesi']), tp_op=integer(tot['operazioni'], lang), tp_ctrl=integer(T['controllo']['tp50_delta']['confrontate'], lang),
             tp_npcs=str(len(pcs)), tp_ncfg=str(len(LIV_TP) + 3),
             tp_g_dala=f(np.mean([g[p]['delta_ala'] for p in LIV_TP]), 2),
             tp_g_tamin=f(min(g[p]['t_alfa'] for p in LIV_TP), 2), tp_g_tamax=f(max(g[p]['t_alfa'] for p in LIV_TP), 2),
             tp_g_dsmin=f(min(gd[p]['sharpe'] for p in LIV_TP), 2, True), tp_g_dsmax=f(max(gd[p]['sharpe'] for p in LIV_TP), 2, True),
             tp_g_tmmin=f(min(gd[p]['t'] for p in LIV_TP), 2), tp_g_tmmax=f(max(gd[p]['t'] for p in LIV_TP), 2),
             tp_tp_tsmin=f(min(v['t_sharpe'] for v in E.values()), 2, True), tp_tp_tsmax=f(max(v['t_sharpe'] for v in E.values()), 2, True),
             tp_e_sh=f(e['sharpe'], 2, True), tp_e_shh=f(eh['sharpe'], 2, True), tp_e_shd=f(dt['sharpe'], 2, True), tp_e_shdh=f(dth['sharpe'], 2, True),
             tp_e_ts=f(P['0.20']['ev_meno_delta']['t_sharpe'], 2, True),
             tp_e_tsmin=f(min(P[p]['ev_meno_delta']['t_sharpe'] for p in LIV_TP), 2, True), tp_e_tsmax=f(max(P[p]['ev_meno_delta']['t_sharpe'] for p in LIV_TP), 2, True),
             tp_e_ta=f(e['t_alfa'], 2), tp_e_dp=f(e['delta_put'], 2), tp_e_dala=f(e['delta_ala'], 3), tp_e_larg=f(e['larghezza_pct'], 1),
             tp_n_esc=str(len(esc)), tp_n_ev=integer(eh['operazioni'], lang), tp_esc_pct=f(100 * len(esc) / eh['operazioni'], 1),
             tp_esc_2020=str(sum(x['t'][:7] in ('2020-02', '2020-03') for x in esc)), tp_esc_iv2=str(sum(v >= 0.98 for v in pct)),
             tp_esc_wmin=f(min(larg), 0), tp_esc_wmax=f(max(larg), 0), tp_esc_rmax=f(max(x['rho_hold'] for x in esc), 1),
             tp_esc_cmax=f(100 * max(x['credito_su_larghezza'] for x in esc), 0),
             tp_esc_tpmin=f(-min(x['rho_tp50'] for x in esc), 1), tp_marg_min=f(100 * tot['marg_min'], 0),
             tp_marg_min_dg=f(min(tot['margine_min_pct']['delta'], tot['margine_min_pct']['garch']), 1),
             tp_f_sh=f(ef['sharpe'], 2, True), tp_f_shh=f(efh['sharpe'], 2, True), tp_f_ta=f(ef['t_alfa'], 2), tp_f_dd=f(ef['max_dd'] * 100, 0),
             tp_f_peg=f(ef['mese_peggiore'] * 100, 1, True), tp_f_ann=f(ef['media_annua'] * 100, 1),
             tp_f_tsmin=f(min(P[p]['ev_filtrata_meno_delta']['t_sharpe'] for p in LIV_TP), 2, True),
             tp_f_tsmax=f(max(P[p]['ev_filtrata_meno_delta']['t_sharpe'] for p in LIV_TP), 2, True),
             tp_f_smin=f(min(sh_sog), 2, True), tp_f_smax=f(max(sh_sog), 2, True),
             tp_sog_min=f(100 * min(tot['soglie']), 1), tp_sog_max=f(100 * max(tot['soglie']), 0))
    for p in LIV_TP:
        q = p[2:]; x, y = d[p], g[p]; xh, yh = H[p]['delta'], H[p]['garch']
        K.update({f'tp_d{q}_sh': f(x['sharpe'], 2, True), f'tp_g{q}_sh': f(y['sharpe'], 2, True), f'tp_d{q}_shh': f(xh['sharpe'], 2, True),
                  f'tp_g{q}_shh': f(yh['sharpe'], 2, True), f'tp_d{q}_ta': f(x['t_alfa'], 2), f'tp_g{q}_ts': f(gd[p]['t_sharpe'], 2, True),
                  f'tp_d{q}_ann': f(x['media_annua'] * 100, 1), f'tp_g{q}_ann': f(y['media_annua'] * 100, 1), f'tp_d{q}_dd': f(x['max_dd'] * 100, 0),
                  f'tp_g{q}_dd': f(y['max_dd'] * 100, 0), f'tp_d{q}_ddh': f(xh['max_dd'] * 100, 0), f'tp_d{q}_peg': f(x['mese_peggiore'] * 100, 1, True),
                  f'tp_g{q}_peg': f(y['mese_peggiore'] * 100, 1, True), f'tp_d{q}_cm': f(x['credito_su_margine'] * 100, 1),
                  f'tp_g{q}_cm': f(y['credito_su_margine'] * 100, 1), f'tp_g{q}_dp': f(y['delta_put'], 2), f'tp_d{q}_tpq': f(x['quota_tp'] * 100, 0),
                  f'tp_g{q}_tpq': f(y['quota_tp'] * 100, 0), f'tp_d{q}_gg': f(x['giorni'], 0), f'tp_g{q}_gg': f(y['giorni'], 0),
                  f'tp_g{q}_mid': f(y['sharpe_mid'], 2, True), f'tp_g{q}_midh': f(yh['sharpe_mid'], 2, True),
                  f'tp_d{q}_spr': f(x['spread_su_margine'] * 100, 1), f'tp_g{q}_spr': f(y['spread_su_margine'] * 100, 1)})
    return K

def tab_tp(T, lang):
    """Una riga per regola e livello: gambe, credito, uscite, statistiche del ladder con take profit, Sharpe a scadenza,
    alfa e t della differenza degli Sharpe rispetto alla regola delta (stesso livello per la regola GARCH, livello 0,20
    su tutte le sedute per la regola EV)."""
    f = lambda x, d=2, s=False: fmt(x, d, lang, s)
    H, P = T['config']['hold'], T['config']['tp50']
    def riga(liv, nome, x, xh, ts):
        return ' & '.join([liv, nome, f(x['delta_put'], 2), f(x['delta_ala'], 3), f(x['credito_su_margine'] * 100, 1), f(x['quota_tp'] * 100, 0), f(x['giorni'], 0),
                           f(x['media_annua'] * 100, 1, True), f(xh['sharpe'], 2, True), f(x['sharpe'], 2, True), f(x['max_dd'] * 100, 0), f(x['mese_peggiore'] * 100, 0, True),
                           f(x['alfa_annuo'] * 100, 1, True) + ' (' + f(x['t_alfa'], 2) + ')', f(ts, 2, True) if ts is not None else '']) + r' \\'
    rows = []
    for p in LIV_TP:
        rows.append(riga(f(float(p), 2), 'Delta', P[p]['delta'], H[p]['delta'], None))
        rows.append(riga('', 'GARCH', P[p]['garch'], H[p]['garch'], P[p]['garch_meno_delta']['t_sharpe']) + r' \midrule')
    vinc = (r', margin $\geq$ ' if lang == 'en' else r', margine $\geq$ ') + f(100 * T['totale']['marg_min'], 0) + r'\%'
    rows.append(riga('--', 'EV', P['ev'], H['ev'], P['0.20']['ev_meno_delta']['t_sharpe']))
    rows.append(riga('--', 'EV' + vinc, P['ev_filtrata'], H['ev_filtrata'], P['0.20']['ev_filtrata_meno_delta']['t_sharpe']))
    return '\n'.join(rows)

# ---------------------------------------------------------------- conclusioni: configurazioni con il rendimento più alto
CONCL_TOP = 'PCS|0.30|d05|7|hold'          # rendimento cumulato più alto in assoluto
CONCL_DD100 = 'PCS|0.20|d05|30|hold'       # rendimento più alto con drawdown massimo sotto il 100% del margine (Figura curve)
CONCL_TAB = [('SP', 'SP|{}|-|45|tp50'), ('PCS', 'PCS|{}|d05|45|tp50')]
CONCL_LIV = ('0.16', '0.20', '0.30')
PUT_VENDUTA = {'SP', 'PCS', 'IC', 'STRD', 'STRG', 'IFLY'}   # famiglie con almeno una put venduta

def numeri_concl(S, lang):
    """Numeri del paragrafo delle conclusioni sulle configurazioni con il rendimento più alto (prezzi bid-ask,
    2010-2023). Le affermazioni del testo sono verificate qui: se i dati cambiano, la compilazione si ferma."""
    f = lambda x, d=1, sign=False: fmt(x, d, lang, sign)
    C = {o['key']: o for o in S['config']}; anni = len(S['mesi']) / 12
    tutte = list(C.values())
    assert max(tutte, key=lambda o: o['p1']['media_annua'])['key'] == CONCL_TOP
    assert max((o for o in tutte if o['p1']['max_dd'] < 1), key=lambda o: o['p1']['media_annua'])['key'] == CONCL_DD100
    assert max(tutte, key=lambda o: o['p1']['sharpe'])['key'] == 'SP|0.20|-|45|tp50'
    assert all(o['fam'] in PUT_VENDUTA for o in tutte if o['p1']['media_annua'] > 0)          # rendimento solo dalla vendita di put
    sp = [C[CONCL_TAB[0][1].format(p)]['p1'] for p in CONCL_LIV]; pcs = [C[CONCL_TAB[1][1].format(p)]['p1'] for p in CONCL_LIV]
    t1, t2 = C[CONCL_TOP]['p1'], C[CONCL_DD100]['p1']
    # a rendimento più alto, drawdown più profondo: 7 giorni, poi 30 giorni, poi le configurazioni a 45 giorni con take profit
    assert t1['max_dd'] > t2['max_dd'] > max(x['max_dd'] for x in sp + pcs) and t1['media_annua'] > t2['media_annua'] > max(x['media_annua'] for x in sp + pcs)
    assert all(a['media_annua'] < b['media_annua'] and a['max_dd'] < b['max_dd'] for a, b in zip(pcs, pcs[1:]))
    assert min(x['sharpe'] for x in sp) > max(x['sharpe'] for x in pcs) and all(0.95 < x['sharpe'] < 1.1 for x in pcs)
    return dict(cc_r1_cum=f(100 * t1['media_annua'] * anni, 0), cc_r1_ann=f(100 * t1['media_annua']), cc_r1_dd=f(100 * t1['max_dd'], 0),
                cc_r1_peg=f(100 * t1['mese_peggiore'], 0, True), cc_r2_cum=f(100 * t2['media_annua'] * anni, 0), cc_r2_ann=f(100 * t2['media_annua']),
                cc_r2_sh=f(t2['sharpe'], 2), cc_r2_dd=f(100 * t2['max_dd'], 0), cc_r2_peg=f(100 * t2['mese_peggiore'], 0, True),
                cc_sp_amin=f(100 * min(x['media_annua'] for x in sp)), cc_sp_amax=f(100 * max(x['media_annua'] for x in sp)),
                cc_sp_smin=f(min(x['sharpe'] for x in sp), 2), cc_sp_smax=f(max(x['sharpe'] for x in sp), 2),
                cc_sp_dmin=f(100 * min(x['max_dd'] for x in sp), 0), cc_sp_dmax=f(100 * max(x['max_dd'] for x in sp), 0),
                cc_pcs_amin=f(100 * min(x['media_annua'] for x in pcs)), cc_pcs_amax=f(100 * max(x['media_annua'] for x in pcs)),
                cc_pcs_dmin=f(100 * min(x['max_dd'] for x in pcs), 0), cc_pcs_dmax=f(100 * max(x['max_dd'] for x in pcs), 0))

def tab_concl(S, lang):
    """Righe della tabella delle conclusioni: short put e put credit spread a 45 giorni con take profit al 50%."""
    f = lambda x, d=1, s=False: fmt(x, d, lang, s)
    C = {o['key']: o for o in S['config']}
    nomi = {'SP': 'Short put', 'PCS': 'Put credit spread'}
    rows = []
    for fam, chiave in CONCL_TAB:
        for i, p in enumerate(CONCL_LIV):
            x = C[chiave.format(p)]['p1']
            rows.append(' & '.join([nomi[fam] if i == 0 else '', r'$\Delta$' + fmt(float(p), 2, lang), f(100 * x['media_annua']), f(x['sharpe'], 2),
                                    f(100 * x['max_dd'], 0), f(100 * x['mese_peggiore'], 0, True)]) + r' \\' + (r' \midrule' if fam == 'SP' and i == len(CONCL_LIV) - 1 else ''))
    return '\n'.join(rows)

# ---------------------------------------------------------------- esempio della scelta per valore atteso (fig_esempio_ev.py)
MESI = {'it': ['gennaio', 'febbraio', 'marzo', 'aprile', 'maggio', 'giugno', 'luglio', 'agosto', 'settembre', 'ottobre', 'novembre', 'dicembre'],
        'en': ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November', 'December']}

def carica_esev(out):
    return json.load(open(out + '/esempio_ev.json'))

def numeri_esev(X, lang):
    """Numeri del paragrafo con l'esempio della scelta per valore atteso. Verifica le affermazioni del testo: maggioranza
    di candidate a valore atteso positivo, legame inverso tra ROI e probabilità di max win, valore atteso positivo
    concentrato a basso ROI, valore atteso pari a guadagno atteso più perdita attesa, credito incassato per intero."""
    f = lambda x, d=1, sign=False: fmt(x, d, lang, sign)
    mig = lambda x: f'{x:,.0f}'.replace(',', '.') if lang == 'it' else f'{x:,.0f}'          # migliaia, senza decimali
    dec = lambda x, d=1: (f'{x:,.{d}f}'.replace(',', ' ').replace('.', '{,}').replace(' ', '.') if lang == 'it' else f'{x:,.{d}f}')
    data = lambda s: f'{int(s[8:10])} {MESI[lang][int(s[5:7]) - 1]} {s[:4]}'
    assert X['positive'] > X['candidate'] / 2 and X['corr_roi_prob'] < -0.5 and X['roi_medio_pos'] < X['roi_medio_neg']
    assert abs(X['guadagno_atteso'] + X['perdita_attesa'] - X['ev']) < 1e-6 and X['ST'] > X['k_put'] and abs(X['esito'] - X['credito']) < 1e-6
    assert 80 <= X['prob_max_win'] < 90          # il testo italiano scrive "dell'" davanti al numero
    w = X['k_put'] - X['k_ala']
    return dict(ex_data=data(X['data']), ex_scad=data(X['scadenza']), ex_S=dec(X['S']), ex_ncand=integer(X['candidate'], lang),
                ex_npos=integer(X['positive'], lang), ex_kput=mig(X['k_put']), ex_kala=mig(X['k_ala']), ex_dput=f(X['delta_put'], 2),
                ex_dala=f(X['delta_ala'], 2), ex_w=mig(w), ex_wpct=f(100 * w / X['F']), ex_cred=mig(X['credito']), ex_ml=mig(X['max_loss']),
                ex_roi=f(X['roi']), ex_pmw=f(X['prob_max_win']), ex_ev=mig(X['ev']), ex_gain=mig(X['guadagno_atteso']),
                ex_loss=mig(-X['perdita_attesa']), ex_corr=f(X['corr_roi_prob'], 2, True), ex_roipos=f(X['roi_medio_pos']),
                ex_roineg=f(X['roi_medio_neg']), ex_ST=dec(X['ST']))
