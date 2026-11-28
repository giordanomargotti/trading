"""Funzioni comuni: Black-76 senza sconto (r=0 sul forward implicito), inversione IV, HAC, differenza tra Sharpe,
alfa rispetto all'indice,
matrici della catena di una scadenza, scelta dello strike più vicino a un obiettivo, esiti di una posizione (tenuta a
scadenza e uscite anticipate), rendimenti delle operazioni, scala mensile a capitale costante, statistiche mensili."""
import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import ndtr

def b76(F, K, T, s, call):
    """Prezzo Black-76 non scontato. call: array booleano."""
    v = s * np.sqrt(T)
    d1 = np.log(F / K) / v + 0.5 * v
    d2 = d1 - v
    c = F * ndtr(d1) - K * ndtr(d2)
    return np.where(call, c, c - (F - K))

def iv_b76(price, F, K, T, call, lo=0.01, hi=4.0, it=60):
    """Inversione per bisezione, vettoriale. NaN se il prezzo e' fuori dai limiti di non arbitraggio."""
    price = np.asarray(price, float)
    intr = np.where(call, np.maximum(F - K, 0), np.maximum(K - F, 0))
    ok = np.isfinite(price) & (price > intr + 1e-8) & (T > 0) & (price < np.where(call, F, K))
    a = np.full(price.shape, lo); b = np.full(price.shape, hi)
    ok &= (b76(F, K, T, a, call) <= price) & (b76(F, K, T, b, call) >= price)
    for _ in range(it):
        m = 0.5 * (a + b)
        up = b76(F, K, T, m, call) < price
        a = np.where(up, m, a); b = np.where(up, b, m)
    out = 0.5 * (a + b)
    out[~ok] = np.nan
    return out

def delta_b76(F, K, T, s, call):
    v = s * np.sqrt(T)
    d1 = np.log(F / K) / v + 0.5 * v
    return np.where(call, ndtr(d1), ndtr(d1) - 1.0)

def hac_mean(x, lag):
    """Media, errore standard Newey-West (Bartlett) e statistica t."""
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    n = len(x); m = x.mean(); e = x - m
    g = (e @ e) / n
    for k in range(1, min(lag, n - 1) + 1):
        g += 2 * (1 - k / (lag + 1)) * (e[k:] @ e[:-k]) / n
    se = np.sqrt(max(g, 1e-300) / n)
    return m, se, m / se

def diff_sharpe(Ra, Rb, lag=3):
    """Differenza tra gli Sharpe di due serie appaiate e sua statistica t, con il metodo delta di Ledoit e Wolf (2008):
    gradiente della differenza rispetto ai momenti primi e secondi delle due serie, matrice di covarianza dei momenti di
    Newey-West (Bartlett, lag ritardi). Sharpe con varianza a denominatore n. Restituisce (differenza annualizzata per
    serie mensili, t)."""
    x = np.column_stack([Ra, Rb]).astype(float); n = len(x)
    mu = x.mean(0); ga = (x ** 2).mean(0); s2 = ga - mu ** 2
    sh = mu / np.sqrt(s2)
    grad = np.array([ga[0] / s2[0] ** 1.5, -ga[1] / s2[1] ** 1.5, -mu[0] / (2 * s2[0] ** 1.5), mu[1] / (2 * s2[1] ** 1.5)])
    Y = np.column_stack([x[:, 0] - mu[0], x[:, 1] - mu[1], x[:, 0] ** 2 - ga[0], x[:, 1] ** 2 - ga[1]])
    S = Y.T @ Y / n
    for j in range(1, min(lag, n - 1) + 1):
        G = Y[j:].T @ Y[:-j] / n
        S += (1 - j / (lag + 1)) * (G + G.T)
    se = np.sqrt(grad @ S @ grad / n)
    return float(np.sqrt(12) * (sh[0] - sh[1])), float((sh[0] - sh[1]) / se)

def hac_ols(y, X, lag):
    """OLS con matrice di covarianza Newey-West. X include la costante."""
    y = np.asarray(y, float); X = np.asarray(X, float)
    n, k = X.shape
    XtXi = np.linalg.inv(X.T @ X)
    b = XtXi @ X.T @ y
    u = y - X @ b
    Z = X * u[:, None]
    S = Z.T @ Z / n
    for j in range(1, min(lag, n - 1) + 1):
        G = Z[j:].T @ Z[:-j] / n
        S += (1 - j / (lag + 1)) * (G + G.T)
    V = n * XtXi @ S @ XtXi
    r2 = 1 - (u @ u) / ((y - y.mean()) @ (y - y.mean()))
    return b, np.sqrt(np.diag(V)), V, r2

def capm(R, rb, lag=3):
    """Regressione della serie mensile R sui rendimenti mensili dell'indice rb (stessi mesi), errori di Newey-West:
    alfa annuo (12 volte la costante mensile), beta, t dell'alfa, R^2."""
    X = np.column_stack([np.ones(len(rb)), rb])
    b, se, V, r2 = hac_ols(np.asarray(R, float), X, lag)
    return dict(alfa_annuo=float(12 * b[0]), beta=float(b[1]), t_alfa=float(b[0] / se[0]), r2=float(r2))

def vicino(valori, obiettivo, validi, tol):
    """Indice dell'elemento valido più vicino all'obiettivo; -1 se la distanza minima non è inferiore a tol."""
    d = np.where(validi, np.abs(valori - obiettivo), np.inf)
    j = int(np.argmin(d))
    return j if d[j] < tol else -1

def matrici(gE):
    """Quotazioni di una scadenza in matrici sedute x strike, dalle righe della catena arricchita di quella scadenza.
    Restituisce dts (sedute, ordinate), Ks (strike ordinati, float64), M (bid, ask e delta di mercato per lato), mid e hsp
    (prezzo medio e semi-spread per lato, NaN dove la quotazione non è valida: bid <= 0 o ask < bid), Frow e Srow
    (forward implicito e sottostante per seduta)."""
    dts = np.sort(gE.QUOTE_DATE.unique()); Ks = np.sort(gE.STRIKE.unique()).astype(float)
    ri = np.searchsorted(dts, gE.QUOTE_DATE.values); ci = np.searchsorted(Ks, gE.STRIKE.values)
    M = {}
    for c in ['C_BID', 'C_ASK', 'P_BID', 'P_ASK', 'P_DX', 'C_DX']:
        a = np.full((len(dts), len(Ks)), np.nan); a[ri, ci] = gE[c].values; M[c] = a
    Frow = np.full(len(dts), np.nan); Frow[ri] = gE.F.values
    Srow = np.full(len(dts), np.nan); Srow[ri] = gE.UNDERLYING_LAST.values
    ok_p = (M['P_BID'] > 0) & (M['P_ASK'] >= M['P_BID']); ok_c = (M['C_BID'] > 0) & (M['C_ASK'] >= M['C_BID'])
    mid = {'P': np.where(ok_p, 0.5 * (M['P_BID'] + M['P_ASK']), np.nan), 'C': np.where(ok_c, 0.5 * (M['C_BID'] + M['C_ASK']), np.nan)}
    hsp = {'P': np.where(ok_p, 0.5 * (M['P_ASK'] - M['P_BID']), np.nan), 'C': np.where(ok_c, 0.5 * (M['C_ASK'] - M['C_BID']), np.nan)}
    return dts, Ks, M, mid, hsp, Frow, Srow

def esiti(mid, hsp, legs, i, v0, h0, credito, pay, dts, t, E, regole):
    """Esiti di una posizione aperta alla seduta di indice i (data t) sulla scadenza E: tenuta a scadenza ('hold') e, per
    ogni regola (nome, tp, sl), uscita alla prima seduta successiva in cui il P&L al prezzo medio di chiusura è almeno
    tp * credito oppure, se sl non è None, al massimo -sl * credito. La chiusura paga di nuovo il semi-spread di ogni
    gamba (le commissioni si contano in rendimenti_operazioni); se la regola non scatta, la posizione arriva a scadenza.
    legs: [(lato, colonna, quantità)]; v0, h0: valore al prezzo medio e semi-spread totale all'apertura; pay: payoff a
    scadenza. Restituisce [(nome, P&L al prezzo medio, semi-spread pagato, gambe chiuse, giorni di calendario, uscita)],
    con uscita 0 = scadenza, 1 = take profit, 2 = stop loss."""
    giorni = int((np.datetime64(E) - np.datetime64(t)) / np.timedelta64(1, 'D'))
    r = [('hold', pay - v0, h0, 0, giorni, 0)]
    if not regole or i + 1 >= len(dts): return r
    pnl = sum(q * mid[s][i + 1:, j] for s, j, q in legs) - v0
    hpath = sum(hsp[s][i + 1:, j] for s, j, q in legs)
    okm = np.isfinite(pnl) & np.isfinite(hpath)
    for nome, tp, sl in regole:
        hit = okm & (pnl >= tp * credito)
        if sl is not None: hit |= okm & (pnl <= -sl * credito)
        if hit.any():
            k = int(np.argmax(hit))
            r.append((nome, pnl[k], h0 + hpath[k], len(legs), int((dts[i + 1 + k] - np.datetime64(t)) / np.timedelta64(1, 'D')), 1 if pnl[k] > 0 else 2))
        else:
            r.append((nome, pay - v0, h0, 0, giorni, 0))
    return r

def rendimenti_operazioni(tr, fee):
    """Rendimento di ogni operazione sul margine e P&L in dollari per contratto, commissioni incluse.
    a = P&L a metà prezzo / margine; b = metà spread bid-ask pagata su apertura e chiusura / margine;
    f = gambe negoziate / (100 · margine), da moltiplicare per la commissione per gamba.
    rho0: a metà prezzo; rho1: pagando metà spread a ogni gamba (prezzi bid-ask). Restituisce una copia di tr."""
    tr = tr.copy()
    tr['a'] = tr.pnl_mid / tr.margine; tr['b'] = tr.hs / tr.margine; tr['f'] = (tr.gambe + tr.gambe_chiusura) / (100 * tr.margine)
    tr['rho1'] = tr.a - tr.b - fee * tr.f; tr['rho0'] = tr.a - fee * tr.f
    tr['usd1'] = 100 * (tr.pnl_mid - tr.hs) - fee * (tr.gambe + tr.gambe_chiusura); tr['usd0'] = 100 * tr.pnl_mid - fee * (tr.gambe + tr.gambe_chiusura)
    tr['exit'] = tr.t + pd.to_timedelta(tr.giorni, unit='D')
    tr['mese'] = tr.exit.dt.to_period('M')
    return tr

def scala_mensile(g, col, D, mesi):
    """Rendimento mensile di una scala a capitale costante: somma dei rendimenti delle operazioni chiuse nel mese,
    divisa per le posizioni aperte in parallelo (un ingresso per seduta per D giorni di calendario = D·252/365)."""
    slots = D * 252 / 365
    return (g.groupby('mese')[col].sum() / slots).reindex(mesi, fill_value=0.0).values

def rendimenti_mensili_spx(u):
    """Rendimenti mensili di prezzo dell'indice (fine mese su fine mese); il primo mese parte dalla prima chiusura."""
    um = u.resample('ME').last(); r = um.pct_change(); r.iloc[0] = um.iloc[0] / u.iloc[0] - 1
    return r

def statistiche_mensili(R):
    """Statistiche di una serie mensile: media e volatilità annualizzate, Sharpe, t di Newey-West (3 ritardi),
    drawdown massimo sulla somma cumulata, mese peggiore, CVaR al 5%, asimmetria, quota di mesi positivi."""
    R = np.asarray(R, float)
    m, se, t = hac_mean(R, 3)
    cum = np.cumsum(R); dd = float((np.maximum.accumulate(np.concatenate([[0], cum])) - np.concatenate([[0], cum])).max())
    sd = R.std(ddof=1)
    q = np.quantile(R, .05)
    return dict(media_annua=float(12 * m), vol_annua=float(np.sqrt(12) * sd), sharpe=float(np.sqrt(12) * m / sd) if sd > 0 else 0.0, t=float(t),
                max_dd=dd, mese_peggiore=float(R.min()), cvar5=float(R[R <= q].mean()), asimmetria=float(stats.skew(R)), mesi_positivi=float((R > 0).mean()))
