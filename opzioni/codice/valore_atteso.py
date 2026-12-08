"""Valore atteso delle opzioni candidate e dei vertical spread a credito sotto la densità GJR-GARCH simulata.
Modulo condiviso da bt_ev.py (backtest con la combinazione a valore atteso massimo) e fig_esempio_ev.py (esempio di una
seduta). La densità è quella di densita_garch.simula: rendimenti logaritmici cumulati in percentuale, una traiettoria
per colonna; il prezzo a scadenza simulato F * exp(r) è normalizzato in modo che la sua media sia il forward F."""
import numpy as np

def candidate(x, dmin):
    """Opzioni candidate di una (seduta, scadenza), dalle righe x della catena arricchita di quella coppia: put con
    strike sotto il forward e call con strike sopra, quotazioni valide (bid > 0, ask >= bid) e delta di mercato in valore
    assoluto almeno dmin, ordinate per strike. Restituisce forward, sottostante e vettori strike, bid, ask, |delta|."""
    F = float(x.F.iloc[0]); S = float(x.UNDERLYING_LAST.iloc[0])
    p = x[(x.STRIKE < F) & (x.P_BID > 0) & (x.P_ASK >= x.P_BID) & (-x.P_DX >= dmin)].sort_values('STRIKE')
    c = x[(x.STRIKE > F) & (x.C_BID > 0) & (x.C_ASK >= x.C_BID) & (x.C_DX >= dmin)].sort_values('STRIKE')
    return dict(F=F, S=S,
                Kp=p.STRIKE.to_numpy(float), bp=p.P_BID.to_numpy(float), ap=p.P_ASK.to_numpy(float), dp=(-p.P_DX).to_numpy(float),
                Kc=c.STRIKE.to_numpy(float), bc=c.C_BID.to_numpy(float), ac=c.C_ASK.to_numpy(float), dc=c.C_DX.to_numpy(float))

def prezzi_simulati(cum):
    """Prezzo a scadenza in rapporto al forward di ogni traiettoria, normalizzato a media 1 (densità martingala), ordinato,
    con le sue somme cumulate (prima somma nulla) per calcolare i valori attesi dei payoff."""
    x = np.exp(cum / 100); x /= x.mean()
    xs = np.sort(x)
    return xs, np.concatenate([[0.0], np.cumsum(xs)])

def attese_opzioni(c, xs, cs):
    """Aggiunge alle candidate c i valori attesi dei payoff a scadenza sotto i prezzi simulati xs (ordinati, in rapporto
    al forward) con somme cumulate cs: c['fp'] = E[(K - S_T)^+] delle put, c['fc'] = E[(S_T - K)^+] delle call."""
    F = c['F']; N = len(xs)
    kp = c['Kp'] / F; i = np.searchsorted(xs, kp)
    c['fp'] = F * (kp * i - cs[i]) / N
    kc = c['Kc'] / F; j = np.searchsorted(xs, kc)
    c['fc'] = F * ((cs[N] - cs[j]) - kc * (N - j)) / N

def spread(K, b, a, f, lato, feep):
    """Tutti i vertical spread a credito di un lato: gamba venduta più vicina al forward, gamba comprata più lontana.
    Restituisce indici (venduta, comprata), EV ai prezzi bid-ask al netto delle commissioni feep per gamba (in punti),
    credito al prezzo medio, larghezza; solo spread con credito medio e margine (larghezza meno credito) positivi."""
    n = len(K)
    if n < 2: return None
    I, J = np.tril_indices(n, -1) if lato == 'P' else np.triu_indices(n, 1)   # put: venduta I > J; call: venduta I < J
    m = 0.5 * (b + a)
    ev = (b[I] - f[I]) - (a[J] - f[J]) - 2 * feep
    cr = m[I] - m[J]; w = np.abs(K[I] - K[J])
    ok = (cr > 0) & (w - cr > 0)
    if not ok.any(): return None
    return I[ok], J[ok], ev[ok], cr[ok], w[ok]
