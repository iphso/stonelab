"""Coogan & Kazmer HIPS interlayer strength from thermal history (doi 10.17632/z3yfkxvkz5.2, CC BY 4.0; not redistributed).
Usage: python3 -I coogan_healing.py data.xlsx [perimeter_mm] [h_W_m2K]

NOT BLIND. Every strength in this data set was printed by coogan_bond.py (2026-11-29) before this model was written,
so this is a test of a physics model with two calibrated numbers, not a prediction. What is fixed here, before this
script was first run (2026-12-01):

Thermal (2D cross-section of the single-road wall; along the road the Peclet number is large, so each point of a
layer sees the same history, shifted). Roads are w x h rectangles, 10 cells across, 4 per layer. A road conducts to the
one below only across the MEASURED bond width of its condition (central columns); the rest of that face, and every
side and top face, loses heat by convection h plus radiation (emissivity 0.9) to the measured enclosure air Tinf.
Layer 1 sits on the bed at the measured Tbuild (80 C, perfect contact). A new layer lands, all at once, at the
measured in-line melt temperature every P/v seconds; P is the box perimeter, not published: 200 mm assumed, results
also reported at 100 and 400. Backward Euler, steps growing from 1 ms after each landing. 30 layers; the interface
scored is 20/21, integrated to the end (later layers reheat it).
HIPS: k 0.16 W/m/K, rho 1040 kg/m3, cp 1800 J/kg/K (constants; round literature values, not fitted). h = 10 W/m2/K.

Healing (non-isothermal reptation, Yang & Pitchumani 2002 form): for each contact column,
    D = min(1, (integral over T > Tg of dt / t_r(T))^(1/4)),  T = mean of the two cells meeting at the interface,
    log10(t_r(T) / t_r(200 C)) = WLF(T) - WLF(200 C),  WLF(T) = -C1 (T - Tg) / (C2 + T - Tg),
    C1 13.7, C2 50 K, Tg 100 C (polystyrene, Ferry; HIPS's matrix). D is averaged over the contact columns.
Strength = s_inf * (measured bond width / w) * D   (load over gross road width, as the data reports it).

Calibration: TWO numbers, s_inf and t_r(200 C), solved exactly from condition 1 (the median condition, as in
coogan_bond.py) and condition 12 (the condition below 225 C with the most specimens). Held out: 2-11, 13, 14.
15 and 16 (200 C at w 0.35, 0.65) are reported but not scored, as before. Baselines: constant (condition 1),
contact only (s0 * bond / w, coogan_bond.py's S1). Score: relative RMS, bias, Spearman rho on held-out means.
"""
import sys, os, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import scipy.sparse as sp, scipy.sparse.linalg as sla
from xlsx_min import sheets
from statistics import mean

K, RHO, CP, EPS, SIG = 0.16, 1040.0, 1800.0, 0.9, 5.670374419e-8
TG, C1, C2 = 100.0, 13.7, 50.0
NY, NZL, NL, SCORE = 10, int(os.environ.get("NZL", 4)), 30, 20

def wlf(T): return -C1 * (T - TG) / (C2 + T - TG)

def history(w, h, b, Tm, Tbed, Tinf, tl, hconv):
    """Interface temperature at each contact column of interface SCORE/SCORE+1 vs time: (times, dt, T[cols])."""
    w, h, b = w * 1e-3, h * 1e-3, b * 1e-3
    dy, dz = w / NY, h / NZL
    yc = (np.arange(NY) + 0.5) * dy - w / 2
    contact = np.abs(yc) < b / 2 + 1e-12
    if not contact.any(): contact[NY // 2 - 1:NY // 2 + 1] = True
    nz = NL * NZL; C = RHO * CP * dy * dz
    idx = lambda j, k: j + NY * k
    T = np.full(NY * nz, Tinf)
    hist_t, hist_T = [], []
    zi = SCORE * NZL  # first cell row of layer SCORE+1 (0-based layer SCORE)
    t = 0.0
    tsub = None
    for L in range(NL):
        if L == SCORE: tsub = float(T[idx(np.arange(NY), zi - 1)][contact].mean())
        T[NY * NZL * L: NY * NZL * (L + 1)] = Tm
        ntop = NZL * (L + 1)
        steps, dt, s = [], 1e-3, 0.0
        while s < tl - 1e-12:
            d = min(dt, tl - s); steps.append(d); s += d; dt = min(dt * 1.15, 0.25)
        if L == NL - 1:  # let the last layer cool well past Tg
            steps += [0.25] * int(60 / 0.25)
        n = NY * ntop
        for d in steps:
            rows, cols, vals = [], [], []; rhs = C / d * T[:n].copy(); diag = np.full(n, C / d)
            def link(a, bb, g):
                diag[a] += g; diag[bb] += g; rows.extend([a, bb]); cols.extend([bb, a]); vals.extend([-g, -g])
            Ts = T[:n] + 273.15; Ti = Tinf + 273.15
            hr = EPS * SIG * (Ts ** 2 + Ti ** 2) * (Ts + Ti); ha = hconv + hr
            for k in range(ntop):
                for j in range(NY):
                    c = idx(j, k)
                    if j < NY - 1: link(c, c + 1, K * dz / dy)
                    if k < ntop - 1:
                        if k % NZL == NZL - 1 and not contact[j]:  # road top outside contact: both sides exposed
                            for q in (c, c + NY):
                                g = dy / (dz / (2 * K) + 1 / ha[q]); diag[q] += g; rhs[q] += g * Tinf
                        else: link(c, c + NY, K * dy / dz)
                    if j in (0, NY - 1):
                        g = dz / (dy / (2 * K) + 1 / ha[c]); diag[c] += g; rhs[c] += g * Tinf
                    if k == ntop - 1:
                        g = dy / (dz / (2 * K) + 1 / ha[c]); diag[c] += g; rhs[c] += g * Tinf
                    if k == 0:
                        g = dy / (dz / (2 * K)); diag[c] += g; rhs[c] += g * Tbed
            A = sp.csr_matrix((vals + list(diag), (rows + list(range(n)), cols + list(range(n)))), shape=(n, n))
            T[:n] = sla.spsolve(A.tocsc(), rhs); t += d
            if L >= SCORE:
                hist_t.append(d); hist_T.append(0.5 * (T[idx(np.arange(NY), zi - 1)] + T[idx(np.arange(NY), zi)])[contact].copy())
    history.tsub = tsub
    return np.array(hist_t), np.array(hist_T)

def healing_integral(dts, Ts, ref):
    """Integral of dt / t_r(T) in units of t_r(ref), per column, only above Tg."""
    a = np.where(Ts > TG, 10.0 ** -(wlf(np.maximum(Ts, TG + 1e-6)) - wlf(ref)), 0.0)
    return (dts[:, None] * a).sum(0)

def main():
    P = float(sys.argv[2]) if len(sys.argv) > 2 else 200.0
    hconv = float(sys.argv[3]) if len(sys.argv) > 3 else 10.0
    S = dict(sheets(sys.argv[1]))
    def tab(nm): return [d for k, d in S[nm][1:]] if isinstance(S[nm][0], tuple) else S[nm][1:]
    def f(d, c):
        try: return float(d[c])
        except (KeyError, ValueError, TypeError): return None
    conds = {}
    for d in tab('mechanical data'):
        c = f(d, 'A')
        if c is None: continue
        r = conds.setdefault(int(c), dict(T=f(d, 'B'), h=f(d, 'C'), w=f(d, 'D'), v=f(d, 'E'), s=[], bw=[], Tm=[], Tb=[], Ti=[]))
        if f(d, 'K') is not None: r['s'].append(f(d, 'K'))
    for d in tab('Wbond + P raw data'):
        c = f(d, 'A'); c = int(c) if c is not None else None
        if c not in conds: continue
        for k, col in (('bw', 'H'), ('Tm', 'L'), ('Tb', 'M'), ('Ti', 'N')):
            if f(d, col) is not None: conds[c][k].append(f(d, col))
    for c, r in conds.items():
        for k in ('s', 'bw', 'Tm', 'Tb', 'Ti'): r[k] = mean(r[k])
        tl = P / (r['v'] / 60.0)
        dts, Ts = history(r['w'], r['h'], r['bw'], r['Tm'], r['Tb'], r['Ti'], tl, hconv)
        r['I'] = healing_integral(dts, Ts, 200.0); r['Tpeak'] = Ts.max(); r['tl'] = tl
        r['t_above'] = dts[(Ts.mean(1) > TG)].sum(); r['Tsub'] = history.tsub
    global EXPORT; EXPORT = conds
    if os.environ.get('EXPORT'): export(os.environ['EXPORT'])
    # calibration: s_inf, t_r(200C) from conditions 1 and 12
    def D(r, tr): return np.minimum(1.0, (r['I'] / tr) ** 0.25).mean()
    def pred(r, tr, sinf): return sinf * r['bw'] / r['w'] * D(r, tr)
    c1, c12 = conds[1], conds[12]
    want = c12['s'] / c1['s']
    ratio = lambda tr: (c12['bw'] / c12['w'] * D(c12, tr)) / (c1['bw'] / c1['w'] * D(c1, tr))
    lo, hi = -6.0, 6.0  # log10 t_r(200 C) in seconds; ratio falls as t_r grows
    if not (ratio(10 ** hi) <= want <= ratio(10 ** lo)): print('calibration not reachable', ratio(10 ** lo), ratio(10 ** hi), want)
    for _ in range(100):
        m = 0.5 * (lo + hi)
        if ratio(10 ** m) > want: lo = m
        else: hi = m
    tr = 10 ** (0.5 * (lo + hi)); sinf = c1['s'] / (c1['bw'] / c1['w'] * D(c1, tr))
    s1 = c1['s'] / (c1['bw'] / c1['w'])
    print(f'perimeter {P:.0f} mm, h {hconv:g} W/m2K: t_r(200 C) = {tr:.3g} s, s_inf = {sinf:.2f} MPa')
    held = [c for c in conds if c not in (1, 12, 15, 16)]
    def rank(a):
        o = sorted(range(len(a)), key=lambda i: a[i]); out = [0.0] * len(a); i = 0
        while i < len(o):
            j = i
            while j + 1 < len(o) and a[o[j + 1]] == a[o[i]]: j += 1
            for k in range(i, j + 1): out[o[k]] = (i + j) / 2
            i = j + 1
        return out
    def rho(a, b):
        a, b = rank(a), rank(b); ma, mb = mean(a), mean(b)
        den = math.sqrt(sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b))
        return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / den if den else float('nan')
    def score(nm, fn):
        p = [fn(conds[c]) for c in held]; o = [conds[c]['s'] for c in held]
        e = math.sqrt(mean((x - y) ** 2 for x, y in zip(p, o))) / mean(o)
        print(f'  {nm:28s} n={len(p):2d} rel RMS {100 * e:5.1f}%  bias {100 * (mean(p) / mean(o) - 1):+5.1f}%  rho {rho(p, o):+.2f}')
    score('constant (cond 1)', lambda r: c1['s'])
    score('contact only', lambda r: s1 * r['bw'] / r['w'])
    score('contact x healing', lambda r: pred(r, tr, sinf))
    print('cond     T  Tmelt    h     w     v  layer_s  T_if_peak  t>Tg_s   D     meas    contact  healing')
    for c in sorted(conds):
        r = conds[c]; tag = ' CAL' if c in (1, 12) else (' seen' if c in (15, 16) else '')
        print(f"{c:4d} {r['T']:5.0f} {r['Tm']:6.1f} {r['h']:5.2f} {r['w']:5.2f} {r['v']:5.0f} {r['tl']:7.1f} {r['Tpeak']:9.1f} {r['t_above']:7.2f} {D(r, tr):5.2f} {r['s']:7.2f} {s1 * r['bw'] / r['w']:8.2f} {pred(r, tr, sinf):8.2f}{tag}")

def export(path):
    import json
    json.dump([dict(cond=c, **{k: (float(v) if not isinstance(v, (list, np.ndarray)) else None) for k, v in r.items() if k in ('T','h','w','v','s','bw','Tm','Tb','Ti','tl','Tsub')}) for c, r in sorted(EXPORT.items())], open(path, 'w'), indent=1)

if __name__ == '__main__':
    main()
