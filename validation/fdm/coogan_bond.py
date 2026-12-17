"""Coogan & Kazmer 2019 HIPS interlayer bonds (doi 10.17632/z3yfkxvkz5.2, CC BY 4.0; file not redistributed).
Usage: coogan_bond.py data.xlsx

FIXED BEFORE ANY OUTCOME COLUMN WAS READ (2026-11-29):
 G0  bond width = max(w - h, 0)            flat of the slicers' rounded-rectangle bead; no parameters
 G1  bond width = w                        perfect contact
 G2  bond width = mean of the calibration condition (constant baseline)
 S0  strength = s0 * G0 / w
 S1  strength = s0 * measured bond width / w    (contact only, contact measured)
 S2  strength = calibration condition's mean    (constant baseline)
 s0 from ONE condition: nearest (in normalized inputs) to the median inputs. All others are held out.
 Strength is read as load over gross road width; the load/strength area is printed to check that.
 The strengths at 200 C with w=0.35 and w=0.65 were quoted in a literature summary beforehand, so those
 conditions are dropped from the held-out scores. Score: per-condition means, relative RMS error, Spearman rho.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from xlsx_min import sheets
from statistics import mean, median
from math import sqrt
S = dict(sheets(sys.argv[1]))
def tab(n): return [d for k, d in S[n][1:]] if isinstance(S[n], list) else None
def f(d, c):
    try: return float(d[c])
    except (KeyError, ValueError): return None
mech, lay = tab('mechanical data'), tab('Wbond + P raw data')
conds = {}
for d in mech:
    c = f(d, 'A')
    if c is not None: conds.setdefault(c, dict(T=f(d,'B'), h=f(d,'C'), w=f(d,'D'), v=f(d,'E'), s=[], load=[], bw=[]))
for d in mech:
    c = f(d, 'A')
    if c is None: continue
    if f(d,'K') is not None: conds[c]['s'].append(f(d,'K'))
    if f(d,'J') is not None and f(d,'K'): conds[c]['load'].append(f(d,'J') / f(d,'K'))
for d in lay:
    c = f(d, 'A')
    if c in conds and f(d,'H') is not None: conds[c]['bw'].append(f(d,'H'))
keys = ['T','h','w','v']
rows = [x for x in conds.values()]
med = {k: median(r[k] for r in rows) for k in keys}
rng = {k: (max(r[k] for r in rows) - min(r[k] for r in rows)) or 1 for k in keys}
cal = min(conds, key=lambda c: (sum(((conds[c][k]-med[k])/rng[k])**2 for k in keys), c))
for c, r in conds.items():
    r['G0'], r['G1'] = max(r['w']-r['h'], 0), r['w']
    r['Sm'] = mean(r['s']) if r['s'] else None
    r['Bm'] = mean(r['bw']) if r['bw'] else None
C = conds[cal]
known = {c for c, r in conds.items() if r['T'] == 200 and r['w'] in (0.35, 0.65)}
def rank(a):
    o = sorted(range(len(a)), key=lambda i: a[i]); out = [0]*len(a); i = 0
    while i < len(o):
        j = i
        while j+1 < len(o) and a[o[j+1]] == a[o[i]]: j += 1
        for k in range(i, j+1): out[o[k]] = (i+j)/2
        i = j+1
    return out
def rho(a, b):
    a, b = rank(a), rank(b); ma, mb = mean(a), mean(b)
    den = sqrt(sum((x-ma)**2 for x in a)*sum((y-mb)**2 for y in b))
    return sum((x-ma)*(y-mb) for x, y in zip(a, b))/den if den else float('nan')
def score(name, pred, obs):
    P = [(pred(r), r[obs]) for c, r in conds.items() if c != cal and c not in known and r[obs] is not None and pred(r) is not None]
    e = sqrt(mean((p-o)**2 for p, o in P)) / mean(o for _, o in P)
    print(f'  {name:34s} n={len(P):2d}  rel RMS {100*e:6.1f}%  bias {100*(mean(p for p,_ in P)/mean(o for _,o in P)-1):+6.1f}%  rho {rho([p for p,_ in P],[o for _,o in P]):+.2f}')
print('conditions', len(conds), 'calibration', cal, {k: C[k] for k in keys}, 'dropped (already known)', sorted(known))
print('bond width (mm)')
score('G0 w-h', lambda r: r['G0'], 'Bm'); score('G1 w', lambda r: r['G1'], 'Bm'); score('G2 constant', lambda r: C['Bm'], 'Bm')
print('strength (MPa)')
s0 = C['Sm']/(C['G0']/C['w']) if C['G0'] else None
s1 = C['Sm']/(C['Bm']/C['w'])
print('  s0 from G0', s0, ' from measured bond', s1)
if s0: score('S0 s0 (w-h)/w', lambda r: s0*r['G0']/r['w'], 'Sm')
score('S1 s0 bond/w', lambda r: s1*r['Bm']/r['w'] if r['Bm'] is not None else None, 'Sm'); score('S2 constant', lambda r: C['Sm'], 'Sm')
print('cond    T     h     w      v   area/w   bond  w-h   strength(sd)  S1')
for c, r in sorted(conds.items()):
    sd = sqrt(sum((x-r['Sm'])**2 for x in r['s'])/max(1, len(r['s'])-1))
    print(f"{c:4.0f} {r['T']:6.0f} {r['h']:5.2f} {r['w']:5.2f} {r['v']:6.0f} {mean(r['load'])/r['w']:7.2f} {r['Bm'] if r['Bm'] is None else round(r['Bm'],3)} {r['w']-r['h']:6.2f} {r['Sm']:7.2f} ({sd:.2f}) {'' if r['Bm'] is None else round(s1*r['Bm']/r['w'],2)}{'  CAL' if c==cal else ''}{'  known' if c in known else ''}")
