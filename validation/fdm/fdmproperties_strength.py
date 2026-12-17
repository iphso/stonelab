"""Score frozen FDMProperties strength predictions. Protocol fixed before reading any breaking stress:
strength = maximum tensile stress of a specimen; unannealed series; two numbers calibrated, the scale on A (0 deg)
and the weld ratio on G (90 deg, same void fraction) by interpolating the prediction ladder; D (10), N45, N60, N90
held out. Shear over tensile strength 1/sqrt(3) and the 36 MPa-scale E, Gc are assumed, not fitted.
Baselines: constant (A's); mass (A's, scaled by solid fraction); closed (quadratic criterion on the lamina, same
two calibrations). python3 -I fdmproperties_strength.py data.zip predictions.json"""
import sys, json, zipfile, csv, io, math, itertools
z = zipfile.ZipFile(sys.argv[1]); rows_ = json.load(open(sys.argv[2])); pred = {r['id']: r for r in rows_}
lab = {'A': 'A', 'D': 'D', 'G': 'G', '45N': 'N45', '60N': 'N60', '90N': 'N90'}; X = {v: [] for v in lab.values()}
for t, n in ((1, 27), (2, 21)):
    for k in range(1, n + 1):
        rows = list(csv.reader(io.StringIO(z.read(f'Data/TensileTest{t}/Specimen_RawData_{k}.csv').decode('latin1'))))
        name = next(r[1] for r in rows if r and r[0] == 'Specimen label').replace('ID. ', ''); s = lab.get(name[:-1])
        if s is None: continue
        i = next(j for j, r in enumerate(rows) if r and r[0] == 'Cross Head Speed'); v = []
        for r in rows[i + 2:]:
            try: v.append(float(r[4].replace(',', '')))
            except (ValueError, IndexError): pass
        if len(v) > 5: X[s].append(max(v))
st = {}
for s, v in X.items():
    m = sum(v) / len(v); sd = math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1)); st[s] = (m, sd, len(v)); print(f'{s:4s} n={len(v)} strength={m:6.2f} MPa sd={sd:5.2f}', [round(x, 1) for x in v])
W = sorted(float(w) for w in rows_[0]['peaks'])
def at(s, w):
    p = {float(k): v for k, v in pred[s]['peaks'].items()}
    for a, b in zip(W, W[1:]):
        if w <= b: return p[a] + (p[b] - p[a]) * (w - a) / (b - a)
    return p[W[-1]]
ang = {'A': 0, 'D': 10, 'G': 90, 'N45': 45, 'N60': 60, 'N90': 90}
def closed(s, w):
    a = math.radians(ang[s]); r = pred[s]['rho']; f, g = 1 - r, (1 - math.sqrt(r)) * w; c, n = math.cos(a), math.sin(a)
    return min(f / max(1e-9, math.hypot(c * c, math.sqrt(3) * n * c)), g / max(1e-9, math.hypot(n * n, math.sqrt(3) * n * c)))
def fit(f):
    want = st['G'][0] / st['A'][0]; best = min((abs(f('G', w) / f('A', w) - want), w) for w in [W[0] + i * (W[-1] - W[0]) / 2000 for i in range(2001)]); return best[1], st['A'][0] / f('A', best[1]), best[0]
held = ['D', 'N45', 'N60', 'N90']; models = {'constant': lambda s: st['A'][0], 'mass': lambda s: st['A'][0] * (1 - pred[s]['rho']) / (1 - pred['A']['rho'])}
for nm, f in (('closed', closed), ('fracture', at)):
    w, k, miss = fit(f); print(f'{nm}: weld {w:.3f} scale {k:.3f} calibration miss {miss:.4f}'); models[nm] = (lambda f, w, k: lambda s: k * f(s, w))(f, w, k)
for nm, f in models.items():
    err = {s: f(s) / st[s][0] - 1 for s in held}; right = tot = 0
    for a, b in itertools.combinations(list(X), 2):
        d = st[a][0] - st[b][0]; se = math.sqrt(st[a][1] ** 2 / st[a][2] + st[b][1] ** 2 / st[b][2])
        if abs(d) <= 2 * se or {a, b} == {'A', 'G'}: continue
        tot += 1; right += (f(a) - f(b)) * d > 0
    print(f'{nm:9s} held-out RMS {100 * math.sqrt(sum(e * e for e in err.values()) / len(err)):5.1f}%  resolved pairs ordered {right}/{tot}', {s: f'{100 * e:+.0f}%' for s, e in err.items()})
