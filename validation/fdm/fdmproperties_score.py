"""Score frozen FDMProperties predictions. Protocol fixed before reading any modulus:
modulus = least-squares slope of tensile stress against strain over 0.05-0.25 % strain, per specimen;
unannealed series only; bulk modulus calibrated on series A (one scalar per model); D, G, N45, N60, N90 held out.
Seen beforehand: 'theta=10 extremely similar to theta=0', 'annealing did not significantly affect modulus',
and void densities 0.2198 (test 1) and 0.0909 (test 2). python3 -I fdmproperties_score.py data.zip predictions.json"""
import sys, json, zipfile, csv, io, math, itertools
z = zipfile.ZipFile(sys.argv[1]); pred = {r['id']: r for r in json.load(open(sys.argv[2]))}
lab = {'A': 'A', 'D': 'D', 'G': 'G', '45N': 'N45', '60N': 'N60', '90N': 'N90'}
E = {v: [] for v in lab.values()}; skipped = []
for t, n in ((1, 27), (2, 21)):
    for k in range(1, n + 1):
        rows = list(csv.reader(io.StringIO(z.read(f'Data/TensileTest{t}/Specimen_RawData_{k}.csv').decode('latin1'))))
        name = next(r[1] for r in rows if r and r[0] == 'Specimen label').replace('ID. ', '')
        s = lab.get(name[:-1])
        if s is None: continue
        i = next(j for j, r in enumerate(rows) if r and r[0] == 'Cross Head Speed')
        pts = []
        for r in rows[i + 2:]:
            try: pts.append((float(r[5].replace(',', '')) / 100, float(r[4].replace(',', ''))))
            except (ValueError, IndexError): pass
        # up to peak stress only
        pk = max(range(len(pts)), key=lambda j: pts[j][1]); w = [p for p in pts[:pk + 1] if 5e-4 <= p[0] <= 2.5e-3]
        if len(w) < 5: skipped.append((name, len(w))); continue
        mx = sum(p[0] for p in w) / len(w); my = sum(p[1] for p in w) / len(w)
        E[s].append(sum((a - mx) * (b - my) for a, b in w) / sum((a - mx) ** 2 for a, _ in w))
st = {}
for s, v in E.items():
    m = sum(v) / len(v); sd = math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1)) if len(v) > 1 else float('nan')
    st[s] = (m, sd, len(v)); print(f'{s:4s} n={len(v)} E={m:7.1f} MPa sd={sd:6.1f}', [round(x) for x in v])
print('skipped', skipped)
held = ['D', 'G', 'N45', 'N60', 'N90']
for mod in ('constant', 'massOnly', 'closed', 'closedPrinted', 'pipeline', 'pipelinePrinted'):
    c = st['A'][0] / pred['A'][mod]; p = {s: c * pred[s][mod] for s in held}
    err = {s: p[s] / st[s][0] - 1 for s in held}
    right = tot = 0
    for a, b in itertools.combinations(['A'] + held, 2):
        d = st[a][0] - st[b][0]; se = math.sqrt(st[a][1] ** 2 / st[a][2] + st[b][1] ** 2 / st[b][2])
        if not abs(d) > 2 * se: continue
        q = pred[a][mod] - pred[b][mod]; tot += 1; right += (q * d > 0)
    print(f'{mod:16s} RMS {100*math.sqrt(sum(e*e for e in err.values())/5):5.1f}%  resolved pairs ordered {right}/{tot} ', {s: f'{100*e:+.1f}%' for s, e in err.items()})
