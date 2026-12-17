#!/usr/bin/env python3
"""Channel flow fractions sigma_k = Q_k / mean(Q) from an OpenFOAM case made by make_case.py, against
the PIV and the authors' Fluent results (fig6a.json / fig6b.json one directory up).

    python3 fractions.py <case dir> [a|b] [--history]     (a: 0.18 L/min, b: 1.8 L/min; default b)
--history prints sigma every 500 iterations (convergence of the split); otherwise the last sample and,
with averaging, the mean over the last quarter of the samples (for a run that does not settle).
"""
import glob, json, os, sys

case = sys.argv[1]
fig = sys.argv[2] if len(sys.argv) > 2 and sys.argv[2] in "ab" else "b"
hist = "--history" in sys.argv

def series(k):
    rows = []
    for f in sorted(glob.glob(f"{case}/postProcessing/ch{k}/*/surfaceFieldValue*.dat")):
        for line in open(f):
            if line.startswith("#") or not line.strip():
                continue
            t, v = line.split()[:2]
            rows.append((float(t), float(v)))
    return dict(rows)

s = [series(k) for k in range(1, 16)]
times = sorted(set.intersection(*[set(d) for d in s]))
if not times:
    sys.exit("no samples yet")

def sig(t):
    q = [abs(d[t]) for d in s]
    m = sum(q) / len(q)
    return [v / m for v in q]

here = os.path.dirname(os.path.abspath(__file__))
ref = json.load(open(f"{here}/../fig6{fig}.json"))
def pick(*names):
    for n in names:
        for key in (n, n.lower()):
            if key in ref:
                return ref[key]
    return None
piv = pick("piv", "PIV", "exp")
cfd = pick("authors_cfd", "cfd")

if hist:
    for t in times:
        if t % 500 == 0 or t == times[-1]:
            print(f"{t:7.0f} " + " ".join(f"{v:5.2f}" for v in sig(t)))
    sys.exit()

last = sig(times[-1])
tail = times[len(times) * 3 // 4:]
mean = [sum(sig(t)[k] for t in tail) / len(tail) for k in range(15)]
spread = [max(sig(t)[k] for t in tail) - min(sig(t)[k] for t in tail) for k in range(15)]
print(f"iterations {times[-1]:.0f}; last-quarter mean over {len(tail)} samples (max spread {max(spread):.3f})")
print("ch   PIV   Fluent  OpenFOAM")
for k in range(15):
    p = piv[k] if piv else float("nan")
    c = cfd[k] if cfd else float("nan")
    print(f"{k+1:2d} {p:5.2f}  {c:5.2f}   {mean[k]:5.3f}")
if piv:
    rms = (sum((mean[k] - piv[k]) ** 2 for k in range(15)) / 15) ** 0.5
    print(f"RMS vs PIV {rms:.3f}")
