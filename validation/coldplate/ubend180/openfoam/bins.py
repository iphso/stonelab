#!/usr/bin/env python3
"""Rung 22 diagnostic: OpenFOAM's fields in 0.25 D bins along the centreline path, as run_ubend.ts BINS=1:
volume means of p and |U|^2/2 (/ W_B^2/2), total-pressure loss from the first bin, nu_t / nu.
Needs the latest time's C and V (postProcess -func 'writeCellCentres' -func 'writeCellVolumes').
    python3 bins.py <case dir>"""
import glob, json, math, os, re, sys

case = sys.argv[1]
cfg = json.load(open(f"{case}/case.json"))
D, Wb = cfg["D"], cfg["Wb"]
ri, ro = 2.857 * D, 3.857 * D
Rc = 0.5 * (ri + ro)
nu = Wb * D * 1e-3 / cfg.get("re", 56690.0)
t = sorted((d for d in os.listdir(case) if re.fullmatch(r"[\d.]+", d) and d != "0"), key=float)[-1]


def field(name):
    s = open(f"{case}/{t}/{name}").read()
    i = s.index("internalField")
    m = re.search(r"nonuniform List<(\w+)>\s*(\d+)\s*\(", s[i:])
    body = s[i + m.end():]
    n = int(m.group(2))
    if m.group(1) == "vector":
        v = re.findall(r"\(([^()]*)\)", body[: body.index("\n)")])[:n]
        return [tuple(map(float, x.split())) for x in v]
    return list(map(float, body[: body.index("\n)")].split()[:n]))


C, V, U, p = field("C"), field("V"), field("U"), field("p")
nut = field("nut") if os.path.exists(f"{case}/{t}/nut") else [0.0] * len(p)  # laminar: none
bins = {}
for (x, y, _), v, u, pp, nt in zip(C, V, U, p, nut):
    x, y = x * 1e3, y * 1e3
    s = (x if y > 0 else math.pi * Rc - x) if x < 0 else (math.pi / 2 - math.atan2(y, x)) * Rc
    b = math.floor(s / (0.25 * D))
    a = bins.setdefault(b, [0.0, 0.0, 0.0, 0.0])
    a[0] += v; a[1] += v * pp; a[2] += v * 0.5 * (u[0] ** 2 + u[1] ** 2 + u[2] ** 2); a[3] += v * nt / nu
q = 0.5 * Wb * Wb
ref = None
for b in sorted(bins):
    a = bins[b]
    P, KE = a[1] / a[0] / q, a[2] / a[0] / q
    ref = P + KE if ref is None else ref
    print(f"s/D {b * 0.25:6.2f}  p {P:7.3f}  ke {KE:.3f}  p0loss {ref - P - KE:6.3f}  nut/nu {a[3] / a[0]:6.1f}")
