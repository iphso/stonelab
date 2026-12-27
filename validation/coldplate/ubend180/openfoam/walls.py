#!/usr/bin/env python3
"""Rung 22 diagnostic: OpenFOAM's wall shear per wall (inner, outer curved; top flat) and sector (inlet
duct -2 D..0, bend Psi 0-45 ... 135-180, outlet duct 0..-2 D), area-weighted Cf = |tau_w| / (W_B^2 / 2),
as run_ubend.ts WALLTAU=1 reports ours. Needs, in the latest time: wallShearStress
(`simpleFoam -postProcess -latestTime -func wallShearStress`) and C (writeCellCentres).
Face areas from the blockMesh spacing (uniform per block).
    python3 walls.py <case dir>"""
import json, math, os, re, sys

case = sys.argv[1]
cfg = json.load(open(f"{case}/case.json"))
D, Wb, L, n = cfg["D"], cfg["Wb"], cfg["L"], cfg["n"]
ri, ro, Hs = 2.857 * D, 3.857 * D, D / 2
Rc = 0.5 * (ri + ro)
t = sorted((d for d in os.listdir(case) if re.fullmatch(r"[\d.]+", d) and d != "0"), key=float)[-1]


def bfield(name, patch="walls"):
    s = open(f"{case}/{t}/{name}").read()
    i = s.index(patch, s.index("boundaryField"))
    m = re.search(r"nonuniform List<vector>\s*(\d+)\s*\(", s[i:])
    body = s[i + m.end():]
    return [tuple(map(float, x.split())) for x in re.findall(r"\(([^()]*)\)", body[: body.index("\n)")])][: int(m.group(1))]


tau, C = bfield("wallShearStress"), bfield("C")
nG, nZ = n, n // 2
nUp = round(L / (2 * D / n))
nB = round((math.pi / 2) * Rc / (D / n))
dth, dz, dr, dl = (math.pi / 2) / nB, Hs / nZ, D / nG, L / nUp
acc = {}
for (x, y, z), tw in zip(C, tau):
    x, y, z = x * 1e3, y * 1e3, z * 1e3
    if x < 0:
        if x < -2 * D:
            continue
        sec = "a inlet duct" if y > 0 else "z outlet duct"
    else:
        s4 = min(3, int((90 - math.degrees(math.atan2(y, x))) // 45))
        sec = f"bend {s4 * 45}-{(s4 + 1) * 45}"
    r = math.hypot(x, y)
    if abs(z - Hs) < 1e-6 * D:
        wall, A = "top", (dl * dr if x < 0 else r * dth * dr)
    else:
        if x < 0:
            wall = "inner" if abs(abs(y) - ri) < abs(abs(y) - ro) else "outer"
            A = dl * dz
        else:
            wall = "inner" if r < Rc else "outer"
            A = r * dth * dz
    a = acc.setdefault(f"{sec} {wall}", [0.0, 0.0])
    a[0] += math.sqrt(tw[0] ** 2 + tw[1] ** 2 + tw[2] ** 2) * A * 1e-6
    a[1] += A * 1e-6
q = 0.5 * Wb * Wb
for k in sorted(acc):
    print(f"wall {k:22s} Cf {acc[k][0] / acc[k][1] / q:.5f}  area {acc[k][1] * 1e4:.1f} cm2")
