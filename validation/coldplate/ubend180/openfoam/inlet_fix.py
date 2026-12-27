#!/usr/bin/env python3
"""Write the inlet velocity of a make_case.py case as fixed face values at OpenFOAM's own inlet face
centres, from exactly the profile run_ubend.ts applies (the data table's bilinear interpolant scaled to
W_B, or the laminar series profile). timeVaryingMappedFixedValue's planarInterpolation came out 3% low
in flow rate on the laminar profile (and 0.4-1% high on the data table), enough to bias a loss comparison.
Run after blockMesh and `postProcess -time 0 -func writeCellCentres`:
    python3 inlet_fix.py <case dir>"""
import json, math, os, re, sys

case = sys.argv[1]
cfg = json.load(open(f"{case}/case.json"))
D, Wb = cfg["D"], cfg["Wb"]
ri, Hs = 2.857 * D, D / 2
here = os.path.dirname(os.path.abspath(__file__))


def rows(path):
    return [list(map(float, l.split())) for l in open(path) if l.strip() and (l.strip()[0].isdigit() or l.strip()[0] in "-.")]


if cfg["inlet"] == "data":
    inl = rows(os.path.join(here, "..", "data", "inlet-data.dat"))
    ixs, iys = sorted({r[0] for r in inl}), sorted({r[1] for r in inl})
    W = {(r[0], r[1]): r[4] for r in inl}

    def bil(xm, ym):
        def f(c, v):
            i = 0
            while i < len(c) - 2 and c[i + 1] < v:
                i += 1
            return i, max(0.0, min(1.0, (v - c[i]) / (c[i + 1] - c[i])))
        i, a = f(ixs, xm)
        j, b = f(iys, ym)
        g = lambda p, q: W[(ixs[p], iys[q])]
        return (1 - a) * (1 - b) * g(i, j) + a * (1 - b) * g(i + 1, j) + (1 - a) * b * g(i, j + 1) + a * b * g(i + 1, j + 1)

    NQ = 60
    m = sum(bil((p + 0.5) / NQ * Hs * 1e-3, (q + 0.5) / NQ * D * 1e-3) for p in range(NQ) for q in range(NQ)) / NQ ** 2
    prof = lambda y, z: Wb * bil(Hs * 1e-3 - z, y - ri * 1e-3) / m  # y, z in m
elif cfg["inlet"] == "lam":
    def lam(Y, Z):
        return sum((-1) ** ((n - 1) // 2) / n ** 3 * (1 - math.cosh(n * math.pi * Z) / math.cosh(n * math.pi / 2)) * math.cos(n * math.pi * Y) for n in range(1, 60, 2))
    NQ = 80
    m = sum(lam(-0.5 + (p + 0.5) / NQ, -0.5 + (q + 0.5) / NQ) for p in range(NQ) for q in range(NQ)) / NQ ** 2
    prof = lambda y, z: Wb * lam((y * 1e3 - ri) / D - 0.5, z * 1e3 / D) / m
else:
    sys.exit("uniform inlet: nothing to do")

s = open(f"{case}/0/C").read()
i = s.index("inlet", s.index("boundaryField"))
mm = re.search(r"nonuniform List<vector>\s*(\d+)\s*\(", s[i:])
body = s[i + mm.end():]
C = [tuple(map(float, x.split())) for x in re.findall(r"\(([^()]*)\)", body[: body.index("\n)")])][: int(mm.group(1))]
vals = [prof(c[1], c[2]) for c in C]
lst = "\n".join(f"({v:.9g} 0 0)" for v in vals)
u = open(f"{case}/0/U").read()
u = re.sub(r"inlet \{[^}]*\}", lambda _: f"inlet {{ type fixedValue; value nonuniform List<vector> {len(vals)}\n(\n{lst}\n);\n    }}", u, count=1)
open(f"{case}/0/U", "w").write(u)
print(f"{case}: {len(vals)} inlet faces, mean {sum(vals) / len(vals):.5f} (W_B {Wb})")
