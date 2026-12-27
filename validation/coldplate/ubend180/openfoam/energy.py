#!/usr/bin/env python3
"""Rung 22 diagnostic: OpenFOAM's mechanical-energy budget between the loss planes (x = -D in both
ducts), as run_ubend.ts ENERGY=1 gives ours, in units of Q W_B^2 / 2 (kinematic):
  flux = net (p + |U|^2 / 2) U . S inflow through the two planes (face values interpolated linearly);
  wall = sum over wall faces of nu_eff,wall |U_P|^2 |S| / d_P (the wall-function shear's work; nu_eff,wall
         = nu + nut on the face, d_P the cell centre's distance to the face);
  visc = sum over internal faces of nu_eff,f |U_N - U_P|^2 |S| / |d_PN| (Laplacian-form dissipation);
  rest = flux - wall - visc (the convection scheme's numerical dissipation, and what the face sum misses).
Faces counted when their centre has x > -D. Needs U, p, nut in the latest time (ascii) and polyMesh.
    python3 energy.py <case dir>"""
import json, math, os, re, sys

case = sys.argv[1]
cfg = json.load(open(f"{case}/case.json"))
D, Wb = cfg["D"] * 1e-3, cfg["Wb"]
nu = Wb * D / cfg.get("re", 56690.0)
t = sorted((d for d in os.listdir(case) if re.fullmatch(r"[\d.]+", d) and d != "0"), key=float)[-1]
pm = f"{case}/constant/polyMesh"


def body(path):
    s = open(path).read()
    s = s[s.index("}", s.index("FoamFile")) + 1:]
    m = re.search(r"\n(\d+)\s*\n\(", s)
    return int(m.group(1)), s[m.end():]


n, b = body(f"{pm}/points")
P = [tuple(map(float, x.split())) for x in re.findall(r"\(([^()]*)\)", b[: b.index("\n)")])][:n]
n, b = body(f"{pm}/faces")
F = [list(map(int, x.split())) for x in re.findall(r"\d+\(([^()]*)\)", b)][:n]
n, b = body(f"{pm}/owner")
own = list(map(int, b[: b.index(")")].split()))[:n]
n, b = body(f"{pm}/neighbour")
nei = list(map(int, b[: b.index(")")].split()))[:n]
bnd = open(f"{pm}/boundary").read()
patches = {m.group(1): (int(m.group(3)), int(m.group(2))) for m in re.finditer(r"(\w+)\s*\{[^}]*?nFaces\s+(\d+);\s*startFace\s+(\d+);", bnd)}


def field(name):
    s = open(f"{case}/{t}/{name}").read()
    i = s.index("internalField")
    m = re.search(r"nonuniform List<(\w+)>\s*(\d+)\s*\(", s[i:])
    bd = s[i + m.end():]
    k = int(m.group(2))
    if m.group(1) == "vector":
        return [tuple(map(float, x.split())) for x in re.findall(r"\(([^()]*)\)", bd[: bd.index("\n)")])][:k], s
    return list(map(float, bd[: bd.index("\n)")].split()[:k])), s


U, _ = field("U")
p, _ = field("p")
C, _ = field("C")
if os.path.exists(f"{case}/{t}/nut"):
    nut, nuts = field("nut")
    # nut on the wall patch (nutkWallFunction values).
    i = nuts.index("walls", nuts.index("boundaryField"))
    m = re.search(r"value\s+nonuniform List<scalar>\s*(\d+)\s*\(", nuts[i:])
    nutW = list(map(float, nuts[i + m.end():][: nuts[i + m.end():].index(")")].split()))
else:  # laminar
    nut, nutW = [0.0] * len(p), [0.0] * 10 ** 7


def geo(f):
    pts = [P[q] for q in F[f]]
    cx = sum(a[0] for a in pts) / len(pts); cy = sum(a[1] for a in pts) / len(pts); cz = sum(a[2] for a in pts) / len(pts)
    sx = sy = sz = 0.0
    for a, bq in zip(pts, pts[1:] + pts[:1]):
        sx += (a[1] - cy) * (bq[2] - cz) - (a[2] - cz) * (bq[1] - cy)
        sy += (a[2] - cz) * (bq[0] - cx) - (a[0] - cx) * (bq[2] - cz)
        sz += (a[0] - cx) * (bq[1] - cy) - (a[1] - cy) * (bq[0] - cx)
    return (cx, cy, cz), (0.5 * sx, 0.5 * sy, 0.5 * sz)


d2 = lambda a, b: math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))
Pv = Pw = Pf = Qin = 0.0
for f in range(len(nei)):
    c, S = geo(f)
    o, q = own[f], nei[f]
    if c[0] > -D * (1 - 1e-9):
        A = math.sqrt(sum(s * s for s in S))
        nuF = nu + 0.5 * (nut[o] + nut[q])
        Pv += nuF * A / d2(C[o], C[q]) * sum((a - b2) ** 2 for a, b2 in zip(U[o], U[q]))
    if abs(c[0] + D) < 1e-6 * D:
        w = 0.5
        uf = tuple(w * (a + b2) for a, b2 in zip(U[o], U[q]))
        un = sum(a * s for a, s in zip(uf, S))
        # Flux into the region x > -D: owner on the x < -D side when S points to +x.
        sgn = 1 if C[o][0] < -D else -1
        Pf += sgn * (0.5 * (p[o] + p[q]) + 0.5 * sum(a * a for a in uf)) * un
        if sgn * un > 0:
            Qin += sgn * un
start, nW = patches["walls"]
for k in range(nW):
    f = start + k
    c, S = geo(f)
    if c[0] <= -D * (1 - 1e-9):
        continue
    A = math.sqrt(sum(s * s for s in S))
    o = own[f]
    dn = abs(sum((a - b2) * s for a, b2, s in zip(C[o], c, S))) / A
    Pw += (nu + nutW[k]) * A / dn * sum(a * a for a in U[o])
norm = Qin * 0.5 * Wb * Wb
print(f"energy (/ Q W_B^2/2): flux {Pf / norm:.4f}  wall {Pw / norm:.4f}  visc {Pv / norm:.4f}  rest {(Pf - Pw - Pv) / norm:.4f}  (Q {Qin / (Wb * D * D / 2):.4f} of W_B A)")
