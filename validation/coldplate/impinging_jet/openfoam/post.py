#!/usr/bin/env python3
"""Rung 20 OpenFOAM post-processing: Nu(r/D) / Re^0.7 on the plate from the T patch values against the
measured data.   python3 post.py <case dir> <ij*-nuss.dat>   (needs postProcess -func writeCellCentres)"""
import json, math, os, re, sys

case, data = sys.argv[1], sys.argv[2]
cfg = json.load(open(f"{case}/case.json"))
t = max((d for d in os.listdir(case) if re.fullmatch(r"[0-9.e+-]+", d) and d != "0"), key=float)


def patch(name, field):
    s = open(f"{case}/{t}/{field}").read()
    i = s.index("boundaryField")
    j = s.index(name, i)
    blk = s[j:]
    m = re.search(r"value\s+nonuniform\s+List<(\w+)>\s*(\d+)\s*\(", blk)
    n = int(m.group(2))
    body = blk[m.end():]
    if m.group(1) == "vector":
        vals = [tuple(map(float, v.split())) for v in re.findall(r"\(([^()]*)\)", body)[:n]]
    else:
        vals = list(map(float, body.split(")")[0].split()))[:n]
    return vals


def internal(field):
    s = open(f"{case}/{t}/{field}").read()
    i = s.index("internalField")
    m = re.search(r"nonuniform\s+List<(\w+)>\s*(\d+)\s*\(", s[i:])
    n, body = int(m.group(2)), s[i:][m.end():]
    if m.group(1) == "vector":
        return [tuple(map(float, v.split())) for v in re.findall(r"\(([^()]*)\)", body)[:n]]
    return list(map(float, body.split(")")[0].split()))[:n]


# T_w of the fixedGradient plate = T_cell + (q / k) y_cell for the plate-adjacent cells (the lowest row).
Cc, T = internal("C"), internal("T")
g = cfg["q"] / cfg["k"]
ymin = min(c[1] for c in Cc)
rowc = [(c, Tc) for c, Tc in zip(Cc, T) if abs(c[1] - ymin) < 1e-12 * cfg["D"] + 1e-3 * ymin]
pts = sorted((c[0] / cfg["D"], cfg["q"] * cfg["D"] / (cfg["k"] * (Tc + g * c[1] - cfg["T0"])) / cfg["Re"] ** 0.7) for c, Tc in rowc)
exp = [tuple(map(float, l.split())) for l in open(data) if re.match(r"\s*[\d.]", l)]


def at(rd):
    if rd <= pts[0][0]:
        return pts[0][1]
    for (a, x), (b, y) in zip(pts, pts[1:]):
        if rd <= b:
            return x + (rd - a) / (b - a) * (y - x)
    return float("nan")


rows = [(rd, nu, at(rd)) for rd, nu in exp]
rms = (sum((o / e - 1) ** 2 for _, e, o in rows) / len(rows)) ** 0.5
log = open(f"{case}/log.simpleFoam").read()
its = int(re.findall(r"^Time = (\d+)", log, re.M)[-1])
print(json.dumps({"case": os.path.basename(case.rstrip("/")), "iters": its, "converged": "converged in" in log, "rmsPct": round(rms * 100, 1)}))
for rd, e, o in rows:
    print(f"  r/D {rd:.2f}: exp {e:.4f} OpenFOAM {o:.4f} ({(o / e - 1) * 100:+.1f}%)")

# Mean radial velocity profiles against Cooper et al. (ij{H/D}lr-{r/D*10}-sw-mu.dat next to the Nu file).
U = internal("U")
D, hd = cfg["D"], int(cfg["hd"])
Ub = cfg["Re"] * 1.5e-5 / D
xs = sorted(set(round(c[0], 12) for c in Cc))
for rd in (0.5, 1, 1.5, 2, 2.5, 3):
    f = os.path.join(os.path.dirname(data), f"ij{hd}lr-{round(rd * 10):02d}-sw-mu.dat")
    if not os.path.exists(f):
        continue
    pts = [tuple(map(float, l.split())) for l in open(f) if re.match(r"\s*[\d.]", l)]
    if not pts:
        continue
    x = min(xs, key=lambda v: abs(v - rd * D))
    prof = sorted((c[1] / D, u[0] / Ub) for c, u in zip(Cc, U) if round(c[0], 12) == x)

    def ui(y):
        if y <= prof[0][0]:
            return prof[0][1] * y / prof[0][0]
        for (a, p), (b, q) in zip(prof, prof[1:]):
            if y <= b:
                return p + (y - a) / (b - a) * (q - p)
        return float("nan")

    errs = [(ui(y) - u) ** 2 for y, u in pts if ui(y) == ui(y)]
    em = max(pts, key=lambda p: p[1])
    om = max((p for p in prof if p[0] < 0.5), key=lambda p: p[1])
    print(f"  profile r/D {rd}: RMS(U/Ub) {(sum(errs) / len(errs)) ** 0.5:.3f}; wall-jet peak exp {em[1]:.3f} at y/D {em[0]:.3f}, OpenFOAM {om[1]:.3f} at {om[0]:.3f}")

# Probes: the cell nearest (r/D, y/D): |U| / U_b, k / U_b^2, nut / nu.
kf, nutf = internal("k"), internal("nut")
for rd, yd in ((0, 1.5), (0, 1), (0, 0.5), (0, 0.2), (0, 0.05), (0.5, 0.05), (1, 0.03), (1.5, 0.03), (2, 0.03), (3, 0.04)):
    i = min(range(len(Cc)), key=lambda m: (Cc[m][0] / D - rd) ** 2 + (Cc[m][1] / D - yd) ** 2)
    print(f"  probe r/D {rd} y/D {yd}: |U|/Ub {math.hypot(U[i][0], U[i][1]) / Ub:.3f} k/Ub^2 {kf[i] / Ub / Ub:.2e} nut/nu {nutf[i] / 1.5e-5:.1f}")
