#!/usr/bin/env python3
"""Rung 19 OpenFOAM post-processing: Cf from the meanVelocityForce gradient, centreline velocity,
secondary flow (max |(v, w)|, and the velocity along the corner diagonal towards the corner at
y = z = h/2), RMS of U/U_b - DNS along the wall bisector (z = h).  python3 post.py <case> <dns.dat>"""
import os, re, sys, json, math

case, dns = sys.argv[1], sys.argv[2]
log = open(f"{case}/log.simpleFoam").read()
G = float(re.findall(r"pressure gradient = ([-0-9.eE+]+)", log)[-1])
its = int(re.findall(r"^Time = (\d+)", log, re.M)[-1])
t = max((d for d in os.listdir(case) if re.fullmatch(r"[0-9.]+", d) and d != "0"), key=float)


def read(name):
    s = open(f"{case}/{t}/{name}").read()
    i = s.index("internalField")
    n = int(re.search(r"\n(\d+)\n\(", s[i:]).group(1))
    body = s[i:][s[i:].index("(") + 1:]
    vals = re.findall(r"\(([^()]*)\)", body)[:n]
    return [tuple(map(float, v.split())) for v in vals]


Cc, U = read("C"), read("U")
rows = [list(map(float, l.split())) for l in open(dns) if re.match(r"\s*-?\d", l) and "-  " not in l and len(l.split()) == 14]
rows_all = [l.split() for l in open(dns) if re.match(r"\s*-?\d", l)]
ut_ub = float(rows_all[0][2]) / float(rows_all[0][3])
CfDns = 2 * ut_ub**2
zmax = max(float(r[0]) for r in rows_all)
bis = sorted((1 + float(r[1]), float(r[2])) for r in rows_all if float(r[0]) == zmax)
# Ours: cells nearest the bisector z = h (last z row).
zs = sorted(set(round(c[2], 9) for c in Cc))
zl = zs[-1]
prof = sorted((c[1], u[0]) for c, u in zip(Cc, U) if round(c[2], 9) == zl)


def interp(y):
    if y <= prof[0][0]:
        return prof[0][1] * y / prof[0][0]
    for (y0, u0), (y1, u1) in zip(prof, prof[1:]):
        if y <= y1:
            return u0 + (y - y0) / (y1 - y0) * (u1 - u0)
    return prof[-1][1]


rms = math.sqrt(sum((interp(y) - u) ** 2 for y, u in bis if y > 0.05) / sum(1 for y, u in bis if y > 0.05))
sec = max(math.hypot(u[1], u[2]) for u in U)
cd = min(range(len(Cc)), key=lambda i: math.hypot(Cc[i][1] - 0.5, Cc[i][2] - 0.5))
diag = -(U[cd][1] + U[cd][2]) / math.sqrt(2)
uc = max(u[0] for u in U)
print(json.dumps({"case": case, "iters": its, "Cf": float(f"{G:.5g}"), "CfDns": float(f"{CfDns:.5g}"), "errCf": round((G / CfDns - 1) * 100, 2),
                  "Uc": round(uc, 4), "UcDns": round(bis[-1][1], 4), "bisectorRms": round(rms, 4), "secMax": float(f"{sec:.3g}"), "diag": float(f"{diag:.3g}")}))
