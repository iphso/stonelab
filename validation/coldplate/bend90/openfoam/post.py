#!/usr/bin/env python3
"""Rung 21 OpenFOAM post-processing: streamwise U / V_b at the measured points (probesU, cellPoint)
against NASA CR-3367 Table I, per station as run_bend.ts reports it, and the loss coefficient between
x_H = -0.5 and +2.5.   python3 post.py <case dir>"""
import glob, json, math, os, re, sys

case = sys.argv[1]
cfg = json.load(open(f"{case}/case.json"))
here = os.path.dirname(os.path.abspath(__file__))
turb = cfg.get("re", 790) > 2300
data = json.load(open(os.path.join(here, "..", "data", "turbulent_re40000.json" if turb else "laminar_re790_U.json")))
for st in data["stations"]:
    st["U"] = {g: (v if isinstance(v[0], list) else [[data["span"][q], e] for q, e in enumerate(v) if e is not None]) for g, v in st["U"].items()}
Vb, D = cfg["Vb"], cfg["D"]


def last_row(path):
    rows = [l for l in open(path) if l.strip() and not l.startswith("#")]
    return rows[-1]


f = sorted(glob.glob(f"{case}/postProcessing/probesU/*/U"))[-1]
row = last_row(f)
vecs = [tuple(map(float, v.split())) for v in re.findall(r"\(([^()]*)\)", row)]
it = int(float(row.split()[0]))
q = 0
tot, nt, out = 0.0, 0, []
for st in data["stations"]:
    se, n, mx, qe, qo = 0.0, 0, 0.0, 0.0, 0.0
    for g, vals in st["U"].items():
        for s, e in vals:
            u = vecs[q]; q += 1
            if st["kind"] == "up":
                U = u[0]
            elif st["kind"] == "down":
                U = -u[1]
            else:
                phi = math.radians(90 - st["x"])
                U = u[0] * math.sin(phi) - u[1] * math.cos(phi)
            U /= Vb
            d = round(U, 3) - e
            se += d * d; n += 1; mx = max(mx, abs(d)); qe += e; qo += U
    tot += se; nt += n
    out.append(f"  {st['station']:<11} RMS(U/Vb) {math.sqrt(se / n):.3f}  max |dU| {mx:.3f}  ({n} pts)  point-sum exp/ours {qe / qo:.3f}")


def fv(name):
    p = sorted(glob.glob(f"{case}/postProcessing/{name}/*/surfaceFieldValue.dat"))[-1]
    return float(last_row(p).split()[-1])


dpK = (fv("pUp") - fv("pDn")) / (0.5 * Vb * Vb)  # kinematic p
log = open(f"{case}/log.simpleFoam").read()
conv = "SIMPLE solution converged" in log
ex = re.findall(r"ExecutionTime = ([\d.]+) s", log)
print(json.dumps({"case": os.path.basename(case.rstrip("/")), "h": cfg["h"], "cells": cfg["cells"], "iters": it, "converged": conv, "s": float(ex[-1]) if ex else None, "rmsU": round(math.sqrt(tot / nt), 4), "dpK": round(dpK, 3)}))
print("\n".join(out))
if turb:
    pf = sorted(glob.glob(f"{case}/postProcessing/probesP/*/p"))[-1]
    pv = list(map(float, last_row(pf).split()[1:]))
    q, se, n, ref = 0, 0.0, 0, None
    for w in data["wallPressure"]:
        row = []
        for gg, sp, e in w["Cp"]:
            if ref is None:
                ref = pv[q]
            o = (pv[q] - ref) / (0.5 * Vb * Vb); q += 1
            row.append(f"{gg}: {e:.3f}/{o:.3f}"); se += (o - e) ** 2; n += 1
        print(f"  wall Cp theta {w['theta']}: " + "  ".join(row) + "  (gap: exp/OpenFOAM)")
    print(f"  wall Cp RMS {math.sqrt(se / n):.3f} ({n} taps)")
