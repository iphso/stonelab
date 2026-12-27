#!/usr/bin/env python3
"""Rung 22 OpenFOAM post-processing, reported as run_ubend.ts reports it: RMS of W / W_B and of the
secondary velocity (V radial, U spanwise toward the symmetry plane) at the 280 measured points, per
station, and the loss K between 1 D upstream and 1 D downstream (mean of 200 probes per section).
    python3 post.py <case dir>"""
import glob, json, math, os, re, sys

case = sys.argv[1]
cfg = json.load(open(f"{case}/case.json"))
here = os.path.dirname(os.path.abspath(__file__))
Wb = cfg["Wb"]


def rows(path):
    return [list(map(float, l.split())) for l in open(path) if l.strip() and (l.strip()[0].isdigit() or l.strip()[0] in "-.")]


def last(path):
    return [l for l in open(path) if l.strip() and not l.startswith("#")][-1]


row = last(sorted(glob.glob(f"{case}/postProcessing/probesU/*/U"))[-1])
vecs = [tuple(map(float, v.split())) for v in re.findall(r"\(([^()]*)\)", row)]
it = int(float(row.split()[0]))
q, out, sw, ss, n, wvu = 0, [], 0.0, 0.0, 0, []
for psi in (0, 45, 90, 135, 180):
    eW = eS = mx = 0.0
    data = rows(os.path.join(here, "..", "data", f"sqd-vel-{psi:03d}.dat"))
    phi = math.radians(90 - psi)
    for xD, yD, We, Ve, Ue in data:
        u = vecs[q]; q += 1
        Wo = (u[0] * math.sin(phi) - u[1] * math.cos(phi)) / Wb
        Vo = (u[0] * math.cos(phi) + u[1] * math.sin(phi)) / Wb
        Uo = -u[2] / Wb
        wvu.append((Wo, Vo, Uo))
        eW += (Wo - We) ** 2; eS += (Vo - Ve) ** 2 + (Uo - Ue) ** 2; mx = max(mx, abs(Wo - We))
    m = len(data)
    sw += eW; ss += eS; n += m
    out.append(f"  Psi {psi:3d}: RMS W {math.sqrt(eW / m):.3f} (max {mx:.3f})  RMS V,U {math.sqrt(eS / (2 * m)):.3f}  ({m} pts)")
pv = list(map(float, last(sorted(glob.glob(f"{case}/postProcessing/probesP/*/p"))[-1]).split()[1:]))
K = (sum(pv[:200]) / 200 - sum(pv[200:]) / 200) / (0.5 * Wb * Wb)  # kinematic p
log = open(f"{case}/log.simpleFoam").read()
ex = re.findall(r"ExecutionTime = ([\d.]+) s", log)
print(json.dumps({"case": os.path.basename(case.rstrip("/")), "n": cfg["n"], "inlet": cfg["inlet"], "cells": cfg["cells"], "iters": it,
                  "converged": "SIMPLE solution converged" in log, "s": float(ex[-1]) if ex else None,
                  "rmsW": round(math.sqrt(sw / n), 4), "rmsSec": round(math.sqrt(ss / (2 * n)), 4), "K": round(K, 3)}))
print("\n".join(out))
json.dump({"K": K, "wvu": wvu}, open(f"{case}/wvu.json", "w"))  # for code-to-code comparison (cmp.py)
