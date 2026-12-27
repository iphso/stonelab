#!/usr/bin/env python3
"""Rung 22 code-to-code: our velocities (run_ubend.ts OUT json, rows[].ours) against OpenFOAM's probes
(post.py's wvu.json) at the 280 measured points, RMS / W_B per station, and the two loss coefficients.
    python3 cmp.py <ours.json> <OpenFOAM case dir>"""
import json, math, sys

ours = json.load(open(sys.argv[1]))
of = json.load(open(f"{sys.argv[2]}/wvu.json"))
q, tw, ts, n = 0, 0.0, 0.0, 0
for r in ours["rows"]:
    eW = eS = 0.0
    for o in r["ours"]:
        f = of["wvu"][q]; q += 1
        eW += (o[0] - f[0]) ** 2; eS += (o[1] - f[1]) ** 2 + (o[2] - f[2]) ** 2
    m = len(r["ours"])
    tw += eW; ts += eS; n += m
    print(f"  Psi {r['psi']:3d}: ours - OpenFOAM RMS W {math.sqrt(eW / m):.4f}  RMS V,U {math.sqrt(eS / (2 * m)):.4f}")
print(f"ALL {n} pts: RMS W {math.sqrt(tw / n):.4f}  RMS V,U {math.sqrt(ts / (2 * n)):.4f}   K ours {ours['K']:.4f}  OpenFOAM {of['K']:.4f}  ({100 * (ours['K'] / of['K'] - 1):+.1f}%)")
