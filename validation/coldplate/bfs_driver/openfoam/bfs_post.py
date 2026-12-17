#!/usr/bin/env python3
"""Reattachment and lower-wall Cf from an OpenFOAM run of the TMR backward-facing step (README in this
directory), against the experiment, NASA CFL3D SST and this solver's result_scale*.json.

    python3 bfs_post.py <case dir> [Uref]
Reads the latest postProcessing/wall/<iter>/wallShearStress_lower.raw (x y z tau_x tau_y tau_z; the
lower wall is z = 0 downstream, z = 1 upstream). Cf = -tau_x / (0.5 Uref^2) (OpenFOAM's
wallShearStress is the stress on the wall's fluid side, so its sign is opposite to the wall shear).
Uref: the centre-channel speed at x/H -4 (default: postProcessing/probes, else 1).
"""
import glob, json, os, sys

case = sys.argv[1]
here = os.path.dirname(os.path.abspath(__file__))
up = os.path.dirname(here)
dirs = sorted(glob.glob(f"{case}/postProcessing/wall/*/"), key=lambda d: float(os.path.basename(d.rstrip("/"))))
last = dirs[-1]
Uref = float(sys.argv[2]) if len(sys.argv) > 2 else None
if Uref is None:
    pr = glob.glob(f"{case}/postProcessing/probes/*/U")
    if pr:
        line = [l for l in open(sorted(pr)[-1]) if not l.startswith("#")][-1]
        Uref = float(line.split()[1].strip("("))
    else:
        Uref = 1.0
pts = []
for line in open(f"{last}/wallShearStress_lower.raw"):
    if line.startswith("#"):
        continue
    x, y, z, tx, ty, tz = map(float, line.split())
    lower = (x > 0 and z < 1e-6) or (x < 0 and abs(z - 1) < 1e-6)
    if lower:
        pts.append((x, -tx / (0.5 * Uref ** 2)))
pts.sort()

def interp(xq):
    for (x0, c0), (x1, c1) in zip(pts, pts[1:]):
        if x0 <= xq <= x1:
            return c0 + (c1 - c0) * (xq - x0) / (x1 - x0)
    return float("nan")

# Reattachment: last sign change from negative to positive downstream of the step.
xr = None
for (x0, c0), (x1, c1) in zip(pts, pts[1:]):
    if x0 > 0.5 and c0 < 0 <= c1:
        xr = x0 + (x1 - x0) * (-c0) / (c1 - c0)
        break
exp = [tuple(map(float, l.split()[:3])) for l in open(f"{up}/cf.exp.dat") if l.strip() and l.strip()[0] in "-0123456789."]
cfl = [tuple(map(float, l.split()[:2])) for l in open(f"{up}/backstep_cfl3d_cf_sst.dat") if l.strip() and l.strip()[0] in "-0123456789."]
def cflAt(xq):
    for (x0, c0), (x1, c1) in zip(cfl, cfl[1:]):
        if x0 <= xq <= x1:
            return c0 + (c1 - c0) * (xq - x0) / (x1 - x0)
    return float("nan")
ours = {}
for s in ("1", "1.5", "2"):
    p = f"{up}/result_scale{s}.json"
    if os.path.exists(p):
        ours[s] = json.load(open(p))
print(f"iteration {os.path.basename(last.rstrip('/'))}, Uref {Uref:.4f}; reattachment x/H {xr:.3f} (exp 6.26 +- 0.10, CFL3D SST 6.54; this solver "
      + ", ".join(f"scale {s} {d['xr']:.3f}" for s, d in ours.items()) + ")")
print("x/H     OpenFOAM  CFL3D    exp (+-)        [Cf x 1e3]")
for x, c, e in exp:
    print(f"{x:6.2f}  {interp(x)*1e3:7.3f}  {cflAt(x)*1e3:7.3f}  {c*1e3:5.2f} ({e*1e3:.2f})")
