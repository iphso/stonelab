# Python reference for the SST channel: src/stonelab/spray_sst.developed_pipe_sst (axisymmetric,
# fully developed, 1-D in r) made planar by swapping its ring areas / face areas / wall area for
# per-unit-width ones. Same wall-normal faces as the TS run (faces_*.json = coldplate axisFaces,
# y from the wall). Run from the StoneLab repo root: python3 validation/coldplate/sst_channel/python_reference.py
import inspect, json, os, sys
import numpy as np
sys.path.insert(0, "src")
import stonelab.spray_sst as S
src = inspect.getsource(S.developed_pipe_sst).replace("def developed_pipe_sst(", "def developed_channel_sst(")
for a, b in [("ring = np.pi * (rf[1:] ** 2 - rf[:-1] ** 2)", "ring = rf[1:] - rf[:-1]"),
             ("Af = 2 * np.pi * rf[1:-1]", "Af = np.ones(len(rf) - 2)"),
             ("2 * np.pi * R / yP", "1.0 / yP"),
             ("Gp = U * np.pi * R ** 2 / (un * ring).sum()", "Gp = U * R / (un * ring).sum()")]:
    assert a in src, a
    src = src.replace(a, b)
ns = dict(S.__dict__); exec(src, ns); f = ns["developed_channel_sst"]
h, U, rho, Re = 0.01, 1.0, 1000.0, 20000.0
nu = U * 2 * h / Re; mu = rho * nu; D = 0.073 * Re ** -0.25
here = os.path.dirname(os.path.abspath(__file__))
for fn in ("faces_ny60_b1.08.json", "faces_ny100_b1.05.json"):
    yf = np.array(json.load(open(os.path.join(here, fn))))
    rf = h - yf[::-1]; rc = 0.5 * (rf[1:] + rf[:-1])  # r from the centre plane, wall at r = h
    out = f(h, U, rc, rf, rho, mu); Cf = out[-2] / (0.5 * rho * U * U)
    print(fn, "Cf", round(Cf, 6), "E vs Dean %", round((Cf / D - 1) * 100, 2), "Uc/Ub", round(out[0][0] / U, 4), "nut_c/nu", round(out[1][0] / nu, 1))
