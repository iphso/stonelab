"""Reference values of stonelab.spray_tower's drop thermodynamics for the Solver3D port
(src/solver3d/thermo.ts):  PYTHONPATH=../../src python3 test/solver3d/make_thermo_fixtures.py"""
import json
from pathlib import Path

import numpy as np

from stonelab import spray_tower as st

rng = np.random.default_rng(7)
n = 40
a = 10 ** rng.uniform(-5.3, -3.0, n)          # 5 um .. 1 mm radius
q = rng.uniform(0, 0.4, n) * st.rayleigh_charge(a, 20.0) * rng.choice([-1, 1], n)
Tg = rng.uniform(5, 45, n)
Td = rng.uniform(5, 45, n)
w = st.w_sat(Tg) * rng.uniform(0.3, 1.02, n)
vrel = 10 ** rng.uniform(-3, 0.7, n)
rho_g = st.rho_dry(Tg, w) * (1 + w)
nu, sh = st.transfer_numbers(a, vrel, rho_g)
md, qc = st.drop_rates(a, q, Td, Tg, w, rho_g, nu, sh)
Twb = st.wet_bulb(a, q, Tg, w, rho_g, nu, sh)
nuA, shA, chi = st.film_as(a, q, vrel, rho_g, Td, Tg, w, nu, sh)
Bi = 10 ** rng.uniform(-2, 2, n)
out = dict(a=a, q=q, Tg=Tg, Td=Td, w=w, vrel=vrel, rho_g=rho_g, nu=nu, sh=sh, md=md, qc=qc, Twb=Twb,
           nuA=nuA, shA=shA, chi=chi, Bi=Bi, lag=st.conduction_lag(Bi), psat=st.p_sat(Tg), dpsat=st.dp_sat_dT(Tg),
           kt=st.kelvin_thomson(a, q, Td), rho_dry=st.rho_dry(Tg, w), Dv=st.vapor_diffusivity(Tg),
           d_bins=st.lognormal_bins(500e-6, 1.5, 5), terminal=st.terminal_velocity(a[:10]))

am = 10 ** rng.uniform(-6.3, -4.3, 20)
ac = 10 ** rng.uniform(-4.5, -3.0, 20)
vr = 10 ** rng.uniform(-2, 0.8, 20)
q2 = (rng.uniform(0, 0.3, 20) * st.rayleigh_charge(ac, 20.0)) ** 2
# the efficiency expression of SprayCFD._scavenge_rate (inline there)
stk = st.RHO_L * (2 * am) ** 2 * np.maximum(vr, 1e-3) / (18 * st.MU_G * 2 * ac)
e_imp = (stk / (stk + 0.25)) ** 2
kim = q2 * am ** 2 * st.cunningham(am) / (3 * np.pi ** 2 * st.EPS0 * st.MU_G * (2 * ac) ** 5 * np.maximum(vr, 1e-3))
e_sc = np.minimum(e_imp + np.minimum((15 * np.pi / 8 * kim) ** 0.4, 1.0), 1.0)
ustar = rng.uniform(0.02, 0.3, 20)
tau_p = st.RHO_L * (2 * am) ** 2 * st.cunningham(am) / (18 * st.MU_G)
tp = tau_p * ustar ** 2 / 1.6e-5
vd = np.minimum(4.5e-4 * tp ** 2, 0.13) * ustar
lam = 0.066e-6 * np.ones(20)
kn = lam / am
kr = st.K_G / 0.6
Kth = 2 * 1.17 * st.cunningham(am) * (kr + 2.18 * kn) / ((1 + 3 * 1.14 * kn) * (1 + 2 * kr + 4.36 * kn))
out.update(am=am, ac=ac, vr=vr, q2=q2, e_sc=e_sc, ustar=ustar, vd=vd, lam=lam, Kth=Kth,
           cunn=st.cunningham(am), vt_m=st.terminal_velocity(am))
p = Path(__file__).with_name("fixtures") / "thermo.json"
p.write_text(json.dumps({k: np.asarray(v).tolist() for k, v in out.items()}))
print(p)
