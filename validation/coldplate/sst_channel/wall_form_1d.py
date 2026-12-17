# Near-wall treatment of the omega equation, 1-D study: planar developed channel (Re 20 000), the
# StoneLab SST closure (src/stonelab/spray_sst), cell-centred grid with the first cell centre at a
# chosen y+ and 5% growth up to h/100. C_f vs Dean for:
#   pin:    omega equation, wall cell pinned to omegaWall (OpenFOAM omegaWallFunction; the Python
#           reference and rans.ts omegaForm "omega")
#   psi:    as pin, omega diffusion flux written in psi = omega^-1/2
#   menter: omega = 60 nu / (beta1 d^2) on the wall face (d = first centre; menter2: first cell height)
#   g:      the equation for g = omega^-1/2 (Kalitzin et al. 1996), g = 0 on the wall face
#   gpin:   g equation, wall cell pinned to omegaWall^-1/2 (rans.ts omegaForm "g")
# k: "dirichlet" (k = 0 on the wall face, as rans.ts) or "zeroflux".
# Run from the StoneLab repo root: python3 validation/coldplate/sst_channel/wall_form_1d.py
import sys, numpy as np
from scipy.linalg import solve_banded
sys.path.insert(0, "src")
import stonelab.spray_sst as S
C, CMU25, _sources, _blend, _wall_omega = S.C, S.CMU25, S._sources, S._blend, S._wall_omega

def faces2(h, d1, r=1.05, dmax_frac=0.01):
    """y faces from the wall: first cell d1, growth r up to h * dmax_frac, then uniform."""
    ys = [0.0]; d = d1
    while ys[-1] < h:
        ys.append(ys[-1] + d); d = min(d * r, h * dmax_frac)
    yf = np.array(ys)
    # squeeze the last cell onto h without making it tiny
    if yf[-1] - h > 0.5 * (yf[-1] - yf[-2]): yf = yf[:-1]
    yf[-1] = h
    return yf

def faces(h, d1, n):
    """y faces from the wall: first cell d1, geometric growth so n cells fill h."""
    lo, hi = 1.0, 2.0
    for _ in range(200):
        r = 0.5 * (lo + hi)
        tot = d1 * (r ** n - 1) / (r - 1) if r != 1 else d1 * n
        lo, hi = (r, hi) if tot < h else (lo, r)
    r = 0.5 * (lo + hi)
    yf = np.concatenate([[0], np.cumsum(d1 * r ** np.arange(n))])
    return yf * h / yf[-1]

def channel(h, U, nu, yfw, kwall="dirichlet", wwall="pin", wdiff="linear", iters=40000, tol=1e-11):
    rho = 1.0; mu = rho * nu
    rf = h - yfw[::-1]; rc = 0.5 * (rf[1:] + rf[:-1])
    nr = len(rc); ring = rf[1:] - rf[:-1]; y = h - rc; yP = y[-1]
    Af = np.ones(nr - 1); dri = rc[1:] - rc[:-1]
    us = 0.05 * U
    u = U * 1.15 * np.maximum(y / h, 1e-6) ** (1 / 7)
    k = np.full(nr, us ** 2 / np.sqrt(C["betaStar"]))
    w = np.maximum(np.sqrt(k) / (CMU25 * 0.07 * h), 6 * nu / (C["beta1"] * y ** 2))
    alpha = 0.7; tau_old = 0
    def tri(aP, aN, aS, b):
        ab = np.zeros((3, nr)); ab[0, 1:] = -aN[:-1]; ab[1] = aP; ab[2, :-1] = -aS[1:]
        return solve_banded((1, 1), ab, b)
    for it in range(iters):
        S2 = np.gradient(u, rc) ** 2
        CD = 2 * C["alphaOmega2"] * np.gradient(k, rc) * np.gradient(w, rc) / w
        nut, F1, Pk, Pw, cd = _sources(k, w, S2, y, nu, CD)
        mue = mu + rho * nut
        Du = 0.5 * (mue[1:] + mue[:-1]) * Af / dri
        aN = np.zeros(nr); aN[:-1] = Du; aS = np.zeros(nr); aS[1:] = Du
        aP = aN + aS; aP[-1] += mu / yP
        un = tri(aP, aN, aS, ring.copy()); u = un * U * h / (un * ring).sum()
        for isk in (True, False):
            phi = k if isk else w
            sig = _blend(F1, C["alphaK1"], C["alphaK2"]) if isk else _blend(F1, C["alphaOmega1"], C["alphaOmega2"])
            G = mu + rho * sig * nut
            D = 0.5 * (G[1:] + G[:-1]) * Af / dri
            if not isk and wdiff == "psi":
                # flux in psi = omega^-1/2 (linear in the sublayer): F = -2 G psi_f^-3 dpsi, as a
                # corrected conductance on omega differences (lagged).
                ps = w ** -0.5; pf = 0.5 * (ps[1:] + ps[:-1]); dw_ = w[1:] - w[:-1]
                fac = np.where(np.abs(dw_) > 1e-12 * w[1:], -2 * pf ** -3 * (ps[1:] - ps[:-1]) / np.where(dw_ == 0, 1, dw_), 1.0)
                D = D * fac
            aN = np.zeros(nr); aN[:-1] = D; aS = np.zeros(nr); aS[1:] = D
            aP = aN + aS; rV = rho * ring
            if isk:
                aP = aP + rV * C["betaStar"] * w
                if kwall == "dirichlet": aP[-1] += mu / yP
                b = rV * Pk
            else:
                beta = _blend(F1, C["beta1"], C["beta2"])
                aP = aP + 2 * rV * beta * w + rV * np.maximum(-cd, 0) / w
                b = rV * (Pw + beta * w ** 2 + np.maximum(cd, 0))
                if wwall.startswith("menter"):
                    dy = yP if wwall == "menter" else 2 * yP
                    ww = 60 * nu / (C["beta1"] * dy ** 2)
                    aP[-1] += G[-1] / yP; b[-1] += G[-1] / yP * ww
            if not isk and wwall in ("g", "gpin"):
                # g = omega^-1/2: rho Dg/Dt = div(G grad g) + rho beta/(2g) + rho g^3 Bneg/2 - 3 G |grad g|^2/g - rho g^3 Bpos/2; g = 0 at the wall.
                g = w ** -0.5
                beta = _blend(F1, C["beta1"], C["beta2"])
                # cell-centre gradient with the wall value g = 0 at y = 0 (r = h)
                xs = np.concatenate([rc, [h]]); gs_ = np.concatenate([g, [0.0]])
                dg = np.gradient(gs_, xs)[:-1]
                cdT = cd  # (1 - F1) CD as returned by _sources (Pw excludes it)
                Bpos = Pw / 1.0 + np.maximum(cdT, 0); Bneg = np.maximum(-cdT, 0)
                aP = aN + aS; aP[-1] += G[-1] / yP
                # Newton linearisation of beta/(2g) and -g^3 B+/2 (as rans.ts)
                aP = aP + rV * (3 * (G / rho) * dg ** 2 / g ** 2 + beta / (2 * g ** 2) + 1.5 * g ** 2 * Bpos)
                b = rV * (beta / g + g ** 3 * Bpos + g ** 3 * Bneg / 2)
                aPr = aP / alpha; b = b + (1 - alpha) * aPr * g
                if wwall == "gpin":
                    aPr[-1], aN[-1], aS[-1] = 1.0, 0.0, 0.0; b[-1] = _wall_omega(nu, yP, k[-1]) ** -0.5
                gn = np.maximum(tri(aPr, aN, aS, b), 1e-12)
                w = gn ** -2
                continue
            aPr = aP / alpha; b = b + (1 - alpha) * aPr * phi
            if not isk and wwall == "pin":
                aPr[-1], aN[-1], aS[-1] = 1.0, 0.0, 0.0; b[-1] = _wall_omega(nu, yP, k[-1])
            new = tri(aPr, aN, aS, b)
            if isk: k = np.maximum(new, 1e-14)
            else: w = np.maximum(new, 1e-8)
        tau = mu * u[-1] / yP
        if it > 50 and abs(tau / tau_old - 1) < tol: break
        tau_old = tau
    return tau / (0.5 * rho * U ** 2), np.sqrt(tau / rho) * yP / nu, it


if __name__ == "__main__":
    h, U, Re = 0.01, 1.0, 20000.0
    nu = U * 2 * h / Re
    dean = 0.073 * Re ** -0.25
    utau = 0.0544  # DNS Re_tau ~ 544 (Lee & Moser 2015) at this Re, to place the first cell
    print(f"C_f error vs Dean ({dean:.4e}); DNS ~5.92e-3 is -3.6%. Columns: first-cell-centre y+: error")
    for v in [("dirichlet", "pin", "linear"), ("zeroflux", "pin", "linear"), ("dirichlet", "pin", "psi"),
              ("dirichlet", "menter", "linear"), ("dirichlet", "menter2", "linear"),
              ("dirichlet", "g", "linear"), ("dirichlet", "gpin", "linear")]:
        row = []
        for yp in [0.02, 0.05, 0.2, 0.5, 1, 2, 4, 8]:
            Cf, ypc, it = channel(h, U, nu, faces2(h, 2 * yp * nu / utau), *v)
            row.append(f"{ypc:4.2f}:{(Cf / dean - 1) * 100:+5.1f}%")
        print(f"{v[0] + '/' + v[1] + ('/psi' if v[2] == 'psi' else ''):18s} " + " ".join(row), flush=True)
