"""k-omega SST for the spray tube (stonelab.spray_cfd, CFDConfig(turbulence="sst")).

The same model as ehd_flow's cell flow (Menter, Kuntz & Langtry 2003, OpenFOAM-10 kOmegaSST
constants and limiters, ehd_flow.SST), on spray_cfd's open tube instead of a periodic cell:
  - cell-centred k, omega on spray_cfd's grid; first-order upwind convection with the SIMPLE
    face velocities, central diffusion with the face mean of mu + rho sigma nu_t;
  - segregated, one implicit sweep of each equation per SIMPLE iteration (simpleFoam's scheme),
    destruction implicit, omega's beta omega^2 Newton-linearized, negative cross diffusion
    implicit, under-relaxed;
  - the grid resolves the viscous sublayer (y+ ~ 0.2 at the first cell), so low-Re walls, no
    wall functions: k = 0 at the wall, omega fixed in the wall cell at the sublayer solution
    6 nu / (beta1 y^2) (OpenFOAM's omegaWallFunction on a y+ < 1 mesh; the log-layer part
    sqrt(k) / (Cmu^1/4 kappa y) is kept in quadrature as there);
  - inlet: the fully developed SST pipe solution of this discretization (developed_pipe_sst),
    u, k and omega; outlet: zero gradient; axis: symmetry.
The spray enters only through the mean flow (its momentum source makes shear, the shear makes
turbulence). Turbulence modulation by the drops (extra k sources/sinks from particle drag
fluctuations) is not modeled: the published closures disagree in sign and size and none is
validated for sprays at these loadings.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import solve_banded

from .ehd_flow import KAPPA, SST
from .spray_tower import MU_G

C = SST
CMU25 = C["betaStar"] ** 0.25


def _blend(F1, a, b):
    return F1 * (a - b) + b


def _wall_omega(nu, yP, k):
    return np.sqrt((6 * nu / (C["beta1"] * yP ** 2)) ** 2 + k / (CMU25 * KAPPA * yP) ** 2)


def _f1_f2(k, w, y, nu, CD):
    sk = np.sqrt(k)
    CDp = np.maximum(CD, 1e-10)
    arg1 = np.minimum(np.minimum(np.maximum(sk / (C["betaStar"] * w * y), 500 * nu / (y ** 2 * w)),
                                 4 * C["alphaOmega2"] * k / (CDp * y ** 2)), 10.0)
    arg2 = np.minimum(np.maximum(2 * sk / (C["betaStar"] * w * y), 500 * nu / (y ** 2 * w)), 100.0)
    return np.tanh(arg1 ** 4), np.tanh(arg2 ** 2)


def _sources(k, w, S2, y, nu, CD):
    """nu_t, F1, k production, omega production (per unit volume / rho) and the cross diffusion."""
    F1, F2 = _f1_f2(k, w, y, nu, CD)
    sS = np.sqrt(S2)
    lim = np.maximum(C["a1"] * w, C["b1"] * F2 * sS)
    nut = C["a1"] * k / lim
    Pk = np.minimum(nut * S2, C["c1"] * C["betaStar"] * k * w)
    Pw = _blend(F1, C["gamma1"], C["gamma2"]) * np.minimum(S2, (C["c1"] / C["a1"]) * C["betaStar"] * w * lim)
    return nut, F1, Pk, Pw, (1 - F1) * CD


def developed_pipe_sst(R, U, rc, rf, rho, mu, iters=20000, tol=1e-10):
    """Fully developed pipe flow of SST on the radial grid (rc, rf), with spray_cfd's radial
    discretization of the axial momentum (face mean of mu_eff, the wall shear mu u / y over the
    sublayer) so the developed state is a fixed point of the 2-D solver. Returns u, nu_t, k,
    omega at rc, tau_w, friction factor."""
    nu = mu / rho
    nr = len(rc)
    ring = np.pi * (rf[1:] ** 2 - rf[:-1] ** 2)
    y = R - rc
    yP = y[-1]
    Af = 2 * np.pi * rf[1:-1]                       # interior faces, per unit length
    dri = rc[1:] - rc[:-1]
    Re = U * 2 * R / nu
    f0 = 0.316 * Re ** -0.25
    us = U * np.sqrt(f0 / 8)
    # start: 1/7 power law, k ~ u*^2 / sqrt(Cmu), omega from a mixing length ~ 0.07 R
    u = U * 1.22 * np.maximum(y / R, 1e-6) ** (1 / 7)
    k = np.full(nr, us ** 2 / np.sqrt(C["betaStar"]))
    w = np.maximum(np.sqrt(k) / (CMU25 * 0.07 * R), 6 * nu / (C["beta1"] * y ** 2))
    tau_old = 0.0
    alpha = 0.8

    def tridiag(aP, aN, aS, b):
        ab = np.zeros((3, nr))
        ab[0, 1:] = -aN[:-1]
        ab[1] = aP
        ab[2, :-1] = -aS[1:]
        return solve_banded((1, 1), ab, b)

    for it in range(iters):
        S2 = np.gradient(u, rc) ** 2
        dk, dw = np.gradient(k, rc), np.gradient(w, rc)
        CD = 2 * C["alphaOmega2"] * dk * dw / w
        nut, F1, Pk, Pw, cd = _sources(k, w, S2, y, nu, CD)
        # ---- u for unit -dp/dz, scaled to the bulk velocity
        mue = mu + rho * nut
        Du = 0.5 * (mue[1:] + mue[:-1]) * Af / dri
        aN = np.zeros(nr); aN[:-1] = Du
        aS = np.zeros(nr); aS[1:] = Du
        aP = aN + aS
        aP[-1] += mu * 2 * np.pi * R / yP
        un = tridiag(aP, aN, aS, ring.copy())
        Gp = U * np.pi * R ** 2 / (un * ring).sum()
        u = un * Gp
        # ---- k, omega
        for phi, sig, isk in ((k, _blend(F1, C["alphaK1"], C["alphaK2"]), True),
                              (w, _blend(F1, C["alphaOmega1"], C["alphaOmega2"]), False)):
            G = mu + rho * sig * nut
            D = 0.5 * (G[1:] + G[:-1]) * Af / dri
            aN = np.zeros(nr); aN[:-1] = D
            aS = np.zeros(nr); aS[1:] = D
            aP = aN + aS
            rV = rho * ring
            if isk:
                aP = aP + rV * C["betaStar"] * w
                aP[-1] += mu * 2 * np.pi * R / yP              # k = 0 at the wall
                b = rV * Pk
            else:
                beta = _blend(F1, C["beta1"], C["beta2"])
                aP = aP + 2 * rV * beta * w + rV * np.maximum(-cd, 0) / w
                b = rV * (Pw + beta * w ** 2 + np.maximum(cd, 0))
            aPr = aP / alpha
            b = b + (1 - alpha) * aPr * phi
            if not isk:
                aPr[-1], aN[-1], aS[-1] = 1.0, 0.0, 0.0
                b[-1] = _wall_omega(nu, yP, k[-1])
            new = tridiag(aPr, aN, aS, b)
            if isk:
                k = np.maximum(new, 1e-14)
            else:
                w = np.maximum(new, 1e-8)
        tau = mu * u[-1] / yP
        if it > 50 and abs(tau / tau_old - 1) < tol:
            break
        tau_old = tau
    S2 = np.gradient(u, rc) ** 2
    CD = 2 * C["alphaOmega2"] * np.gradient(k, rc) * np.gradient(w, rc) / w
    nut = _sources(k, w, S2, y, nu, CD)[0]
    return u, nut, k, w, tau, 8 * tau / (rho * U ** 2)


class TubeSST:
    """k and omega on a SprayCFD's grid; step() is one segregated sweep, returning nu_t."""

    def __init__(self, cfd, k_in, w_in, alpha=0.7):
        s = cfd
        self.s, self.alpha = s, alpha
        self.rho, self.mu = s.rho0, MU_G
        self.nu = self.mu / self.rho
        self.y = (s.R - s.rc)[:, None] * np.ones((1, s.nz))
        self.yP = s.R - s.rc[-1]
        self.k_in, self.w_in = np.asarray(k_in, float), np.asarray(w_in, float)
        self.k = np.tile(self.k_in[:, None], (1, s.nz))
        self.w = np.tile(self.w_in[:, None], (1, s.nz))
        self.V = s.vol
        self.Az = s.ring[:, None] * np.ones((1, s.nz))
        self.Ar = 2 * np.pi * s.rf[:, None] * s.dzc[None, :]          # (nr+1, nz)

    def _solve(self, phi, Gam, u, v, aPs, bs, phi_in, k_wall_zero=False, fixed_wall=None):
        s = self.s
        nr, nz, rho = s.nr, s.nz, self.rho
        rc, zc, ring = s.rc, s.zc, s.ring
        Fz = rho * u * ring[:, None]                     # (nr, nz+1)
        Fr = rho * v * self.Ar                           # (nr+1, nz)
        # interior z faces 1..nz-1
        Dz = 0.5 * (Gam[:, 1:] + Gam[:, :-1]) * ring[:, None] / (zc[1:] - zc[:-1])[None, :]
        Fzi = Fz[:, 1:-1]
        aT = np.zeros((nr, nz)); aB = np.zeros((nr, nz))
        aP = np.zeros((nr, nz)); b = np.zeros((nr, nz))
        aT[:, :-1] = Dz + np.maximum(-Fzi, 0)
        aB[:, 1:] = Dz + np.maximum(Fzi, 0)
        aP[:, :-1] += Dz + np.maximum(Fzi, 0)
        aP[:, 1:] += Dz + np.maximum(-Fzi, 0)
        # inlet face (Dirichlet), outlet face (zero gradient)
        D0 = Gam[:, 0] * ring / (0.5 * s.dzc[0])
        aP[:, 0] += D0 + np.maximum(-Fz[:, 0], 0)
        b[:, 0] += (D0 + np.maximum(Fz[:, 0], 0)) * phi_in
        aP[:, -1] += np.maximum(Fz[:, -1], 0)
        # interior r faces 1..nr-1
        Dr = 0.5 * (Gam[1:] + Gam[:-1]) * self.Ar[1:-1] / (rc[1:] - rc[:-1])[:, None]
        Fri = Fr[1:-1]
        aN = np.zeros((nr, nz)); aS = np.zeros((nr, nz))
        aN[:-1] = Dr + np.maximum(-Fri, 0)
        aS[1:] = Dr + np.maximum(Fri, 0)
        aP[:-1] += Dr + np.maximum(Fri, 0)
        aP[1:] += Dr + np.maximum(-Fri, 0)
        if k_wall_zero:
            aP[-1] += self.mu * self.Ar[-1] / self.yP
        aP = aP + aPs
        b = b + bs
        aPr = aP / self.alpha
        b = b + (1 - self.alpha) * aPr * phi
        if fixed_wall is not None:
            aPr[-1], aT[-1], aB[-1], aN[-1], aS[-1] = 1.0, 0.0, 0.0, 0.0, 0.0
            b[-1] = fixed_wall
        return s._solve5(aPr, aT, aB, aN, aS, b, nr, nz)

    def nut_of(self, S2):
        k, w = self.k, self.w
        dkr, dkz = np.gradient(k, self.s.rc, axis=0), np.gradient(k, self.s.zc, axis=1)
        dwr, dwz = np.gradient(w, self.s.rc, axis=0), np.gradient(w, self.s.zc, axis=1)
        CD = 2 * C["alphaOmega2"] * (dkr * dwr + dkz * dwz) / w
        return _sources(k, w, S2, self.y, self.nu, CD), CD

    def step(self, u, v, S2):
        (nut, F1, Pk, Pw, cd), _ = self.nut_of(S2)
        rho, mu, k, w = self.rho, self.mu, self.k, self.w
        rV = rho * self.V
        Gk = mu + rho * _blend(F1, C["alphaK1"], C["alphaK2"]) * nut
        Gw = mu + rho * _blend(F1, C["alphaOmega1"], C["alphaOmega2"]) * nut
        k_new = self._solve(k, Gk, u, v, rV * C["betaStar"] * w, rV * Pk, self.k_in, k_wall_zero=True)
        beta = _blend(F1, C["beta1"], C["beta2"])
        w_new = self._solve(w, Gw, u, v, 2 * rV * beta * w + rV * np.maximum(-cd, 0) / w,
                            rV * (Pw + beta * w ** 2 + np.maximum(cd, 0)), self.w_in,
                            fixed_wall=_wall_omega(self.nu, self.yP, k[-1]))
        self.k = np.maximum(k_new, 1e-14)
        self.w = np.maximum(w_new, 1e-8)
        return self.nut_of(S2)[0][0]

    def urms(self):
        """Isotropic u' = sqrt(2 k / 3), cells."""
        return np.sqrt(2 * self.k / 3)
