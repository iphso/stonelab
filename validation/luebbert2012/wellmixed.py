"""Ideally cross-mixed wire-tube precipitator in the time domain, built from
StoneLab's own pieces (no library change):

  corona   stonelab.ehd.solve_corona on a wire-in-tube unit cell (rod emitter
           on the axis, grounded tube, periodic in z: a uniform wire IS the
           periodic cell, so there is no disc approximation), with the particle
           space charge rho_p (uniform over the cross-section: ideal mixing) in
           Poisson and the ion sink k_loss(r) from particle charging in ion
           continuity -- the same two coupling terms march_section passes.
  charging stonelab.ehd_particles.charging_rate (Pauthenier field charging +
           White diffusion charging) evaluated in every cell with the local
           E(r) and n_ion(r), averaged over the cross-section (an ideally mixed
           particle samples every radius).
  drift    Stokes-Cunningham mobility (ehd_particles.cunningham, MU_AIR),
           deposition flux c * Z q E_wall on the wall (ideal mixing: the
           near-wall concentration is the mean).

This is the configuration Luebbert's batch ESP was built to realise (Sec. 8.1/
8.7.1; his Fig. 8.7-2 shows the wall space charge equals the homogeneous value),
and the assumption of his analytic model. Time integration: the particle
charge is advanced linearly implicitly in its total (the corona's charging
rate falls steeply with rho_p, an explicit step limit of ~10 ms otherwise), with
dC/dQ from a second corona solve at a perturbed load.
"""
from __future__ import annotations

import warnings

import numpy as np

from stonelab.ehd import (E_CHARGE, AxiElectrostatics, AxiGrid, Conductor, graded_faces, peek_onset_field,
                          rod_sdf, solve_corona)
from stonelab.ehd_particles import MU_AIR, charging_rate, cunningham


def wire_tube(R, r0, voltage, E_on, Lz=0.02, fine_div=10, h_coarse=None, growth=1.1):
    h_coarse = h_coarse or R / 50
    rf = graded_faces(0.0, R, [r0], r0 / fine_div, h_coarse, growth=growth)
    g = AxiGrid(rf, np.array([0.0, Lz / 2, Lz]), periodic_z=True)
    wire = Conductor("wire", rod_sdf(r0), potential=voltage, emits=True, onset_field=E_on)
    return g, AxiElectrostatics(g, [wire])


class WellMixedESP:
    def __init__(self, R, r0, voltage, E_on, mobility, d_classes, N_classes, eps_r=2.1, polarity=+1,
                 coag_K0=0.0, Lz=0.02, fine_div=10, h_coarse=None, T=293.15):
        self.R, self.r0, self.U, self.mu, self.s = R, r0, voltage, mobility, polarity
        self.g, self.es = wire_tube(R, r0, polarity * voltage, E_on, Lz, fine_div, h_coarse)
        self.gas = ~self.es.solid
        self.vol = self.g.volume
        self.Vgas = float(self.vol[self.gas].sum())
        self.Lz = Lz
        self.a = np.asarray(d_classes, float) / 2
        self.N = np.asarray(N_classes, float).copy()
        self.q = np.zeros_like(self.a)            # signed C per particle (same sign as the ions)
        self.eps_r, self.T, self.coag_K0 = eps_r, T, coag_K0
        self.Zm = cunningham(self.a) / (6 * np.pi * MU_AIR * self.a)
        self.clean = solve_corona(self.es, mobility, polarity)
        self.sol = self.clean

    # -- rates ---------------------------------------------------------------
    def _class_rates(self, sol, q):
        """Cross-section-averaged dq/dt per class (C/s) and the ion sink k_loss(r) (1/s)."""
        E = np.hypot(sol.E_r, sol.E_z)
        n = np.abs(sol.rho_ion) / E_CHARGE
        w = (self.vol * self.gas) / self.Vgas
        dq = np.empty_like(self.a)
        k_loss = np.zeros_like(E)
        warnings.filterwarnings("ignore", category=RuntimeWarning)   # inf*0 in charging_rate's unused branch
        for k, (a, qk) in enumerate(zip(self.a, q)):
            rate = charging_rate(a, qk, E, n, self.mu, self.s, T=self.T, eps_r=self.eps_r)
            dq[k] = float(np.sum(rate * w))
            # charging rate is proportional to n_ion: per-ion rate, independent of n
            r1 = charging_rate(a, qk, E, np.ones_like(E), self.mu, self.s, T=self.T, eps_r=self.eps_r)
            k_loss += self.N[k] * np.abs(r1) / E_CHARGE
        k_loss[self.es.solid] = 0.0
        return dq, k_loss

    def _corona(self, q, k_loss, initial):
        rho_p = np.where(self.gas, float(np.sum(self.N * q)), 0.0)
        return solve_corona(self.es, self.mu, self.s, rho_particles=rho_p, k_loss=k_loss, initial=initial)

    def E_wall(self, sol):
        return float(np.mean(np.abs(sol.E_r[-1, :])))

    def observables(self, sol, dq):
        Q = float(np.sum(self.N * self.q))
        dep = float(np.sum(self.N * self.q ** 2 * self.Zm * self.E_wall(sol))) * 2 / self.R   # C/m^3/s to the wall
        area = np.pi * self.R ** 2
        i_ion_wall = abs(sol.current_wall) / self.Lz
        return dict(i_wall_uA_m=(i_ion_wall + dep * area) * 1e6, i_ion_wall_uA_m=i_ion_wall * 1e6,
                    i_emitted_uA_m=abs(sol.current_emitted) / self.Lz * 1e6, rho_p_uC_m3=abs(Q) * 1e6,
                    N_total=float(self.N.sum()), mean_charge_e=float(np.sum(self.N * np.abs(self.q)) /
                                                                     max(self.N.sum(), 1e-300) / E_CHARGE),
                    E_wall_kV_cm=self.E_wall(sol) / 1e5, converged=bool(sol.converged))

    # -- time stepping ---------------------------------------------------------
    def run(self, t_end, dt0=2e-4, dt_max=0.1, grow=1.25, record_every=0.0, verbose=False):
        t, dt = 0.0, dt0
        out = []
        dq, kl = self._class_rates(self.sol, self.q)
        out.append(dict(t_s=0.0, **self.observables(self.sol, dq)))
        last_rec = 0.0
        while t < t_end - 1e-12:
            dt = min(dt, t_end - t)
            # state at t: corona consistent with the current charge (k_loss from the last fields)
            dq, kl = self._class_rates(self.sol, self.q)
            sol = self._corona(self.q, kl, self.sol)
            dq, kl = self._class_rates(sol, self.q)
            C = float(np.sum(self.N * dq))                      # C/m^3/s into particle charge (signed)
            Ew = self.E_wall(sol)
            dep_k = self.N * self.Zm * np.abs(self.q) * Ew * 2 / self.R   # 1/(m^3 s) number deposition per class
            D = float(np.sum(dep_k * self.q))                    # signed charge loss rate
            # dC/dQ: corona and charging at a load scaled by (1 + eps)
            eps = 0.02
            if abs(C) > 0 and np.any(self.q != 0):
                q2 = self.q * (1 + eps)
                _, kl2 = self._class_rates(sol, q2)
                sol2 = self._corona(q2, kl2, sol)
                dq2, _ = self._class_rates(sol2, q2)
                C2 = float(np.sum(self.N * dq2))
                Qn = float(np.sum(self.N * self.q))
                dCdQ = (C2 - C) / (eps * Qn) if Qn != 0 else 0.0
                dCdQ = min(dCdQ, 0.0)
            else:
                dCdQ = 0.0
            # linearly implicit charging: Q_new - Q = dt (C + C' dQ - D)
            ch = (C - dt * dCdQ * D) / (1 - dt * dCdQ) if C != 0 else 0.0   # effective charging rate over the step
            scale = ch / C if C != 0 else 0.0
            dq_step = dq * scale * dt
            # accuracy limits: charge change per class and loss per step
            qref = np.maximum(np.abs(self.q), 0.5 * E_CHARGE)
            rel = float(np.max(np.abs(dq_step) / qref))
            loss = float(np.max(dep_k * dt / np.maximum(self.N, 1e-300))) if self.N.sum() > 0 else 0.0
            if (rel > 0.25 or loss > 0.03) and dt > dt0:
                dt *= 0.5
                continue
            # deposition (exact exponential per class), coagulation (mean field, charge and volume kept)
            self.q = self.q + dq_step
            self.N = self.N * np.exp(-self.Zm * np.abs(self.q) * Ew * 2 / self.R * dt)
            if self.coag_K0 > 0:
                Nt = self.N.sum()
                f = 1.0 / (1.0 + self.coag_K0 * Nt * dt)   # dN/dt = -K0 N^2 over the step
                self.N *= f
                self.q /= f
                self.a /= f ** (1 / 3)
                self.Zm = cunningham(self.a) / (6 * np.pi * MU_AIR * self.a)
            self.sol = sol
            t += dt
            if t - last_rec >= record_every - 1e-12 or t >= t_end - 1e-12:
                out.append(dict(t_s=t, **self.observables(sol, dq)))
                last_rec = t
                if verbose:
                    o = out[-1]
                    print(f"  t={t:7.3f} dt={dt:.2e} i={o['i_wall_uA_m']:8.2f} uA/m rho={o['rho_p_uC_m3']:6.2f} "
                          f"n={o['mean_charge_e']:6.2f} N={o['N_total']:.3e} conv={o['converged']}")
            dt = min(dt * grow, dt_max)
        return out
