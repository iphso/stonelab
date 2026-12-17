//! Spray parcels through the spray-stage gas field: StoneLab's
//! `spray_cfd.SprayCFD.trace` (the Python stays as its reference), one parcel
//! at a time to its fate instead of one numpy step over all live parcels.
//!
//! Per step, exactly as the reference: the gas state of the parcel's cell,
//! Schiller-Naumann relaxation time, the radial field (spray cloud) and image
//! force, Csanady-damped eddy diffusivity, the step limits, the quasi-steady
//! wet-bulb temperature (2 Newton steps from the last one) and the exponential
//! approach to it, evaporation/condensation (limited to 20% of the mass per
//! step), the drop-side sources into the gas with their linearizations,
//! exponential velocity relaxation with the drag impulse on the gas, the Ito
//! random walk, the Rayleigh charge limit, then the fates: wall, top, bottom,
//! evaporated, hovering. Each live parcel that changes cell adds its heat
//! capacity flux to the cell-to-cell transfer matrix.
//!
//! Randomness and math: one xoshiro256** stream per parcel, libm
//! transcendentals (the same bits natively and in wasm), as ehd_particles.rs.

use crate::ehd_particles::Rng;
use libm::{exp, hypot, log10, log1p, pow, tanh};

const P_ATM: f64 = 101325.0;
const R_V: f64 = 461.5;
const R_U: f64 = 8.314;
const M_W: f64 = 0.018015;
const CP_V: f64 = 1860.0;
const CP_L: f64 = 4186.0;
const L0: f64 = 2.501e6;
const RHO_L: f64 = 998.0;
const EPS0: f64 = 8.854e-12;           // spray_tower's value
const EPS_R_W: f64 = 80.0;
const G: f64 = 9.81;
const MU_G: f64 = 1.81e-5;
const K_G: f64 = 0.026;
const PR: f64 = 0.71;
const SC: f64 = 0.60;
const CSANADY_BETA: f64 = 1.0;
const CP_A: f64 = 1006.0;
const PI: f64 = std::f64::consts::PI;

#[inline]
fn clip(x: f64, lo: f64, hi: f64) -> f64 {
    let y = if x.is_nan() { x } else if x < lo { lo } else { x };
    if y.is_nan() { y } else if y > hi { hi } else { y }
}
#[inline]
fn maxi(a: f64, b: f64) -> f64 { if a.is_nan() || b.is_nan() { f64::NAN } else if a >= b { a } else { b } }
#[inline]
fn mini(a: f64, b: f64) -> f64 { if a.is_nan() || b.is_nan() { f64::NAN } else if a <= b { a } else { b } }
#[inline]
fn searchsorted(v: &[f64], x: f64) -> usize {
    let (mut lo, mut hi) = (0usize, v.len());
    while lo < hi {
        let mid = (lo + hi) / 2;
        if v[mid] < x { lo = mid + 1 } else { hi = mid }
    }
    lo
}
#[inline]
fn bin(v: &[f64], x: f64, n: usize) -> usize { (searchsorted(v, x) as i64 - 1).clamp(0, n as i64 - 1) as usize }

// ---- spray_tower thermodynamics (scalar)
fn p_sat(t: f64) -> f64 {
    let t = clip(t, -60.0, 150.0);
    611.21 * exp((18.678 - t / 234.5) * (t / (257.14 + t)))
}
fn dp_sat_dt(t: f64) -> f64 { let h = 1e-3; (p_sat(t + h) - p_sat(t - h)) / (2.0 * h) }
fn latent(t: f64) -> f64 { L0 + (CP_V - CP_L) * t }
fn pv_from_w(w: f64) -> f64 { w * P_ATM / (0.622 + w) }
fn surface_tension(t: f64) -> f64 { 0.0756 - 1.4e-4 * t }
fn vapor_diffusivity(t: f64) -> f64 { 2.11e-5 * pow((t + 273.15) / 273.15, 1.94) }
fn kelvin_thomson(a: f64, q: f64, t: f64) -> f64 {
    let a2 = a * a;
    let term = 2.0 * surface_tension(t) / a - (1.0 - 1.0 / EPS_R_W) * (q * q) / (32.0 * (PI * PI) * EPS0 * (a2 * a2));
    exp(clip(M_W / (RHO_L * R_U * (t + 273.15)) * term, -5.0, 5.0))
}
fn rayleigh_charge(a: f64, t: f64) -> f64 { 8.0 * PI * (EPS0 * surface_tension(t) * (a * a * a)).sqrt() }
fn transfer_numbers(a: f64, v_rel: f64, rho_g: f64) -> (f64, f64) {
    let re = rho_g * v_rel.abs() * 2.0 * a / MU_G;
    let s = 0.6 * re.sqrt();
    (2.0 + s * pow(PR, 1.0 / 3.0), 2.0 + s * pow(SC, 1.0 / 3.0))
}
/// (dm/dt, convective heat into the drop)
#[allow(clippy::too_many_arguments)]
fn drop_rates(a: f64, q: f64, t_d: f64, t_g: f64, w: f64, nu: f64, sh: f64) -> (f64, f64) {
    let d = vapor_diffusivity(t_g);
    let rv_inf = pv_from_w(w) / (R_V * (t_g + 273.15));
    let rv_s = p_sat(t_d) * kelvin_thomson(a, q, t_d) / (R_V * (t_d + 273.15));
    (2.0 * PI * a * sh * d * (rv_inf - rv_s), 2.0 * PI * a * nu * K_G * (t_g - t_d))
}
#[allow(clippy::too_many_arguments)]
fn wet_bulb(a: f64, q: f64, t_g: f64, w: f64, nu: f64, sh: f64, iters: usize, t0: f64) -> f64 {
    let d = vapor_diffusivity(t_g);
    let rv_inf = pv_from_w(w) / (R_V * (t_g + 273.15));
    let mut t_d = t0;
    for _ in 0..iters {
        let tk = t_d + 273.15;
        let kt = kelvin_thomson(a, q, t_d);
        let rv_s = p_sat(t_d) * kt / (R_V * tk);
        let drv = dp_sat_dt(t_d) * kt / (R_V * tk) - rv_s / tk;
        let f = nu * K_G * (t_g - t_d) + latent(t_d) * sh * d * (rv_inf - rv_s);
        let df = -nu * K_G - latent(t_d) * sh * d * drv;
        t_d -= f / df;
    }
    t_d
}

// ---- drop model 1 ("as_conduction"): spray_tower.film_as / conduction_lag, same operations
fn k_liquid(t: f64) -> f64 { 0.5706 + 1.756e-3 * t - 6.46e-6 * t * t }
fn mu_liquid(t: f64) -> f64 { 2.414e-5 * pow(10.0, 247.8 / (t + 133.15)) }
fn ln1p_over(b: f64) -> f64 { if b.abs() < 1e-6 { 1.0 - 0.5 * b } else { log1p(b) / b } }
fn film_f(b: f64) -> f64 { pow(1.0 + b, 0.7) * ln1p_over(b) }
/// Abramzon-Sirignano film + Stefan flow: (effective nu, effective sh, chi)
#[allow(clippy::too_many_arguments)]
fn film_as(a: f64, q: f64, v_rel: f64, rho_g: f64, t_d: f64, w: f64, nu0: f64, sh0: f64) -> (f64, f64, f64) {
    let pv_s = p_sat(t_d) * kelvin_thomson(a, q, t_d);
    let ys = 0.622 * pv_s / (P_ATM - 0.378 * pv_s);
    let yi = w / (1.0 + w);
    let bm = maxi((ys - yi) / (1.0 - ys), -0.9);
    let sh_s = 2.0 + (sh0 - 2.0) / film_f(bm);
    let cp_g = (CP_A + w * CP_V) / (1.0 + w);
    let le = SC / PR;
    let mut nu_s = nu0;
    for _ in 0..2 {
        let bt = maxi(pow(1.0 + bm, CP_V / cp_g * sh_s / nu_s / le) - 1.0, -0.9);
        nu_s = 2.0 + (nu0 - 2.0) / film_f(bt);
    }
    let bt = maxi(pow(1.0 + bm, CP_V / cp_g * sh_s / nu_s / le) - 1.0, -0.9);
    let re = rho_g * v_rel.abs() * 2.0 * a / MU_G;
    let us = v_rel.abs() * (MU_G / mu_liquid(t_d)) * 12.69 * pow(maxi(re, 1e-30), 1.0 / 3.0) / (1.0 + bt) / 32.0;
    let pe = 2.0 * a * us * RHO_L * CP_L / k_liquid(t_d);
    let chi = 1.86 + 0.86 * tanh(2.225 * log10(maxi(pe, 1e-30) / 30.0));
    (nu_s * ln1p_over(bt), sh_s * ln1p_over(bm) / (1.0 - ys), chi)
}
/// f(Bi) - 1 (the sphere's slowest conduction mode; rational fit, 1.2e-4)
fn conduction_lag(b: f64) -> f64 {
    let (c1, c2, c3) = (0.38955552, 0.15633566, 0.0620311);
    (1.0 + (c1 + 0.2) * b + c2 * b * b + 3.0 / (PI * PI) * c3 * (b * b * b)) / (1.0 + c1 * b + c3 * b * b) - 1.0
}

/// The gas side, frozen during a trace: cell arrays (nr x nz, row-major).
pub struct Gas<'a> {
    pub nr: usize,
    pub nz: usize,
    pub rf: &'a [f64],
    pub zf: &'a [f64],
    pub hr: &'a [f64],      // radial cell sizes (nr)
    pub dzc: &'a [f64],     // axial cell sizes (nz)
    pub t: &'a [f64],
    pub w: &'a [f64],
    pub rd: &'a [f64],      // dry-air density
    pub uc: &'a [f64],      // axial gas velocity
    pub vc: &'a [f64],      // radial gas velocity
    pub dt_: &'a [f64],     // eddy diffusivity nu_t / Sc_t
    pub ddr: &'a [f64],
    pub ddz: &'a [f64],
    pub urms: &'a [f64],
    pub er_face: &'a [f64], // (nr + 1) x nz
    pub r_tube: f64,
    pub ls: f64,
    pub l: f64,
}

pub struct Config {
    pub dt_max: f64,
    pub cfl: f64,
    pub t_max: f64,
    pub max_steps: usize,
    pub n_cls: usize,
    pub seed: u64,
    pub drop_model: u32,      // 0 Ranz-Marshall lumped, 1 Abramzon-Sirignano + finite conductivity
}

pub const N_ACC: usize = 15;     // Sw Aw Sh Bh Fz Fr Cz Cr rhoq liq Au Bu Cap CapT out
const SW: usize = 0; const AW: usize = 1; const SH: usize = 2; const BH: usize = 3; const FZ: usize = 4;
const FR: usize = 5; const CZ: usize = 6; const CR: usize = 7; const RHOQ: usize = 8; const LIQ: usize = 9;
const AU: usize = 10; const BU: usize = 11; const CAP: usize = 12; const CAPT: usize = 13; const OUT: usize = 14;

pub const TOP: i32 = 1; pub const BOTTOM: i32 = 2; pub const WALL: i32 = 3; pub const HOVER: i32 = 4; pub const EVAPORATED: i32 = 5;

/// Outputs of one trace (added to).
pub struct Out<'a> {
    pub acc: &'a mut [f64],      // N_ACC x ncell
    pub coll: &'a mut [f64],     // 3 x n_cls x ncell: n, v, q2
    pub dep: &'a mut [f64],      // 2 x nz: mass, enthalpy
    pub fates: &'a mut [f64],    // 10: top bottom wall hover evaporated, then their _E (wall_E unused: 0)
    pub top_cls: &'a mut [f64],  // n_cls
    pub state: &'a mut [i32],    // per parcel: its fate
    pub cross: &'a mut [f64],    // 6 x n per parcel: r, a, q, T, v_r, v_z where it last crossed z = Ls upward
    /// cell -> cell capacity transfers, per source cell: (to, value) in first-seen order
    pub trans: Vec<Vec<(u32, f64)>>,
}

/// Parcels in (x..m0) are taken by value; returns the most steps a parcel took.
#[allow(clippy::too_many_arguments)]
pub fn trace(gs: &Gas, c: &Config, p0: usize, x0: &[f64], y0: &[f64], z0: &[f64], vx0: &[f64], vy0: &[f64], vz0: &[f64],
             a0: &[f64], t0: &[f64], q0: &[f64], wt: &[f64], cls: &[i32], m00: &[f64], out: &mut Out) -> usize {
    let (nr, nz) = (gs.nr, gs.nz);
    let ncell = nr * nz;
    let n = x0.len();
    let mut most = 0;
    for k in 0..n {
        let mut rng = Rng::new(c.seed, (p0 + k) as u64);
        let (mut x, mut y, mut z) = (x0[k], y0[k], z0[k]);
        let (mut vx, mut vy, mut vz) = (vx0[k], vy0[k], vz0[k]);
        let (mut a, mut td, mut q) = (a0[k], t0[k], q0[k]);
        let (wk, ck, m0) = (wt[k], cls[k] as usize, m00[k]);
        let mut m = RHO_L * 4.0 / 3.0 * PI * (a * a * a);
        let mut t = 0.0f64;
        let mut teq_prev = td - 1.0;
        let mut cell_prev = usize::MAX;
        let mut t_in = 0.0f64;
        let rad_v = |x: f64, y: f64, vx: f64, vy: f64| { let r = hypot(x, y); if r > 0.0 { (x * vx + y * vy) / r } else { 0.0 } };
        let mut cr = [hypot(x, y), a, q, td, rad_v(x, y, vx, vy), vz];
        let mut fate = 0;
        let mut steps = 0;
        while steps < c.max_steps {
            steps += 1;
            let r = hypot(x, y);
            let ir = bin(gs.rf, r, nr);
            let iz = bin(gs.zf, z, nz);
            let ci = ir * nz + iz;
            let (tg, wg, rg) = (gs.t[ci], gs.w[ci], gs.rd[ci]);
            let rho_g = rg * (1.0 + wg);
            let (ugz, ugr) = (gs.uc[ci], gs.vc[ci]);
            let cx = if r > 1e-12 { x / maxi(r, 1e-12) } else { 1.0 };
            let cy = if r > 1e-12 { y / maxi(r, 1e-12) } else { 0.0 };
            let (rx, ry, rz) = (vx - ugr * cx, vy - ugr * cy, vz - ugz);
            let vrel = (rx * rx + ry * ry + rz * rz).sqrt();
            let re = rho_g * vrel * 2.0 * a / MU_G;
            let tau = RHO_L * ((2.0 * a) * (2.0 * a)) / (18.0 * MU_G * (1.0 + 0.15 * pow(re, 0.687)));
            // radial field at r (linear between faces)
            let er = {
                let j = bin(gs.rf, r, nr);
                let (r0, r1) = (gs.rf[j], gs.rf[j + 1]);
                let f = clip((r - r0) / maxi(r1 - r0, 1e-12), 0.0, 1.0);
                gs.er_face[j * nz + iz] * (1.0 - f) + gs.er_face[(j + 1) * nz + iz] * f
            };
            let gap = maxi(gs.r_tube - r, a);
            let ar = (q * er + (q * q) / (16.0 * PI * EPS0 * (gap * gap))) / m;
            let csr = CSANADY_BETA * vrel / gs.urms[ci];
            let dg = gs.dt_[ci] / (1.0 + csr * csr).sqrt();
            let vmag = (vx * vx + vy * vy + vz * vz).sqrt() + 1e-6;
            let h_loc = mini(gs.dzc[iz], maxi(gs.hr[ir], 1e-3));
            let mut dt = mini(c.dt_max, c.cfl * h_loc / vmag);
            let hh = maxi(gs.hr[ir], 2e-4);
            dt = mini(dt, 0.25 * (hh * hh) / maxi(2.0 * dg, 1e-12));
            let (mut nu_, mut sh_) = transfer_numbers(a, vrel, rho_g);
            let as_drop = c.drop_model == 1;
            let mut chi = 1.0;
            if as_drop {
                let f = film_as(a, q, vrel, rho_g, td, wg, nu_, sh_);
                nu_ = f.0;
                sh_ = f.1;
                chi = f.2;
            }
            let teq = wet_bulb(a, q, tg, wg, nu_, sh_, 2, teq_prev);
            teq_prev = teq;
            let dpdt = dp_sat_dt(td) / (R_V * (td + 273.15));
            let gd = 2.0 * PI * a * (nu_ * K_G + latent(td) * sh_ * vapor_diffusivity(tg) * dpdt);
            let mut tau_t = maxi(m * CP_L / gd, 1e-9);
            let lag = if as_drop { conduction_lag(gd / (4.0 * PI * a * chi * k_liquid(td))) } else { 0.0 };
            tau_t *= 1.0 + lag;
            let surf = |t_avg: f64| if as_drop { (t_avg + lag * teq) / (1.0 + lag) } else { t_avg };
            let mut et = exp(-dt / tau_t);
            let mut t_avg = teq + (td - teq) * tau_t / dt * (1.0 - et);
            let mut t_s = surf(t_avg);
            let (mut md, mut qc) = drop_rates(a, q, t_s, tg, wg, nu_, sh_);
            if md < 0.0 && -md * dt > 0.2 * m {
                dt = 0.2 * m / maxi(-md, 1e-300);
                et = exp(-dt / tau_t);
                t_avg = teq + (td - teq) * tau_t / dt * (1.0 - et);
                t_s = surf(t_avg);
                let r2 = drop_rates(a, q, t_s, tg, wg, nu_, sh_);
                md = r2.0;
                qc = r2.1;
            }
            let tx = if as_drop { t_s } else if md > 0.0 { tg } else { t_avg };
            let m_new = maxi(m + md * dt, 1e-30);
            let mut dh = (qc + md * (L0 + CP_V * tx)) * dt;
            let mut t_new = (m * CP_L * td + dh) / (m_new * CP_L);
            // a step many tau_T long amplifies the wet bulb's error by dt / tau_T in the flux-based
            // update (10 um drops: -36 C, +155, -2157, ... NaN): outside [start, wet bulb or gas]
            // take the exponential endpoint and the enthalpy that puts the drop there (as the reference)
            let lo_t = mini(mini(td, teq), tg);
            let hi_t = maxi(maxi(td, teq), tg);
            if t_new < lo_t || t_new > hi_t {
                t_new = teq + (td - teq) * et;
                dh = m_new * CP_L * t_new - m * CP_L * td;
            }
            let wdt = wk * dt;
            let gv = 2.0 * PI * a * sh_ * vapor_diffusivity(tg) * rg / (1.0 + lag);
            let gh = 2.0 * PI * a * nu_ * K_G / (1.0 + lag);
            let beta = latent(t_avg) * dp_sat_dt(t_avg) / (R_V * (t_avg + 273.15)) / rg * gv / gh;
            let acc = &mut *out.acc;
            acc[SW * ncell + ci] += -wk * md * dt;
            acc[SH * ncell + ci] += -wk * dh;
            let tin = if ci != cell_prev { 0.0 } else { t_in };
            let pas = exp(-tin / tau_t) - exp(-(tin + dt) / tau_t);
            let cap = wk * m * CP_L * pas;
            let pst = P_ATM - p_sat(t_avg);
            let ws_t = dp_sat_dt(t_avg) * 0.622 * P_ATM / (pst * pst);
            acc[AW * ncell + ci] += mini(wdt * gv / (1.0 + beta), cap / (latent(t_avg) * ws_t));
            acc[BH * ncell + ci] += mini(wdt * gh * beta / (1.0 + beta), cap);
            acc[RHOQ * ncell + ci] += wdt * q;
            acc[LIQ * ncell + ci] += wdt * m;
            acc[AU * ncell + ci] += wdt * gv;
            acc[BU * ncell + ci] += wdt * gh;
            acc[CAP * ncell + ci] += wdt * m * CP_L;
            acc[CAPT * ncell + ci] += wdt * m * CP_L * t_avg;
            let fi = ck * ncell + ci;
            let nc = c.n_cls * ncell;
            out.coll[fi] += wdt;
            out.coll[nc + fi] += wdt * vrel;
            out.coll[2 * nc + fi] += wdt * (q * q);
            // motion: exponential relaxation to the local gas velocity + tau * body acceleration
            let e = exp(-dt / tau);
            let g1 = tau * (1.0 - e);
            let veq = [ugr * cx + ar * cx * tau, ugr * cy + ar * cy * tau, ugz - G * tau];
            let vold = [vx, vy, vz];
            let dx = [veq[0] * dt + (vold[0] - veq[0]) * g1, veq[1] * dt + (vold[1] - veq[1]) * g1, veq[2] * dt + (vold[2] - veq[2]) * g1];
            let vnew = [veq[0] + (vold[0] - veq[0]) * e, veq[1] + (vold[1] - veq[1]) * e, veq[2] + (vold[2] - veq[2]) * e];
            let iz_ = -wk * m * ((vnew[2] - vold[2]) + G * dt);
            let ix = -wk * m * ((vnew[0] - vold[0]) - ar * cx * dt);
            let iy = -wk * m * ((vnew[1] - vold[1]) - ar * cy * dt);
            acc[FZ * ncell + ci] += iz_;
            acc[FR * ncell + ci] += ix * cx + iy * cy;
            let cd = wk * m * (exp(-tin / tau) - exp(-(tin + dt) / tau));
            cell_prev = ci;
            t_in = tin + dt;
            acc[CZ * ncell + ci] += cd;
            acc[CR * ncell + ci] += cd;
            // turbulent dispersion (Ito drift grad D)
            let sdev = (2.0 * dg * dt).sqrt();
            let ddr = gs.ddr[ci] * dt;
            let (n1, n2) = rng.normal2();
            let (n3, _) = rng.normal2();
            let xn = x + dx[0] + ddr * cx + sdev * n1;
            let yn = y + dx[1] + ddr * cy + sdev * n2;
            let zn = z + dx[2] + gs.ddz[ci] * dt + sdev * n3;
            let z_old = z;
            x = xn; y = yn; z = zn;
            vx = vnew[0]; vy = vnew[1]; vz = vnew[2];
            a = pow(m_new / (RHO_L * 4.0 / 3.0 * PI), 1.0 / 3.0);
            m = m_new;
            td = t_new;
            q = q.signum() * mini(q.abs(), rayleigh_charge(a, t_new));
            t += dt;
            if z_old < gs.ls && zn >= gs.ls {
                cr = [hypot(xn, yn), a, q, td, rad_v(xn, yn, vx, vy), vz];
            }
            let rn = hypot(xn, yn);
            if rn >= gs.r_tube {
                let izh = bin(gs.zf, clip(zn, 0.0, gs.l), nz);
                out.dep[izh] += wk * m;
                out.dep[nz + izh] += wk * m * CP_L * td;
                out.fates[2] += wk * m;
                fate = WALL;
            } else if zn >= gs.l {
                fate = TOP;
            } else if zn < 0.0 {
                fate = BOTTOM;
            } else if m_new < 1e-6 * m0 {
                fate = EVAPORATED;
            } else if t > c.t_max {
                fate = HOVER;
            }
            let capf = wk * m_new * CP_L;
            if fate != 0 {
                if fate != WALL {
                    let slot = match fate { TOP => 0, BOTTOM => 1, HOVER => 3, _ => 4 };
                    out.fates[slot] += wk * m;
                    out.fates[5 + slot] += wk * m * CP_L * td;
                    if fate == TOP {
                        out.top_cls[ck] += wk * m;
                    }
                }
                acc[OUT * ncell + ci] += capf;
                break;
            }
            let cn = bin(gs.rf, rn, nr) * nz + bin(gs.zf, zn, nz);
            if cn != ci {
                let row = &mut out.trans[ci];
                match row.iter_mut().find(|e| e.0 == cn as u32) {
                    Some(e) => e.1 += capf,
                    None => row.push((cn as u32, capf)),
                }
            }
        }
        if fate == 0 {
            // still in the tube after max_steps: counted as hovering, its capacity leaves from where it is
            out.fates[3] += wk * m;
            out.fates[8] += wk * m * CP_L * td;
            let cc = bin(gs.rf, hypot(x, y), nr) * nz + bin(gs.zf, z, nz);
            out.acc[OUT * ncell + cc] += wk * m * CP_L;
            fate = HOVER;
        }
        out.state[k] = fate;
        out.cross[k] = cr[0];
        out.cross[n + k] = cr[1];
        out.cross[2 * n + k] = cr[2];
        out.cross[3 * n + k] = cr[3];
        out.cross[4 * n + k] = cr[4];
        out.cross[5 * n + k] = cr[5];
        most = most.max(steps);
    }
    most
}

unsafe fn sl<'a, T>(p: *const T, n: usize) -> &'a [T] {
    if p.is_null() || n == 0 { &[] } else { std::slice::from_raw_parts(p, n) }
}
unsafe fn slm<'a, T>(p: *mut T, n: usize) -> &'a mut [T] {
    if n == 0 { &mut [] } else { std::slice::from_raw_parts_mut(p, n) }
}

/// One trace. grid: rf (nr+1), zf (nz+1), hr (nr), dzc (nz); gas: 9 cell arrays
/// of nr*nz at gas (T, w, rho_dry, u, v, D, dD/dr, dD/dz, u_rms) and er_face
/// ((nr+1)*nz); par: R, Ls, L, dt_max, cfl, t_max, max_steps, n_cls; parcels
/// (+ drop_model: 0 Ranz, 1 A-S + conduction; ABI 12) p0 (index of the first, for its random stream), n, then 12 arrays packed at
/// parc (x y z vx vy vz a T q wt m0, n each) and cls; outputs as `Out` plus
/// trans (from, to, value) up to trans_cap entries: returns the number of
/// transfer entries (more than trans_cap: none written, call again with room)
/// and the most steps in steps_out.
#[no_mangle]
pub unsafe extern "C" fn wck_st_trace(nr: usize, nz: usize, rf: *const f64, zf: *const f64, hr: *const f64, dzc: *const f64,
                                      gas: *const f64, er_face: *const f64, par: *const f64, seed_lo: u32, seed_hi: u32,
                                      p0: usize, n: usize, parc: *const f64, cls: *const i32,
                                      acc: *mut f64, coll: *mut f64, dep: *mut f64, fates: *mut f64, top_cls: *mut f64,
                                      state: *mut i32, cross: *mut f64, trans_cap: usize, tr_from: *mut u32,
                                      tr_to: *mut u32, tr_val: *mut f64, steps_out: *mut u32) -> usize {
    let nc = nr * nz;
    let g = |k: usize| sl(gas.add(k * nc), nc);
    let pp = sl(par, 9);
    let gs = Gas {
        nr, nz, rf: sl(rf, nr + 1), zf: sl(zf, nz + 1), hr: sl(hr, nr), dzc: sl(dzc, nz),
        t: g(0), w: g(1), rd: g(2), uc: g(3), vc: g(4), dt_: g(5), ddr: g(6), ddz: g(7), urms: g(8),
        er_face: sl(er_face, (nr + 1) * nz), r_tube: pp[0], ls: pp[1], l: pp[2],
    };
    let c = Config { dt_max: pp[3], cfl: pp[4], t_max: pp[5], max_steps: pp[6] as usize, n_cls: pp[7] as usize,
                     seed: (seed_lo as u64) | ((seed_hi as u64) << 32), drop_model: pp[8] as u32 };
    let pa = |k: usize| sl(parc.add(k * n), n);
    let mut out = Out {
        acc: slm(acc, N_ACC * nc), coll: slm(coll, 3 * c.n_cls * nc), dep: slm(dep, 2 * nz), fates: slm(fates, 10),
        top_cls: slm(top_cls, c.n_cls), state: slm(state, n), cross: slm(cross, 6 * n), trans: vec![Vec::new(); nc],
    };
    let most = trace(&gs, &c, p0, pa(0), pa(1), pa(2), pa(3), pa(4), pa(5), pa(6), pa(7), pa(8), pa(9),
                     sl(cls, n), pa(10), &mut out);
    *steps_out = most as u32;
    let total: usize = out.trans.iter().map(|r| r.len()).sum();
    if total <= trans_cap {
        let mut t = 0;
        for (from, row) in out.trans.iter().enumerate() {
            for &(to, v) in row {
                *tr_from.add(t) = from as u32;
                *tr_to.add(t) = to;
                *tr_val.add(t) = v;
                t += 1;
            }
        }
    }
    total
}
