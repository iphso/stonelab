//! Charged droplet parcels through one periodic corona unit cell: StoneLab's
//! `ehd_particles.track_period` (the Python stays as its reference), one parcel
//! at a time to its fate instead of one numpy step over all live parcels.
//!
//! Per step, exactly as the reference: bilinear field sample (z periodic),
//! inertia-free drift u_gas + Z q E - v_settle, van Driest-damped eddy
//! diffusivity (near the wall and near each conductor) with its Ito drift,
//! a CFL-limited step, exact Pauthenier field charging plus White diffusion
//! charging, residence-weighted accumulation of the parcel's space charge and
//! ion capture in its cell, then wall / conductor / exit tests.
//!
//! Randomness: each parcel draws from its own xoshiro256** stream (seeded from
//! the run seed and the parcel's index) through Box-Muller, so a parcel's path
//! does not depend on the order parcels are processed in. The reference draws
//! from numpy's generator instead: the two agree statistically, not path by path.
//!
//! Every transcendental is the `libm` crate's (software, the same bits on every
//! target), so a native run and a wasm run of this kernel are bitwise equal.

use libm::{cos, exp, expm1, hypot, log, pow, sin};

const EPS0: f64 = 8.8541878128e-12;
const E_CHARGE: f64 = 1.602176634e-19;
const K_BOLTZMANN: f64 = 1.380649e-23;
const MU_AIR: f64 = 1.81e-5;
const RHO_AIR: f64 = 1.15;
const NU_AIR: f64 = MU_AIR / RHO_AIR;
const RHO_WATER: f64 = 998.0;
const G: f64 = 9.81;
const KAPPA: f64 = 0.41;
const ION_MASS: f64 = 4.8e-26;
const PI: f64 = std::f64::consts::PI;
const T_GAS: f64 = 293.15;
const EPS_R: f64 = 80.0;

/// numpy's float `mod` (npy_divmod): the sign of the divisor.
#[inline]
fn pymod(a: f64, b: f64) -> f64 {
    let m = a % b;
    if m != 0.0 {
        if (b < 0.0) != (m < 0.0) { m + b } else { m }
    } else {
        0.0f64.copysign(b)
    }
}

/// np.clip(x, lo, hi) = minimum(maximum(x, lo), hi), NaN propagating.
#[inline]
fn clip(x: f64, lo: f64, hi: f64) -> f64 {
    let y = if x.is_nan() { x } else if x < lo { lo } else { x };
    if y.is_nan() { y } else if y > hi { hi } else { y }
}

/// np.maximum / np.minimum (NaN propagating).
#[inline]
fn maxi(a: f64, b: f64) -> f64 { if a.is_nan() || b.is_nan() { f64::NAN } else if a >= b { a } else { b } }
#[inline]
fn mini(a: f64, b: f64) -> f64 { if a.is_nan() || b.is_nan() { f64::NAN } else if a <= b { a } else { b } }

/// np.searchsorted(v, x) (side "left"): the first index with v[i] >= x.
#[inline]
fn searchsorted(v: &[f64], x: f64) -> usize {
    let (mut lo, mut hi) = (0usize, v.len());
    while lo < hi {
        let mid = (lo + hi) / 2;
        if v[mid] < x { lo = mid + 1 } else { hi = mid }
    }
    lo
}

fn cunningham(a: f64) -> f64 {
    let kn = 0.066e-6 / a;
    1.0 + kn * (1.257 + 0.4 * exp(-1.1 / kn))
}

fn pauthenier_saturation(a: f64, e: f64) -> f64 {
    4.0 * PI * EPS0 * (3.0 * EPS_R / (EPS_R + 2.0)) * e * (a * a)
}

/// ehd_particles.charging_rate
fn charging_rate(a: f64, q: f64, e: f64, n_ion: f64, mobility: f64, s: f64) -> f64 {
    let q_s = pauthenier_saturation(a, e);
    let tau = 4.0 * EPS0 / maxi(n_ion * E_CHARGE * mobility, 1e-300);
    let qr = s * q;
    let field = if qr >= q_s {
        0.0
    } else if qr >= 0.0 {
        let f = 1.0 - qr / maxi(q_s, 1e-300);
        (q_s / tau) * (f * f)
    } else {
        (q_s / tau) + 4.0 * qr.abs() / tau
    };
    let c_bar = (8.0 * K_BOLTZMANN * T_GAS / (PI * ION_MASS)).sqrt();
    let x = qr * E_CHARGE / (4.0 * PI * EPS0 * a * K_BOLTZMANN * T_GAS);
    let y = clip(-x, 1e-9, 1e6);
    let factor = if x >= 0.0 { exp(-clip(x, 0.0, 700.0)) } else { y / -expm1(-y) };
    let diff = PI * (a * a) * n_ion * E_CHARGE * c_bar * factor;
    s * (field + diff)
}

/// ehd_particles.field_charge_step: (q_new, dq/dt)
fn field_charge_step(a: f64, q: f64, e: f64, n_ion: f64, mobility: f64, s: f64, dt: f64) -> (f64, f64) {
    let q_s = pauthenier_saturation(a, e);
    let tau = 4.0 * EPS0 / maxi(n_ion * E_CHARGE * mobility, 1e-300);
    let qr = s * q;
    let rate_rest = charging_rate(a, q, e, n_ion, mobility, s);
    let in_pauth = qr >= 0.0 && qr < q_s && n_ion > 0.0;
    let q_new = if in_pauth {
        let t0 = tau * qr / maxi(q_s - qr, 1e-300);
        let q_pauth = s * q_s * (t0 + dt) / (t0 + dt + tau);
        let f = 1.0 - qr / maxi(q_s, 1e-300);
        let field_only = if qr < q_s { (q_s / tau) * (f * f) } else { 0.0 };
        let diff_rate = rate_rest - s * field_only;
        q_pauth + diff_rate * dt
    } else {
        q + rate_rest * dt
    };
    (q_new, (q_new - q) / dt)
}

/// A conductor's signed distance (negative inside): ehd.disc_sdf / ehd.rod_sdf.
#[derive(Clone, Copy)]
enum Sdf {
    /// capsule around r in [0, r_end] at z = z0, radius a
    Disc { z0: f64, r_end: f64, a: f64 },
    /// r - radius
    Rod { radius: f64 },
}

impl Sdf {
    #[inline]
    fn at(&self, r: f64, z: f64) -> f64 {
        match *self {
            Sdf::Disc { z0, r_end, a } => {
                let rr = mini(maxi(r, 0.0), r_end);
                hypot(r - rr, z - z0) - a
            }
            Sdf::Rod { radius } => r - radius,
        }
    }
}

struct Field<'a> {
    nz: usize,
    rc: &'a [f64],
    zc_ext: Vec<f64>,       // periodic: one ghost centre each side
    periodic: bool,
    zf0: f64,
    period: f64,
    f: [&'a [f64]; 6],      // Er, Ez, E, n, ur, uz (nr x nz, row-major); ur/uz empty without gas velocity
}

impl Field<'_> {
    /// FieldSampler.__call__ for one point: [Er, Ez, E, n, ur, uz]
    fn sample(&self, r: f64, z: f64, out: &mut [f64; 6]) {
        let nz = self.nz;
        let z = if self.periodic { self.zf0 + pymod(z - self.zf0, self.period) } else { z };
        let rc = self.rc;
        let zc = &self.zc_ext;
        let i = (searchsorted(rc, r) as i64 - 1).clamp(0, rc.len() as i64 - 2) as usize;
        let j = (searchsorted(zc, z) as i64 - 1).clamp(0, zc.len() as i64 - 2) as usize;
        let tr = clip((r - rc[i]) / (rc[i + 1] - rc[i]), 0.0, 1.0);
        let tz = clip((z - zc[j]) / (zc[j + 1] - zc[j]), 0.0, 1.0);
        // column index of the (possibly wrapped) field for extended index jj
        let col = |jj: usize| -> usize {
            if !self.periodic { jj } else if jj == 0 { nz - 1 } else if jj == nz + 1 { 0 } else { jj - 1 }
        };
        let (c0, c1) = (col(j), col(j + 1));
        for (k, o) in out.iter_mut().enumerate() {
            let fk = self.f[k];
            if fk.is_empty() {
                *o = 0.0;
                continue;
            }
            let w = |ii: usize, cc: usize| fk[ii * nz + cc];
            *o = (1.0 - tr) * (1.0 - tz) * w(i, c0) + tr * (1.0 - tz) * w(i + 1, c0)
                + (1.0 - tr) * tz * w(i, c1) + tr * tz * w(i + 1, c1);
        }
    }
}

/// The gas velocity from conservative face values (a MAC field: v on r faces,
/// (nr + 1) x nz; u on z faces, nr x nz, face j below cell j, periodic), sampled
/// Pollock-style: r u_r linear in r^2 / 2 and u_z linear in z within each cell.
/// The sampled field is then exactly divergence-free cell by cell, so a uniform
/// tracer concentration stays uniform. (Bilinear interpolation of cell-centre
/// velocities is not: next to solid cells and in a disc's shadow it converges,
/// and tracers pile up there.)
struct Faces<'a> {
    nr: usize,
    nz: usize,
    rf: &'a [f64],
    zf: &'a [f64],
    v: &'a [f64],
    u: &'a [f64],
    periodic: bool,
}

impl Faces<'_> {
    fn sample(&self, r: f64, z: f64) -> (f64, f64) {
        let (nr, nz) = (self.nr, self.nz);
        let (z0, z1) = (self.zf[0], self.zf[nz]);
        let z = if self.periodic { z0 + pymod(z - z0, z1 - z0) } else { clip(z, z0, z1) };
        let r = clip(r, 0.0, self.rf[nr]);
        let i = (searchsorted(self.rf, r) as i64 - 1).clamp(0, nr as i64 - 1) as usize;
        let j = (searchsorted(self.zf, z) as i64 - 1).clamp(0, nz as i64 - 1) as usize;
        let (ra, rb) = (self.rf[i], self.rf[i + 1]);
        let (sa, sb) = (0.5 * ra * ra, 0.5 * rb * rb);
        let (fa, fb) = (ra * self.v[i * nz + j], rb * self.v[(i + 1) * nz + j]);
        let s = 0.5 * r * r;
        let fr = fa + (fb - fa) * (s - sa) / (sb - sa);
        let ur = if r > 1e-12 { fr / r } else { 0.0 };
        let jn = if j + 1 < nz { j + 1 } else if self.periodic { 0 } else { j };
        let (ua, ub) = (self.u[i * nz + j], self.u[i * nz + jn]);
        let tz = (z - self.zf[j]) / (self.zf[j + 1] - self.zf[j]);
        (ur, ua + (ub - ua) * tz)
    }
}

struct Flow {
    u_max: f64,
    r: f64,
    u_star: f64,
}

impl Flow {
    fn u(&self, r: f64) -> f64 { self.u_max * pow(clip(1.0 - r / self.r, 0.0, 1.0), 1.0 / 7.0) }
    fn d_t(&self, r: f64) -> f64 {
        let y = clip(self.r - r, 0.0, self.r);
        let yplus = y * self.u_star / NU_AIR;
        let damp = 1.0 - exp(-yplus / 26.0);
        KAPPA * self.u_star * y * (1.0 - y / self.r) * (damp * damp) + 1e-12
    }
}

/// xoshiro256** seeded through splitmix64.
pub struct Rng([u64; 4]);

impl Rng {
    pub fn new(seed: u64, stream: u64) -> Rng {
        let mut x = seed ^ stream.wrapping_mul(0xD1B5_4A32_D192_ED03);
        let mut next = || {
            x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = x;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };
        Rng([next(), next(), next(), next()])
    }
    fn next(&mut self) -> u64 {
        let s = &mut self.0;
        let r = s[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = s[3].rotate_left(45);
        r
    }
    /// Two independent standard normals (Box-Muller).
    pub fn normal2(&mut self) -> (f64, f64) {
        let u1 = ((self.next() >> 11) + 1) as f64 * (1.0 / 9007199254740992.0);   // (0, 1]
        let u2 = (self.next() >> 11) as f64 * (1.0 / 9007199254740992.0);         // [0, 1)
        let rad = (-2.0 * log(u1)).sqrt();
        let th = 2.0 * PI * u2;
        (rad * cos(th), rad * sin(th))
    }
}

pub const EXITED: i32 = 1;
pub const WALL: i32 = 2;
pub const EMITTER: i32 = 3;
/// track_inertial only: left the cell back through its entrance (falling)
pub const FELL_BACK: i32 = 4;
const MAX_WRAPS: u32 = 3;

/// Scalars of one run (the `par` array of wck_ep_track, in this order).
pub struct Params {
    pub mobility: f64,
    pub s: f64,
    pub dt_max: f64,
    pub cfl: f64,
    pub settle: bool,
    pub u_max: f64,
    pub flow_r: f64,
    pub u_star: f64,
    pub max_steps: usize,
    pub n_classes: usize,
    pub seed: u64,
    /// back through the entrance: wrap into the previous (identical) period and
    /// track the offset, instead of folding onto the entrance plane
    pub wrap: bool,
}

/// Track every parcel through the cell. r/q are updated in place; state gets
/// 0 (still in the cell after max_steps), EXITED, WALL or EMITTER; wall/emit
/// (per class) and rho_acc/ion_acc (per cell, NOT yet divided by volume) are
/// added to. Returns the most steps any parcel took.
#[allow(clippy::too_many_arguments)]
pub fn track(nr: usize, nz: usize, rf: &[f64], zf: &[f64], rc: &[f64], zc: &[f64], periodic: bool,
             fields: [&[f64]; 6], dfield: &[f64], faces: (&[f64], &[f64]), conductors: &[(u32, [f64; 3])],
             p: &Params, p0: usize,
             r: &mut [f64], q: &mut [f64], a: &[f64], w: &[f64], cls: &[i32], state: &mut [i32],
             wall: &mut [f64], emit: &mut [f64], rho_acc: &mut [f64], ion_acc: &mut [f64]) -> usize {
    let (z0, z1) = (zf[0], zf[nz]);
    let period = z1 - z0;
    let mut zc_ext = Vec::with_capacity(nz + 2);
    if periodic {
        zc_ext.push(zc[nz - 1] - period);
        zc_ext.extend_from_slice(zc);
        zc_ext.push(zc[0] + period);
    } else {
        zc_ext.extend_from_slice(zc);
    }
    let fs = Field { nz, rc, zc_ext, periodic, zf0: z0, period, f: fields };
    let fc = if faces.0.is_empty() { None } else { Some(Faces { nr, nz, rf, zf, v: faces.0, u: faces.1, periodic }) };
    let has_gas = !fields[4].is_empty();
    let flow = Flow { u_max: p.u_max, r: p.flow_r, u_star: p.u_star };
    let sdfs: Vec<Sdf> = conductors.iter().map(|&(kind, c)| match kind {
        0 => Sdf::Disc { z0: c[0], r_end: c[1], a: c[2] },
        _ => Sdf::Rod { radius: c[0] },
    }).collect();
    let fs_d = Field { nz, rc, zc_ext: fs.zc_ext.clone(), periodic, zf0: z0, period, f: [dfield, &[], &[], &[], &[], &[]] };
    let d_eff = |rr: f64, zq: f64| -> f64 {
        let mut d = flow.d_t(rr);
        if !dfield.is_empty() {
            // a resolved flow's eddy diffusivity, blended into the analytic damped pipe
            // profile within y+ ~ 15-45 of the tube wall: the grid does not resolve the
            // viscous sublayer, and a cell-centre diffusivity there over-predicts deposition
            let mut o = [0.0f64; 6];
            fs_d.sample(rr, zq, &mut o);
            let yp = clip(flow.r - rr, 0.0, flow.r) * flow.u_star / NU_AIR;
            let w = clip((yp - 15.0) / 30.0, 0.0, 1.0);
            d = (1.0 - w) * d + w * maxi(o[0], 0.0);
        }
        if !sdfs.is_empty() {
            let mut y_e = f64::INFINITY;
            for sd in &sdfs {
                y_e = mini(y_e, maxi(sd.at(rr, zq), 0.0));
            }
            let damp = 1.0 - exp(-y_e * flow.u_star / NU_AIR / 26.0);
            d *= damp * damp;
        }
        d + 1e-12
    };
    let h_r: Vec<f64> = (0..nr).map(|i| rf[i + 1] - rf[i]).collect();
    let h_z: Vec<f64> = (0..nz).map(|j| zf[j + 1] - zf[j]).collect();
    let r_wall = rf[nr];
    let hd = 1e-5;
    let mut most = 0usize;
    let mut f = [0.0f64; 6];
    for k in 0..r.len() {
        let (ak, wk, ck) = (a[k], w[k], cls[k] as usize);
        let cun = cunningham(ak);
        let zm = cun / (6.0 * PI * MU_AIR * ak);
        let v_settle = if p.settle { (2.0 * RHO_WATER * G * (ak * ak) / (9.0 * MU_AIR)) * cun } else { 0.0 };
        let mut rng = Rng::new(p.seed, (p0 + k) as u64);
        let (mut rk, mut zk, mut qk) = (r[k], z0, q[k]);
        let mut back = 0u32;
        let mut st = 0;
        let mut steps = 0;
        while steps < p.max_steps {
            steps += 1;
            fs.sample(rk, zk, &mut f);
            if let Some(fc) = &fc { let (a_, b_) = fc.sample(rk, zk); f[4] = a_; f[5] = b_; }
            let (u_r, u_z) = if has_gas { (f[4], f[5]) } else { (0.0, flow.u(rk)) };
            let vr = u_r + zm * qk * f[0];
            let vz = u_z + zm * qk * f[1] - v_settle;
            let zz = z0 + pymod(zk - z0, period);
            let d = d_eff(rk, zz);
            let rlo = maxi(rk - hd, 0.0);
            let dd_dr = (d_eff(rk + hd, zz) - d_eff(rlo, zz)) / (rk + hd - rlo);
            let dd_dz = if sdfs.is_empty() { 0.0 } else { (d_eff(rk, zz + hd) - d_eff(rk, zz - hd)) / (2.0 * hd) };
            let ci = (searchsorted(rf, rk) as i64 - 1).clamp(0, nr as i64 - 1) as usize;
            let cj = (searchsorted(zf, zz) as i64 - 1).clamp(0, nz as i64 - 1) as usize;
            let h = mini(h_r[ci], h_z[cj]);
            let speed = hypot(vr, vz) + (2.0 * d / p.dt_max).sqrt();
            let dt = mini(p.dt_max, p.cfl * h / maxi(speed, 1e-12));
            let (q_new, dq_dt) = field_charge_step(ak, qk, f[2], f[3], p.mobility, p.s, dt);
            let cell = ci * nz + cj;
            rho_acc[cell] += wk * 0.5 * (qk + q_new) * dt;
            ion_acc[cell] += wk * dq_dt * dt;
            let drift_r = dd_dr + d / maxi(rk, 1e-9);
            let (n1, n2) = rng.normal2();
            let sd = (2.0 * d * dt).sqrt();
            let r_new = (rk + (vr + drift_r) * dt + sd * n1).abs();
            let z_new = zk + (vz + dd_dz) * dt + sd * n2;
            qk = q_new;
            rk = r_new;
            zk = z_new;
            if r_new >= r_wall {
                wall[ck] += wk;
                st = WALL;
                break;
            }
            let zw = z0 + pymod(z_new - z0, period);
            if sdfs.iter().any(|sd| sd.at(r_new, zw) < 0.0) {
                emit[ck] += wk;
                st = EMITTER;
                break;
            }
            if z_new >= z1 {
                if back > 0 {
                    back -= 1;
                    zk -= period;
                } else {
                    st = EXITED;
                    break;
                }
            }
            if zk < z0 {
                if p.wrap {
                    // into the previous, identical period: wrap and remember (see track_inertial)
                    back += 1;
                    zk += period;
                } else {
                    zk = z0;    // re-entering upstream is folded back to the entrance plane
                }
            }
        }
        r[k] = rk;
        q[k] = qk;
        state[k] = st;
        most = most.max(steps);
    }
    most
}

// ---------------------------------------------------------------------------
// Inertial drops: the particle's own velocity, and a stochastic model of the
// turbulent fluid velocity it sees
// ---------------------------------------------------------------------------
//
// The inertia-free tracker above cannot reproduce turbulent deposition: its
// tracers never cross the damped wall layer. Here each parcel carries its
// velocity v (3D, Cartesian in the cross-section) and the normalized fluid
// fluctuation it sees, w, a normalized Langevin (Ornstein-Uhlenbeck) process:
//
//   dw_i = -w_i dt / T_L + d(sigma_i)/dx_i dt + sqrt(2 / T_L) dW_i
//
// which is Thomson's well-mixed model for Gaussian turbulence with a
// position-dependent rms sigma (the drift term keeps a tracer distribution
// uniform). Wall statistics are the DNS fits of Kallio & Reeks (1989):
// wall-normal sigma+ = 0.005 y+^2 / (1 + 0.002923 y+^2.128) (used for both
// cross-section components), streamwise 0.4 y+ / (1 + 0.0239 y+^1.496),
// T_L+ = 10 (y+ < 5), 7.122 + 0.5731 y+ - 0.00129 y+^2 (to y+ = 100); in the
// core T_L = D_t / sigma^2, so far from walls a tracer diffuses with the same
// eddy diffusivity as the inertia-free model. The streamwise fluctuation is
// correlated with the wall-ward one (sweeps: rho_uv), the mean velocity near
// the tube wall follows Reichardt's law of the wall, and the drag is Stokes
// with Cunningham and Schiller-Naumann. Saffman shear lift near the tube wall
// (McLaughlin's correction, Mei's fit) and Brownian motion are included.
// Per step the OU and the drag relaxation are integrated exactly over dt.
// Validated against Liu & Agarwal (1974) in StoneLab's tests.

#[inline]
fn sig_n_plus(yp: f64) -> f64 { 0.005 * yp * yp / (1.0 + 0.002923 * pow(yp, 2.128)) }
#[inline]
fn sig_s_plus(yp: f64) -> f64 { 0.4 * yp / (1.0 + 0.0239 * pow(yp, 1.496)) }
#[inline]
fn tl_fit_plus(yp: f64) -> f64 {
    let y = mini(yp, 100.0);
    if y < 5.0 { 10.0 } else { 7.122 + 0.5731 * y - 0.00129 * y * y }
}
// The near-wall wall-normal velocity is far from Gaussian: its flatness is ~28 at
// y+ = 1, ~9 at y+ = 10 and ~3.8 at y+ = 30, its skewness +0.25 at the wall and
// -0.24 at y+ = 15 (Moser, Kim & Mansour 1999, channel DNS at Re_tau = 395). With
// `Inertia::wall_pdf` the fluid's wall-normal fluctuation is u_n = sigma_n g(w),
// w the Gaussian OU state, g(w) = c1 w + c2 (w^2 - 1) + c3 w^3 (Fleishman's power
// method, coefficients solved from the DNS S_v and F_v; tapered to Gaussian from
// y+ = 30 to 60). Thomson's (1987) well-mixed condition then fixes the drift of
// w in closed form (see `track_inertial`). Tabulated in y+ (tube wall), linear in between.
const NG_Y: [f64; 19] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 15.0, 20.0, 25.0, 30.0, 40.0, 50.0, 60.0];
const NG_C1: [f64; 19] = [0.122395, 0.183822, 0.241402, 0.292833, 0.338268, 0.41492, 0.473849, 0.522097, 0.560824, 0.624457,
                          0.676361, 0.720546, 0.774955, 0.842648, 0.888338, 0.91987, 0.966607, 0.986831, 1.0];
const NG_C2: [f64; 19] = [0.019393, 0.017791, 0.016271, 0.01467, 0.012907, 0.008825, 0.004136, -0.000836, -0.005704, -0.014434,
                          -0.021005, -0.025215, -0.027363, -0.023396, -0.014701, -0.004892, 0.008868, 0.00905, 0.0];
const NG_C3: [f64; 19] = [0.232848, 0.219601, 0.206822, 0.195109, 0.184523, 0.166145, 0.151557, 0.139297, 0.129237, 0.112259,
                          0.097985, 0.085536, 0.069847, 0.04978, 0.03586, 0.026024, 0.010984, 0.004344, 0.0];
const NG_Y_MAX: f64 = 60.0;

/// (c1, c2, c3) of the wall-normal transform at y+ (Gaussian, (1, 0, 0), from y+ = 60).
#[inline]
fn ng_coef(yp: f64) -> (f64, f64, f64) {
    if !(yp < NG_Y_MAX) {
        return (1.0, 0.0, 0.0);
    }
    let y = maxi(yp, 0.0);
    let mut i = 0;
    while i + 2 < NG_Y.len() && NG_Y[i + 1] <= y {
        i += 1;
    }
    let t = (y - NG_Y[i]) / (NG_Y[i + 1] - NG_Y[i]);
    (NG_C1[i] + t * (NG_C1[i + 1] - NG_C1[i]), NG_C2[i] + t * (NG_C2[i + 1] - NG_C2[i]),
     NG_C3[i] + t * (NG_C3[i + 1] - NG_C3[i]))
}

#[inline]
fn reichardt(yp: f64) -> f64 {
    log(1.0 + KAPPA * yp) / KAPPA + 7.8 * (1.0 - exp(-yp / 11.0) - yp / 11.0 * exp(-yp / 3.0))
}

/// Scalars of the inertial model (the `ipar` array of wck_ep_track_inertial).
pub struct Inertia {
    pub rho_p: f64,
    pub lift: bool,
    pub rho_uv: f64,
    pub brownian: bool,
    pub dt_tl: f64,
    /// gravity along +z when Params.settle (-9.81 for the upward-flowing tube)
    pub g_z: f64,
    /// cap the axial gas speed by the law of the wall within y+ < 50 of the tube
    /// wall (for gas fields that do not resolve the wall layer)
    pub wall_law: bool,
    /// the DNS (non-Gaussian) PDF of the wall-normal fluid velocity within y+ < 60 of
    /// the tube wall, in place of a Gaussian (see NG_Y). Off: the Gaussian model, bit for bit.
    pub wall_pdf: bool,
}

/// Like `track`, with inertia. v / wf are (n, 3) per parcel in the (r, theta, z)
/// frame at the cell entrance, updated in place; v[3k] NaN asks for a parcel at
/// rest relative to the gas, with w drawn from its stationary distribution.
#[allow(clippy::too_many_arguments)]
pub fn track_inertial(nr: usize, nz: usize, rf: &[f64], zf: &[f64], rc: &[f64], zc: &[f64], periodic: bool,
                      fields: [&[f64]; 6], dfield: &[f64], faces: (&[f64], &[f64]), conductors: &[(u32, [f64; 3])],
                      p: &Params, ip: &Inertia,
                      p0: usize,
                      r: &mut [f64], q: &mut [f64], v: &mut [f64], wf: &mut [f64], a: &[f64], w: &[f64], cls: &[i32],
                      state: &mut [i32], wall: &mut [f64], emit: &mut [f64], rho_acc: &mut [f64],
                      ion_acc: &mut [f64]) -> usize {
    let (z0, z1) = (zf[0], zf[nz]);
    let period = z1 - z0;
    let mut zc_ext = Vec::with_capacity(nz + 2);
    if periodic {
        zc_ext.push(zc[nz - 1] - period);
        zc_ext.extend_from_slice(zc);
        zc_ext.push(zc[0] + period);
    } else {
        zc_ext.extend_from_slice(zc);
    }
    let fs = Field { nz, rc, zc_ext, periodic, zf0: z0, period, f: fields };
    let fc = if faces.0.is_empty() { None } else { Some(Faces { nr, nz, rf, zf, v: faces.0, u: faces.1, periodic }) };
    let has_gas = !fields[4].is_empty();
    let flow = Flow { u_max: p.u_max, r: p.flow_r, u_star: p.u_star };
    let sdfs: Vec<Sdf> = conductors.iter().map(|&(kind, c)| match kind {
        0 => Sdf::Disc { z0: c[0], r_end: c[1], a: c[2] },
        _ => Sdf::Rod { radius: c[0] },
    }).collect();
    let us = p.u_star;
    let big_r = p.flow_r;
    let lv = NU_AIR / us;                 // viscous length
    let tv = NU_AIR / (us * us);          // viscous time
    let y_emit = |rr: f64, zq: f64| -> f64 {
        let mut y_e = f64::INFINITY;
        for sd in &sdfs {
            y_e = mini(y_e, maxi(sd.at(rr, zq), 0.0));
        }
        y_e
    };
    // wall distance for the turbulence statistics: the tube's smooth form
    // (R^2 - r^2) / 2R (no kink on the axis), soft-min with the conductors'
    let y_stat = |rr: f64, zq: f64| -> f64 {
        let yt = maxi((big_r * big_r - rr * rr) / (2.0 * big_r), 0.0);
        if sdfs.is_empty() {
            return yt;
        }
        let ye = y_emit(rr, zq);
        if !(ye < f64::INFINITY) {
            return yt;
        }
        let (a4, b4) = (pow(maxi(yt, 1e-12), -4.0), pow(maxi(ye, 1e-12), -4.0));
        pow(a4 + b4, -0.25)
    };
    let fs_d = Field { nz, rc, zc_ext: fs.zc_ext.clone(), periodic, zf0: z0, period, f: [dfield, &[], &[], &[], &[], &[]] };
    let d_eff = |rr: f64, zq: f64| -> f64 {
        let mut d = flow.d_t(rr);
        if !dfield.is_empty() {
            // a resolved flow's eddy diffusivity, blended into the analytic damped pipe
            // profile within y+ ~ 15-45 of the tube wall: the grid does not resolve the
            // viscous sublayer, and a cell-centre diffusivity there over-predicts deposition
            let mut o = [0.0f64; 6];
            fs_d.sample(rr, zq, &mut o);
            let yp = clip(flow.r - rr, 0.0, flow.r) * flow.u_star / NU_AIR;
            let w = clip((yp - 15.0) / 30.0, 0.0, 1.0);
            d = (1.0 - w) * d + w * maxi(o[0], 0.0);
        }
        if !sdfs.is_empty() {
            let damp = 1.0 - exp(-y_emit(rr, zq) * us / NU_AIR / 26.0);
            d *= damp * damp;
        }
        d + 1e-12
    };
    // Mixing length (as stonelab.ehd_flow: Nikuradse's pipe profile, kappa d near a
    // conductor). Away from walls the rms follows the local eddy diffusivity,
    // sigma ~ D / l_m (so T_L = D / sigma^2 = l_m^2 / D ~ 1 / |S|): in a disc wake,
    // where D is ~10x the pipe's, the wall fits' sigma with T_L = D / sigma^2 would
    // freeze each drop's fluctuation for ~1 s and break the well-mixed condition.
    // In the pipe core D / l_m is ~0.9 u*, the DNS fits' value.
    let l_mix = |rr: f64, zq: f64| -> f64 {
        let x = clip(1.0 - maxi(big_r - rr, 0.0) / big_r, 0.0, 1.0);
        let lp = big_r * (0.14 - 0.08 * x * x - 0.06 * x * x * x * x);
        if sdfs.is_empty() { lp } else { mini(lp, maxi(KAPPA * y_emit(rr, zq), 1e-9)) }
    };
    let s_mix = |rr: f64, zq: f64| d_eff(rr, zq) / maxi(l_mix(rr, zq), 1e-9);
    let sig_n = |rr: f64, zq: f64| maxi(us * sig_n_plus(y_stat(rr, zq) / lv), s_mix(rr, zq));
    let sig_s = |rr: f64, zq: f64| maxi(us * sig_s_plus(y_stat(rr, zq) / lv), s_mix(rr, zq));
    // mean axial gas velocity: the field's (or the pipe profile's), capped by
    // the law of the wall near the tube wall (the grid does not resolve the
    // viscous sublayer)
    let u_wall = |rr: f64| us * reichardt(maxi(big_r - rr, 0.0) / lv);
    let h_r: Vec<f64> = (0..nr).map(|i| rf[i + 1] - rf[i]).collect();
    let h_z: Vec<f64> = (0..nz).map(|j| zf[j + 1] - zf[j]).collect();
    let r_wall = rf[nr];
    let hd = 1e-5;
    let mut most = 0usize;
    let mut f = [0.0f64; 6];
    for k in 0..r.len() {
        let (ak, wk, ck) = (a[k], w[k], cls[k] as usize);
        let cun = cunningham(ak);
        let zm = cun / (6.0 * PI * MU_AIR * ak);
        let mass = 4.0 / 3.0 * PI * ak * ak * ak * ip.rho_p;
        let tau0 = mass * zm;                         // Stokes relaxation time, with Cunningham
        let d_b = K_BOLTZMANN * T_GAS * zm;           // Brownian diffusivity
        let mut rng = Rng::new(p.seed, (p0 + k) as u64);
        // Cartesian state: the parcel enters at azimuth 0
        let (mut x, mut y, mut zk, mut qk) = (r[k], 0.0f64, z0, q[k]);
        let mut vel = [v[3 * k], v[3 * k + 1], v[3 * k + 2]];
        let mut ww = [wf[3 * k], wf[3 * k + 1], wf[3 * k + 2]];
        if vel[0].is_nan() {
            let (n1, n2) = rng.normal2();
            let (n3, _) = rng.normal2();
            ww = [n1, n2, n3];
            fs.sample(x, zk, &mut f);
            if let Some(fc) = &fc { let (a_, b_) = fc.sample(x, zk); f[4] = a_; f[5] = b_; }
            let uz = if has_gas { f[5] } else { flow.u(x) };
            let ur = if has_gas { f[4] } else { 0.0 };
            let uz0 = if ip.wall_law && maxi(big_r - x, 0.0) / lv < 50.0 { mini(uz, u_wall(x)) } else { uz };
            vel = [ur, 0.0, uz0];
        }
        let mut back = 0u32;          // periods below the one being tracked
        let mut st = 0;
        let mut steps = 0;
        while steps < p.max_steps {
            steps += 1;
            let rr = hypot(x, y);
            let (ex, ey) = if rr > 1e-12 { (x / rr, y / rr) } else { (1.0, 0.0) };
            let zz = z0 + pymod(zk - z0, period);
            fs.sample(rr, zk, &mut f);
            if let Some(fc) = &fc { let (a_, b_) = fc.sample(rr, zk); f[4] = a_; f[5] = b_; }
            let (ur_m, uz_field) = if has_gas { (f[4], f[5]) } else { (0.0, flow.u(rr)) };
            // the law of the wall holds in the wall layer only (y+ < 50); beyond it the
            // field's velocity stands (e.g. the jet through the gap at a disc edge)
            let uzw = u_wall(rr);
            let near = ip.wall_law && maxi(big_r - rr, 0.0) / lv < 50.0 && uzw < uz_field;
            let uz_m = if near { uzw } else { uz_field };
            // turbulence statistics here
            let sn = sig_n(rr, zz);
            let ss = sig_s(rr, zz);
            let rlo = maxi(rr - hd, 0.0);
            let dsn_dr = (sig_n(rr + hd, zz) - sig_n(rlo, zz)) / (rr + hd - rlo);
            let dss_dz = if sdfs.is_empty() { 0.0 } else { (sig_s(rr, zz + hd) - sig_s(rr, zz - hd)) / (2.0 * hd) };
            let d_here = d_eff(rr, zz);
            let tl = if s_mix(rr, zz) >= us * sig_n_plus(y_stat(rr, zz) / lv) {
                d_here / maxi(sn * sn, 1e-30)                 // mixing-length turbulence: T_L = l_m^2 / D
            } else {
                maxi(tl_fit_plus(y_stat(rr, zz) / lv) * tv, d_here / maxi(sn * sn, 1e-30))
            };
            // step: the cell CFL of the inertia-free tracker, and a fraction of T_L
            let ci = (searchsorted(rf, rr) as i64 - 1).clamp(0, nr as i64 - 1) as usize;
            let cj = (searchsorted(zf, zz) as i64 - 1).clamp(0, nz as i64 - 1) as usize;
            let h = mini(h_r[ci], h_z[cj]);
            let speed = hypot(hypot(vel[0], vel[1]), vel[2]) + sn + ss;
            let dt = mini(mini(p.dt_max, p.cfl * h / maxi(speed, 1e-12)), ip.dt_tl * tl);
            // fluid velocity seen: exact OU update of w
            let e = exp(-dt / tl);
            let c = (1.0 - e * e).sqrt();
            let (n1, n2) = rng.normal2();
            let (n3, n4) = rng.normal2();
            let (n5, n6) = rng.normal2();
            let yt_p = maxi((big_r * big_r - rr * rr) / (2.0 * big_r), 0.0) / lv;   // tube-wall y+ (as y_stat)
            let (w_out, un_x, un_y);
            if ip.wall_pdf && yt_p < NG_Y_MAX {
                // Non-Gaussian wall-normal velocity u_r = sn g(w_r), g = c1 w + c2 (w^2 - 1) + c3 w^3.
                // Well mixed (uniform tracers, w ~ N(0, 1) everywhere) when w_r drifts by
                //   a = d/dr(sn c1) + d/dr(sn c2) w + d/dr(sn c3) (w^2 + 2) + sn / r (h - 1),
                //   h = c1 + c2 w + c3 (w^2 + 2)
                // (the stationary Fokker-Planck equation in (x, w); the Gaussian case, c = (1, 0, 0),
                // is the dsn_dr drift above). The OU time of w_r is scaled so u_r keeps the
                // Lagrangian integral time tl: corr(g(w)) integrates to i_g * T, Hermite weights.
                let (c1, c2, c3) = ng_coef(yt_p);
                let rhi = rr + hd;
                let (p1, p2, p3) = ng_coef(maxi((big_r * big_r - rhi * rhi) / (2.0 * big_r), 0.0) / lv);
                let (m1, m2, m3) = ng_coef(maxi((big_r * big_r - rlo * rlo) / (2.0 * big_r), 0.0) / lv);
                let (snp, snm) = (sig_n(rhi, zz), sig_n(rlo, zz));
                let inv = 1.0 / (rhi - rlo);
                let (d1, d2, d3) = ((snp * p1 - snm * m1) * inv, (snp * p2 - snm * m2) * inv, (snp * p3 - snm * m3) * inv);
                let wr = ww[0] * ex + ww[1] * ey;
                let wt = -ww[0] * ey + ww[1] * ex;
                let i_g = (c1 + 3.0 * c3) * (c1 + 3.0 * c3) + c2 * c2 + 2.0 * c3 * c3;
                let tr = tl / i_g;
                let er = exp(-dt / tr);
                let cr = (1.0 - er * er).sqrt();
                let w2 = wr * wr + 2.0;
                let h = c1 + c2 * wr + c3 * w2;
                let adr = d1 + d2 * wr + d3 * w2 + sn / maxi(rr, 1e-12) * (h - 1.0);
                let wr1 = wr * er + adr * tr * (1.0 - er) + cr * n1;
                let wt1 = wt * e + c * n2;
                ww[0] = wr1 * ex - wt1 * ey;
                ww[1] = wr1 * ey + wt1 * ex;
                ww[2] = ww[2] * e + dss_dz * tl * (1.0 - e) + c * n3;
                let ur_f = sn * (c1 * wr1 + c2 * (wr1 * wr1 - 1.0) + c3 * wr1 * wr1 * wr1);
                w_out = wr1;
                un_x = ur_f * ex - sn * wt1 * ey;
                un_y = ur_f * ey + sn * wt1 * ex;
            } else {
                let gx = dsn_dr * ex;
                let gy = dsn_dr * ey;
                ww[0] = ww[0] * e + gx * tl * (1.0 - e) + c * n1;
                ww[1] = ww[1] * e + gy * tl * (1.0 - e) + c * n2;
                ww[2] = ww[2] * e + dss_dz * tl * (1.0 - e) + c * n3;
                w_out = ww[0] * ex + ww[1] * ey;      // wall-ward (radially outward) component
                un_x = sn * ww[0];
                un_y = sn * ww[1];
            }
            let rho = ip.rho_uv * mini(1.0, 2.0 * (1.0 - mini(rr / big_r, 1.0)));
            let uf = [ur_m * ex + un_x, ur_m * ey + un_y,
                      uz_m + ss * (rho * w_out + (1.0 - rho * rho).sqrt() * ww[2])];
            // drag relaxation time (Schiller-Naumann above Re_p ~ 1)
            let slip = [uf[0] - vel[0], uf[1] - vel[1], uf[2] - vel[2]];
            let re_p = 2.0 * ak * hypot(hypot(slip[0], slip[1]), slip[2]) / NU_AIR;
            let tau = tau0 / (1.0 + 0.15 * pow(re_p, 0.687));
            // accelerations other than drag: electric, gravity, lift
            let ae = qk / mass;
            let mut acc = [ae * f[0] * ex, ae * f[0] * ey, ae * f[1] + if p.settle { ip.g_z } else { 0.0 }];
            if ip.lift && near {
                let gsh = (u_wall(rr - hd) - u_wall(rr + hd)).abs() / (2.0 * hd);   // dU/dy
                let sl = slip[2];
                let mut fl = 1.615 * MU_AIR * (2.0 * ak) * (2.0 * ak) * (gsh / NU_AIR).sqrt() * sl;
                let eps = (gsh * 4.0 * ak * ak / NU_AIR).sqrt() / maxi(sl.abs() * 2.0 * ak / NU_AIR, 1e-30);
                let j = 0.6765 * (1.0 + libm::tanh(2.5 * libm::log10(maxi(eps, 1e-30)) + 0.191))
                    * (0.667 + libm::tanh(6.0 * (eps - 0.32)));
                fl *= j / 2.255;
                // + toward higher gas speed (away from the wall, -e_r) for a lagging drop
                acc[0] -= fl / mass * ex;
                acc[1] -= fl / mass * ey;
            }
            let ep = exp(-dt / tau);
            let om = tau * (1.0 - ep);
            let mut pos = [x, y, zk];
            for i in 0..3 {
                let ut = uf[i] + tau * acc[i];
                pos[i] += ut * dt + (vel[i] - ut) * om;
                vel[i] = ut + (vel[i] - ut) * ep;
            }
            if ip.brownian {
                let sb = (2.0 * d_b * dt).sqrt();
                pos[0] += sb * n4;
                pos[1] += sb * n5;
                pos[2] += sb * n6;
            }
            // charging and residence-weighted accumulation (cell of the step's start)
            let (q_new, dq_dt) = field_charge_step(ak, qk, f[2], f[3], p.mobility, p.s, dt);
            let cell = ci * nz + cj;
            rho_acc[cell] += wk * 0.5 * (qk + q_new) * dt;
            ion_acc[cell] += wk * dq_dt * dt;
            qk = q_new;
            x = pos[0];
            y = pos[1];
            zk = pos[2];
            let r_new = hypot(x, y);
            if r_new >= r_wall - ak {
                wall[ck] += wk;
                st = WALL;
                break;
            }
            let zw = z0 + pymod(zk - z0, period);
            if sdfs.iter().any(|sd| sd.at(r_new, zw) < ak) {
                emit[ck] += wk;
                st = EMITTER;
                break;
            }
            if zk >= z1 {
                if back > 0 {
                    // up out of the previous period it had wrapped into: back in this one
                    back -= 1;
                    zk -= period;
                } else {
                    st = EXITED;
                    break;
                }
            }
            if zk < z0 {
                // Back through the entrance: in a periodic stack that is the previous,
                // identical period, so wrap and remember it (recirculation behind a disc
                // crosses the plane back and forth). A drop MAX_WRAPS periods down is
                // falling out of the section: it leaves as FELL_BACK. (Folding onto the
                // entrance plane, as the tracer does, would pin a falling drop there.)
                back += 1;
                if back > MAX_WRAPS {
                    st = FELL_BACK;
                    break;
                }
                zk += period;
            }
        }
        // back to the (r, theta, z) frame
        let rr = hypot(x, y);
        let (ex, ey) = if rr > 1e-12 { (x / rr, y / rr) } else { (1.0, 0.0) };
        r[k] = rr;
        q[k] = qk;
        v[3 * k] = vel[0] * ex + vel[1] * ey;
        v[3 * k + 1] = -vel[0] * ey + vel[1] * ex;
        v[3 * k + 2] = vel[2];
        wf[3 * k] = ww[0] * ex + ww[1] * ey;
        wf[3 * k + 1] = -ww[0] * ey + ww[1] * ex;
        wf[3 * k + 2] = ww[2];
        state[k] = st;
        most = most.max(steps);
    }
    most
}

unsafe fn sl<'a>(p: *const f64, n: usize) -> &'a [f64] {
    if p.is_null() || n == 0 { &[] } else { std::slice::from_raw_parts(p, n) }
}

unsafe fn slm<'a, T>(p: *mut T, n: usize) -> &'a mut [T] {
    if n == 0 { &mut [] } else { std::slice::from_raw_parts_mut(p, n) }
}

/// One period of track_period. grid: rf (nr+1), zf (nz+1), rc (nr), zc (nz);
/// fields: 6 x nr*nz f64 at fld (Er, Ez, E, n, ur, uz; with_gas = 2: a 7th, the
/// gas's eddy diffusivity, replaces the pipe model's; with_gas = 0: only the
/// first four, the gas follows the pipe profile); conductors: kinds (0 disc,
/// 1 rod) and 3 params each; par: mobility, s, dt_max, cfl, settle, U_max,
/// R, u_star, max_steps, n_classes, wrap; seed as two u32 halves. Returns the most
/// steps any parcel took. p0: the index of the first parcel (its random stream),
/// so a run split into chunks draws what the whole run draws.
#[no_mangle]
pub unsafe extern "C" fn wck_ep_track(nr: usize, nz: usize, rf: *const f64, zf: *const f64, rc: *const f64, zc: *const f64,
                                      periodic: u32, fld: *const f64, with_gas: u32, n_cond: usize, kinds: *const u32,
                                      cpar: *const f64, par: *const f64, seed_lo: u32, seed_hi: u32, p0: usize, n: usize,
                                      r: *mut f64, q: *mut f64, a: *const f64, w: *const f64, cls: *const i32,
                                      state: *mut i32, wall: *mut f64, emit: *mut f64, rho_acc: *mut f64,
                                      ion_acc: *mut f64) -> u32 {
    let nc = nr * nz;
    let fl = |k: usize| sl(fld.add(k * nc), nc);
    // with_gas bits: 1 the gas velocity (cells), 2 its eddy diffusivity (a 7th cell field),
    // 4 its face values (v: (nr + 1) x nz, then u: nr x nz, after the cell fields)
    let fields = [fl(0), fl(1), fl(2), fl(3), if with_gas & 1 != 0 { fl(4) } else { &[] }, if with_gas & 1 != 0 { fl(5) } else { &[] }];
    let dfield = if with_gas & 2 != 0 { fl(6) } else { &[] };
    let fo = if with_gas & 2 != 0 { 7 * nc } else { 6 * nc };
    let faces = if with_gas & 4 != 0 { (sl(fld.add(fo), (nr + 1) * nz), sl(fld.add(fo + (nr + 1) * nz), nc)) } else { (&[][..], &[][..]) };
    let pp = sl(par, 11);
    let p = Params {
        mobility: pp[0], s: pp[1], dt_max: pp[2], cfl: pp[3], settle: pp[4] != 0.0, u_max: pp[5], flow_r: pp[6],
        u_star: pp[7], max_steps: pp[8] as usize, n_classes: pp[9] as usize,
        seed: (seed_lo as u64) | ((seed_hi as u64) << 32), wrap: pp[10] != 0.0,
    };
    let conductors: Vec<(u32, [f64; 3])> = (0..n_cond)
        .map(|c| (*kinds.add(c), [*cpar.add(3 * c), *cpar.add(3 * c + 1), *cpar.add(3 * c + 2)]))
        .collect();
    let cls_ = if n == 0 { &[][..] } else { std::slice::from_raw_parts(cls, n) };
    track(nr, nz, sl(rf, nr + 1), sl(zf, nz + 1), sl(rc, nr), sl(zc, nz), periodic != 0, fields, dfield, faces, &conductors, &p, p0,
          slm(r, n), slm(q, n), sl(a, n), sl(w, n), cls_, slm(state, n),
          slm(wall, p.n_classes), slm(emit, p.n_classes), slm(rho_acc, nc), slm(ion_acc, nc)) as u32
}

/// track_inertial: wck_ep_track's arguments, plus ipar (rho_p, lift, rho_uv,
/// brownian, dt_tl, g_z, flags: 1 wall_law + 2 wall_pdf) and the per-parcel v, wf (n x 3, in/out).
#[no_mangle]
pub unsafe extern "C" fn wck_ep_track_inertial(nr: usize, nz: usize, rf: *const f64, zf: *const f64, rc: *const f64,
                                               zc: *const f64, periodic: u32, fld: *const f64, with_gas: u32,
                                               n_cond: usize, kinds: *const u32, cpar: *const f64, par: *const f64,
                                               ipar: *const f64, seed_lo: u32, seed_hi: u32, p0: usize, n: usize,
                                               r: *mut f64, q: *mut f64, v: *mut f64, wf: *mut f64, a: *const f64,
                                               w: *const f64, cls: *const i32, state: *mut i32, wall: *mut f64,
                                               emit: *mut f64, rho_acc: *mut f64, ion_acc: *mut f64) -> u32 {
    let nc = nr * nz;
    let fl = |k: usize| sl(fld.add(k * nc), nc);
    // with_gas bits: 1 the gas velocity (cells), 2 its eddy diffusivity (a 7th cell field),
    // 4 its face values (v: (nr + 1) x nz, then u: nr x nz, after the cell fields)
    let fields = [fl(0), fl(1), fl(2), fl(3), if with_gas & 1 != 0 { fl(4) } else { &[] }, if with_gas & 1 != 0 { fl(5) } else { &[] }];
    let dfield = if with_gas & 2 != 0 { fl(6) } else { &[] };
    let fo = if with_gas & 2 != 0 { 7 * nc } else { 6 * nc };
    let faces = if with_gas & 4 != 0 { (sl(fld.add(fo), (nr + 1) * nz), sl(fld.add(fo + (nr + 1) * nz), nc)) } else { (&[][..], &[][..]) };
    let pp = sl(par, 11);
    let p = Params {
        mobility: pp[0], s: pp[1], dt_max: pp[2], cfl: pp[3], settle: pp[4] != 0.0, u_max: pp[5], flow_r: pp[6],
        u_star: pp[7], max_steps: pp[8] as usize, n_classes: pp[9] as usize,
        seed: (seed_lo as u64) | ((seed_hi as u64) << 32), wrap: pp[10] != 0.0,
    };
    let ii = sl(ipar, 7);
    // ii[6] holds flags (an f64 small integer, so the export's arity is unchanged and the
    // old values 0 / 1 mean what they did): 1 wall_law, 2 wall_pdf
    let flags = if ii[6] >= 0.0 && ii[6] < 256.0 { ii[6] as u32 } else { 0 };
    let ip = Inertia { rho_p: ii[0], lift: ii[1] != 0.0, rho_uv: ii[2], brownian: ii[3] != 0.0, dt_tl: ii[4], g_z: ii[5],
                       wall_law: flags & 1 != 0, wall_pdf: flags & 2 != 0 };
    let conductors: Vec<(u32, [f64; 3])> = (0..n_cond)
        .map(|c| (*kinds.add(c), [*cpar.add(3 * c), *cpar.add(3 * c + 1), *cpar.add(3 * c + 2)]))
        .collect();
    let cls_ = if n == 0 { &[][..] } else { std::slice::from_raw_parts(cls, n) };
    track_inertial(nr, nz, sl(rf, nr + 1), sl(zf, nz + 1), sl(rc, nr), sl(zc, nz), periodic != 0, fields, dfield, faces, &conductors,
                   &p, &ip, p0, slm(r, n), slm(q, n), slm(v, 3 * n), slm(wf, 3 * n), sl(a, n), sl(w, n), cls_,
                   slm(state, n), slm(wall, p.n_classes), slm(emit, p.n_classes), slm(rho_acc, nc),
                   slm(ion_acc, nc)) as u32
}

/// field_charge_step over arrays (a test hook against the Python reference).
#[no_mangle]
pub unsafe extern "C" fn wck_ep_charge(n: usize, a: *const f64, q: *const f64, e: *const f64, n_ion: *const f64,
                                       mobility: f64, s: f64, dt: f64, q_new: *mut f64, dq: *mut f64) {
    for k in 0..n {
        let (x, y) = field_charge_step(*a.add(k), *q.add(k), *e.add(k), *n_ion.add(k), mobility, s, dt);
        *q_new.add(k) = x;
        *dq.add(k) = y;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wall_pdf_transform_has_unit_variance_and_is_monotone() {
        for i in 0..NG_Y.len() {
            let (c1, c2, c3) = (NG_C1[i], NG_C2[i], NG_C3[i]);
            let var = c1 * c1 + 6.0 * c1 * c3 + 2.0 * c2 * c2 + 15.0 * c3 * c3;
            assert!((var - 1.0).abs() < 1e-5, "y+ {}: variance {}", NG_Y[i], var);
            assert!(c1 > 0.0 && c3 >= 0.0 && c2 * c2 <= 3.0 * c1 * c3 + 1e-12, "y+ {}: g not monotone", NG_Y[i]);
        }
        assert_eq!(ng_coef(60.0), (1.0, 0.0, 0.0));
        assert_eq!(ng_coef(1e9), (1.0, 0.0, 0.0));
        let (a, _, _) = ng_coef(0.75);
        assert!((a - 0.5 * (NG_C1[1] + NG_C1[2])).abs() < 1e-12);
    }
}
