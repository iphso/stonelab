import { uniformStruct, type KernelSpec } from "webgpu-compute-kit";

/** Extended Lengyel model, one operating point per invocation (f32). Same algebra and iteration
 * counts as plasma/lengyel.ts (the float64 reference, itself checked against the reference implementation);
 * the differences are all about f32 range:
 *   - n in 1e20 m^-3, q in GW/m^2 for the Lengyel balance, L_INT scaled by 1e22, so
 *     k * L_INT (2 kappa n^2 T^2 L, ~1e48 * 1e-28 in SI) lands at O(1e1..1e3);
 *   - every product of tiny constants (e^4/eps0^2 in nu_ee, m_i/e in the two-point model and
 *     the Larmor radius, the D2 flux-to-pressure factor) is folded on the CPU in float64 and
 *     passed as one uniform.
 *
 * Inputs (8 floats per point): P_sep [MW], n_sep [1e20], I_p [MA], b_div, L_par [m],
 * L_omp->xpt [m], f_mom at onset, B_axis [T]. Outputs: LENGYEL_OUTPUTS, 16 floats per point.
 *
 * Atomic table (per species, N = params.nTable entries each): Te, LzSqrtTe*1e22, its slopes,
 * its cumulative integral from Te[0], <Z>, <Z> slopes -- 6N floats; seed species first, then
 * fixed. */

export const LENGYEL_INPUTS = ["Psep_MW", "nsep_20", "Ip_MA", "b_div", "L_par", "L_omp_xpt", "f_mom", "B_axis"] as const;
export const LENGYEL_OUTPUTS = [
  "c_z", "f_rad_SOL", "lambda_q_mm", "p_div_Pa", "T_sep_eV", "alpha_t", "zeff_div", "zeff_sep",
  "q_par_GW", "T_div_eV", "q_target_GW", "f_pow", "f_rad_above_xpt", "q_perp_target_MW", "T_target_eV", "n_target_20",
] as const;
export const LENGYEL_IN_STRIDE = 8;
export const LENGYEL_OUT_STRIDE = 16;
export const LENGYEL_TABLE_ROWS = 6;
export const LENGYEL_WORKGROUP = 64;

export const LENGYEL_PARAMS = uniformStruct([
  ["nPoints", "u32"],
  ["nTable", "u32"],
  ["nSeed", "u32"],
  ["nFixed", "u32"],
  ["seedW", "vec4f"],
  ["fixedW", "vec4f"],
  ["majorRadius", "f32"],
  ["minorRadius", "f32"],
  ["arealElongation", "f32"],
  ["elongationRatio", "f32"],
  ["triangularity", "f32"],
  ["ratioBp", "f32"],
  ["fShare", "f32"],
  ["gamma", "f32"],
  ["cDiv", "f32"],
  ["cMain", "f32"],
  ["fCond", "f32"],
  ["nIter", "u32"],
  ["nAlpha", "u32"],
  /** sqrt(m_i / e): rho = cLarmor sqrt(T[eV]) / B. */
  ["cLarmor", "f32"],
  /** 8 m_i / (gamma^2 e) * 1e18: T_t,basic[eV] = cTt q[GW]^2 / p[Pa]^2. */
  ["cTt", "f32"],
  /** 2e20 e: p[Pa] = cP n20 T[eV]. */
  ["cP", "f32"],
  /** 1.02 nu_ee-prefactor * 1e20 * (m_e/m_i) / sqrt(e/m_i) * 2: alpha_t = cAlpha n20 lnL f(Z) qcyl^2 R / T^2. */
  ["cAlpha", "f32"],
  /** sqrt(2 e / m_i): c_s = cCs sqrt(T_t). */
  ["cCs", "f32"],
  /** 1e9 / (e 1e20): n_t[1e20] = cNt q_t[GW] / (gamma T_t c_s). */
  ["cNt", "f32"],
  /** 1e20 sin(theta) / fluxToPa: p_div = cPdiv n_t[1e20] c_s. */
  ["cPdiv", "f32"],
  ["sinTheta", "f32"],
  ["mu0", "f32"],
  ["fmomA", "f32"],
  ["fmomW", "f32"],
  ["fmomS", "f32"],
  ["fpowA", "f32"],
  ["fpowW", "f32"],
  ["fpowS", "f32"],
  ["fdensA", "f32"],
  ["fdensW", "f32"],
  ["fdensS", "f32"],
] as const);

export const LENGYEL = {
  label: "extended-lengyel",
  workgroupSize: LENGYEL_WORKGROUP,
  bindings: {
    params: { uniform: LENGYEL_PARAMS },
    table: { storage: "array<f32>" },
    points: { storage: "array<f32>" },
    results: { storage: "array<f32>", access: "read_write" },
  },
  preamble: /* wgsl */ `
const PI: f32 = 3.14159265358979;
const KAPPA_E0: f32 = 2390.0;

// Species s's rows: 0 Te, 1 y, 2 slope, 3 cumulative integral, 4 <Z>, 5 <Z> slope.
fn row(s: u32, r: u32) -> u32 { return (s * 6u + r) * params.nTable; }

fn cellOf(s: u32, T: f32) -> u32 {
  let te = row(s, 0u);
  var lo = 0u;
  var hi = params.nTable - 1u;
  if (T <= table[te]) { return 0u; }
  if (T >= table[te + hi]) { return hi - 1u; }
  while (hi - lo > 1u) {
    let mid = (lo + hi) / 2u;
    if (table[te + mid] <= T) { lo = mid; } else { hi = mid; }
  }
  return lo;
}

// Hermite pieces of the not-a-knot spline, rows (yRow, sRow), cell i, fraction t.
fn hermite(s: u32, yRow: u32, sRow: u32, i: u32, t: f32, h: f32) -> f32 {
  let y0 = table[row(s, yRow) + i];
  let y1 = table[row(s, yRow) + i + 1u];
  let m0 = table[row(s, sRow) + i] * h;
  let m1 = table[row(s, sRow) + i + 1u] * h;
  let t2 = t * t;
  let t3 = t2 * t;
  return (2.0 * t3 - 3.0 * t2 + 1.0) * y0 + (t3 - 2.0 * t2 + t) * m0 + (-2.0 * t3 + 3.0 * t2) * y1 + (t3 - t2) * m1;
}

fn cellIntegral(s: u32, i: u32, t: f32, h: f32) -> f32 {
  let y0 = table[row(s, 1u) + i];
  let y1 = table[row(s, 1u) + i + 1u];
  let m0 = table[row(s, 2u) + i] * h;
  let m1 = table[row(s, 2u) + i + 1u] * h;
  let t2 = t * t;
  let t3 = t2 * t;
  let t4 = t3 * t;
  return h * (y0 * (t4 / 2.0 - t3 + t) + m0 * (t4 / 4.0 - 2.0 * t3 / 3.0 + t2 / 2.0) + y1 * (-t4 / 2.0 + t3) + m1 * (t4 / 4.0 - t3 / 3.0));
}

// Antiderivative of L_z sqrt(T) * 1e22 from Te[0] (zero below the table, flat above it).
fn antider(s: u32, T: f32) -> f32 {
  let te = row(s, 0u);
  let n = params.nTable;
  if (T <= table[te]) { return 0.0; }
  if (T >= table[te + n - 1u]) { return table[row(s, 3u) + n - 1u]; }
  let i = cellOf(s, T);
  let h = table[te + i + 1u] - table[te + i];
  return table[row(s, 3u) + i] + cellIntegral(s, i, (T - table[te + i]) / h, h);
}

fn charge(s: u32, Traw: f32) -> f32 {
  let te = row(s, 0u);
  let T = clamp(Traw, table[te], table[te + params.nTable - 1u]);
  let i = cellOf(s, T);
  let h = table[te + i + 1u] - table[te + i];
  return hermite(s, 4u, 5u, i, (T - table[te + i]) / h, h);
}

fn weight(s: u32) -> f32 {
  if (s < params.nSeed) { return params.seedW[s]; }
  return params.fixedW[s - params.nSeed];
}

// sum_s w_s L_INT,s(a, max(b, a)) over the seed (first = 0u) or fixed (first = nSeed) species.
fn mixLint(first: u32, count: u32, a: f32, b: f32) -> f32 {
  let hi = max(a, b);
  var acc = 0.0;
  for (var s = first; s < first + count; s++) { acc += weight(s) * (antider(s, hi) - antider(s, a)); }
  return acc;
}
fn mixZ(first: u32, count: u32, T: f32) -> f32 {
  var acc = 0.0;
  for (var s = first; s < first + count; s++) {
    let z = charge(s, T);
    acc += weight(s) * z * (z - 1.0);
  }
  return acc;
}
fn zEff(T: f32, cz: f32) -> f32 {
  return 1.0 + cz * mixZ(0u, params.nSeed, T) + mixZ(params.nSeed, params.nFixed, T);
}
fn fitFn(T: f32, A: f32, W: f32, S: f32) -> f32 { return 1.0 - A * pow(1.0 - exp(-T / W), S); }
fn shapeFactor(k: f32, d: f32) -> f32 { return (1.0 + k * k * (1.0 + 2.0 * d * d - 1.2 * d * d * d)) / 2.0; }
`,
  body: /* wgsl */ `
if (index >= params.nPoints) { return; }
let ib = index * ${LENGYEL_IN_STRIDE}u;
let Psep = points[ib] * 1e6;
let n20 = points[ib + 1u];
let IpA = points[ib + 2u] * 1e6;
let b = points[ib + 3u];
let L = points[ib + 4u];
let Ldiv = L - points[ib + 5u];
let fmom = points[ib + 6u];
let B0 = points[ib + 7u];

// Shape (plasma/shaping.ts).
let R = params.majorRadius;
let a = params.minorRadius;
let kA = params.arealElongation;
let k95 = kA / params.elongationRatio;
let dl = params.triangularity;
let Bpa = params.mu0 * IpA / (2.0 * PI * a * sqrt(shapeFactor(kA, dl)));
let c2 = sqrt(shapeFactor(k95, dl));
let qcyl = B0 / (params.mu0 * IpA / (2.0 * PI * a * c2)) * (a / R) * c2;
let BpOmp = params.mu0 * IpA / (2.0 * PI * a);
let BtOmp = B0 * (R / (R + a));
let pitch = sqrt(BtOmp * BtOmp + BpOmp * BpOmp) / BpOmp;

// Convection layer fits at detachment onset.
let Tt = -params.fmomW * log(1.0 - pow((1.0 - fmom) / params.fmomA, 1.0 / params.fmomS));
let fmomFit = fitFn(Tt, params.fmomA, params.fmomW, params.fmomS);
let fpowConv = fitFn(Tt, params.fpowA, params.fpowW, params.fpowS);
let fdens = fitFn(Tt, params.fdensA, params.fdensW, params.fdensS);
let Tcc = Tt / ((1.0 - fmomFit) / (2.0 * fdens));

var Tsep = 100.0;
var alpha = 0.0;
var lambdaQ = 0.0;
var qPar = 0.0;  // GW/m^2
var cz = 0.0;
var fradMain = 0.0;
var Tdiv = 0.0;
var fpow = 0.0;
var qt = 0.0;
var zDiv = 1.0;
var zSep = 1.0;
for (var ia = 0u; ia < params.nAlpha; ia++) {
  let rho = params.cLarmor * sqrt(Tsep) / Bpa;
  let lambdaAvg = (2.0 / 7.0) * 2.1 * (1.0 + 2.1 * pow(alpha, 1.7)) * rho;
  lambdaQ = lambdaAvg / (params.ratioBp * (R + a) / R);
  qPar = Psep * params.fShare / (2.0 * PI * (R + a) * lambdaQ) * pitch * 1e-9;
  zDiv = 1.0;
  for (var it = 0u; it < params.nIter; it++) {
    let kappa = KAPPA_E0 / (0.672 + 0.076 * sqrt(zDiv) + 0.252 * zDiv);
    Tdiv = pow(pow(Tcc, 3.5) + params.cDiv * params.fCond * (qPar * 1e9 / b) * Ldiv / kappa, 2.0 / 7.0);
    Tsep = pow(pow(Tdiv, 3.5) + params.cMain * params.fCond * qPar * 1e9 * (L - Ldiv) / kappa, 2.0 / 7.0);
    let psep = params.cP * n20 * Tsep;
    let TtBasic = params.cTt * qPar * qPar / (psep * psep);
    fpow = max(0.0, 1.0 - sqrt(Tt / TtBasic * (1.0 - fmom) * (1.0 - fmom)));
    qt = qPar * (1.0 - fpow);
    let qcc = qt / (1.0 - fpowConv);
    let LsCcDiv = mixLint(0u, params.nSeed, Tcc, Tdiv);
    let LsDivU = mixLint(0u, params.nSeed, Tdiv, Tsep);
    let LsCcU = mixLint(0u, params.nSeed, Tcc, Tsep);
    let LfCcDiv = mixLint(params.nSeed, params.nFixed, Tcc, Tdiv);
    let LfDivU = mixLint(params.nSeed, params.nFixed, Tdiv, Tsep);
    let LfCcU = mixLint(params.nSeed, params.nFixed, Tcc, Tsep);
    let k = 2.0 * kappa * n20 * n20 * Tsep * Tsep;
    var qDiv2 = (LsDivU * (qcc * qcc + k * LfCcDiv) + LsCcDiv * (qPar * qPar - k * LfDivU)) / (LsDivU / (b * b) + LsCcDiv);
    qDiv2 = max(qDiv2, 0.0);
    fradMain = 1.0 - sqrt(qDiv2) / qPar;
    cz = (qPar * qPar + (1.0 / (b * b) - 1.0) * qDiv2 - qcc * qcc) / (k * LsCcU) - LfCcU / LsCcU;
    zDiv = zEff(Tdiv, cz);
  }
  zSep = zEff(Tsep, cz);
  // The Zeff correction to nu_ei raises (Zeff - 1) to 0.85: once c_z < 0 pulls Zeff below 1, alpha_t and everything
  // after it are NaN in the reference and on the CPU. WGSL leaves pow of a negative base undefined and max(0, NaN)
  // may return 0 (which iterated on to a spurious positive c_z), so stop here with c_z = -1 for the host to mask.
  if (zSep < 1.0) { cz = -1.0; break; }
  let lnL = 30.9 - (0.5 * log(n20) + 23.0258509 - log(Tsep));
  let corr = (1.0 - 0.569) * exp(-pow((zSep - 1.0) / 3.25, 0.85)) + 0.569;
  alpha = max(0.0, params.cAlpha * n20 * lnL * corr * zSep * qcyl * qcyl * R / (Tsep * Tsep));
}
let cs = params.cCs * sqrt(Tt);
let nT = params.cNt * qt / (params.gamma * Tt * cs);
let ob = index * ${LENGYEL_OUT_STRIDE}u;
// Raw c_z: <= 0 means seeding can't reach detachment here (the host masks it and zeff_div to NaN).
results[ob] = cz;
results[ob + 1u] = 1.0 - b * (1.0 - fpow);
results[ob + 2u] = lambdaQ * 1e3;
results[ob + 3u] = params.cPdiv * nT * cs;
results[ob + 4u] = Tsep;
results[ob + 5u] = alpha;
results[ob + 6u] = zDiv;
results[ob + 7u] = zSep;
results[ob + 8u] = qPar;
results[ob + 9u] = Tdiv;
results[ob + 10u] = qt;
results[ob + 11u] = fpow;
results[ob + 12u] = fradMain;
results[ob + 13u] = qt * params.sinTheta * 1e3;
results[ob + 14u] = Tt;
results[ob + 15u] = nT;
`,
} satisfies KernelSpec;
