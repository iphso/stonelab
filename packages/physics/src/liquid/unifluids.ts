/**
 * Two-phase flow as two coupled fluids (UniFluids: Wretborn, Stomakhin & Batty, "A unified
 * multi-scale method for simulating two-phase immiscible flows", SIGGRAPH Asia 2026), inside
 * the ST-FLIP solver. Water stays ST-FLIP's particles; air gets its own MAC velocity, carried
 * on the grid; per face the two momentum equations are coupled by drag and virtual mass and
 * eliminated into one variable-coefficient pressure solve -- the solve the solver already runs.
 *
 * The density-weighted mixture this replaces (normalizeSource's two-phase branch) is this
 * method's infinite-drag limit: one velocity per face. Here air can move through water where
 * the drag lets it -- bubbles rise through the liquid, air streams past spray -- and particles
 * the grid can't resolve (a lone droplet: its submerged fraction phi_q below phi_UR, Eq. 25)
 * feel the drag of a real droplet their size, so spray reaches its terminal velocity in air.
 * In resolved water the closure's radius is tiny (r_R, Eq. 28) and the drag locks the phases
 * together, as before.
 *
 * Per step (FlipSolver.encodeStep), after ST-FLIP's P2G:
 *   advect air      the air's own velocity, semi-Lagrangian (airAdvectSource)
 *   normalize       the liquid's face velocity u_s = P / m (the air's where no liquid reached),
 *                   and the face's linear volume fraction phi_s = m / m0 (faceFrac)
 *   surface tension added to u_s as before; the face solve applies it to both phases
 *   cell fraction   cell phi from its faces (cellFractionSource)
 *   dispersed       phi_q at each particle; dispersed ones mark their cells (dispersedSource)
 *   closure         per cell: effective radius, alpha, mixture density, slip (cellClosureSource)
 *   face solve      per face: drag + virtual mass + gravity, eliminated (faceSolveSource):
 *                   u_s = A_s - dt B_s grad p, u_a = A_a - dt B_a grad p; the mixture flux
 *                   phi_s A_s + phi_a A_a goes where classify takes the divergence from, and
 *                   beta = phi_s B_s + phi_a B_a is the pressure solve's coefficient
 *   classify, pressure solve (unchanged; plus the air's hydrostatic pressure past open sides)
 *   project         both phases from the one pressure (projectSource)
 *   G2P             unchanged: FLIP from the liquid's face velocity
 *
 * Units: as everywhere in the solver, densities are relative to the liquid's (rho_s = 1,
 * rho_a = params.airDensity) and the pressure is p / rho_liquid, so viscosity enters as
 * mu / rho_liquid.
 *
 * Differences from the paper, all to fit ST-FLIP:
 *  - The face fraction is ST-FLIP's own mass estimate over m0, clamped to 1 -- no closing
 *    and smoothed Heaviside (Sec. 6.2). Classification, the volume correction and surface
 *    tension keep ST-FLIP's square-root phase field (facePhi).
 *  - Faces no particle reached take the air's velocity as the liquid's, rather than the
 *    liquid's extrapolated 3 cells out (Sec. 6.4); G2P weights faces by facePhi (as the
 *    mixture did), so particles at the surface read the liquid's faces.
 *  - Every particle has the same volume, so the dispersed radius is the one sphere's
 *    (r_UR = psi_R r_p, Eq. 27) and only whether a cell holds dispersed particles is summed.
 */
import { GLOBAL_FETCH8_WGSL, LINEAR_ENTRY, prelude, SAMPLE_CORE_WGSL, type ShaderConfig } from "./shaders.js";

/** The closure's parameters (the paper's Table 1 defaults). */
export interface UniFluidsParams {
  /** Air's dynamic viscosity over the liquid's density (m^2/s): 1.81e-5 / 1000. */
  mu: number;
  /** Dispersed below this submerged fraction at the particle (Eq. 25). */
  phiUR: number;
  /** The resolved closure's time-scale factor gamma_dt (Eq. 28). */
  gammaDt: number;
  /** Dispersed radius multiplier (Eq. 27). */
  psiR: number;
  /** Non-linear drag multiplier (Eq. 31). */
  psiNL: number;
  /** Virtual mass coefficient (Eq. 43). */
  psiVM: number;
  /** Drag law: the paper's (Stokes + quadratic, Eq. 31) or Schiller-Naumann. */
  drag: "paper" | "schiller_naumann";
  /** Open scenes: the air is simulated only this many cells round the water (and spray);
   * past that it is still air at its hydrostatic pressure, as past an open side
   * (airBandSource), and the pressure solve goes sparse over the tiles left. 0 (default):
   * the whole domain. Sealed scenes always simulate all of their air. Off by default because
   * it doesn't pay on the scenes here: the band's ragged Dirichlet boundary costs the
   * multigrid-preconditioned solve ~1.4x the iterations (splash 6.6 -> 9.0, flood 8 -> 18),
   * which eats what the skipped tiles save (splash at 96/m 16 -> 44 ms/frame, dam break in
   * air at 64/m 22 -> 17, noisy on shared GPUs); the water ends up the same either way
   * (npm run twofluid: centroids within 5 mm). */
  airBand: number;
}

export const DEFAULT_UNIFLUIDS: UniFluidsParams = {
  mu: 1.81e-5 / 1000,
  phiUR: 0.3,
  gammaDt: 1e-4,
  psiR: 1,
  psiNL: 1,
  psiVM: 0.5,
  drag: "paper",
  airBand: 0,
};

/** ShaderConfig.uniFluids: the closure's parameters and the particles' radius, baked in. */
export interface UniFluidsConfig extends UniFluidsParams {
  /** Radius of the sphere of one particle's volume (m). */
  particleRadius: number;
  /** The air band's width in cells as used (0: no band -- the whole domain, as sealed scenes). */
  airBand: number;
}

const f = (x: number) => {
  const s = String(x);
  return /[.eE]/.test(s) ? s : `${s}.0`;
};

function constants(u: UniFluidsConfig): string {
  return /* wgsl */ `
const UF_MU: f32 = ${f(u.mu)};
const UF_PHI_UR: f32 = ${f(u.phiUR)};
const UF_GAMMA_DT: f32 = ${f(u.gammaDt)};
const UF_PSI_R: f32 = ${f(u.psiR)};
const UF_PSI_NL: f32 = ${f(u.psiNL)};
const UF_PSI_VM: f32 = ${f(u.psiVM)};
const UF_R_PARTICLE: f32 = ${f(u.particleRadius)};
const UF_EPS_M: f32 = 1e-12;
`;
}

function uf(cfg: ShaderConfig): UniFluidsConfig {
  if (!cfg.uniFluids) throw new Error("unifluids kernels need ShaderConfig.uniFluids");
  return cfg.uniFluids;
}

/** The air's velocity carried by itself: RK2 back-trace through airVel, sampled into airAdv
 * (closed faces 0). */
export function airAdvectSource(cfg: ShaderConfig): string {
  return `${prelude(cfg)}
@group(0) @binding(1) var<storage, read> airVel: array<f32>;
@group(0) @binding(2) var<storage, read_write> airAdv: array<f32>;
@group(0) @binding(3) var<storage, read> apertures: array<f32>;
${GLOBAL_FETCH8_WGSL("fetchVel8", "base: u32", "airVel[faceIndex(axis, c0 + o)]")}
${SAMPLE_CORE_WGSL}
${LINEAR_ENTRY}
  if (id >= params.numFaces) { return; }
  if (apertures[id] == 0.0) {
    airAdv[id] = 0.0;
    return;
  }
  let fc = faceCoords(id);
  let axis = u32(fc.w);
  var x = (vec3f(fc.xyz) + vec3f(0.5)) * params.dx;
  x[axis] = x[axis] - 0.5 * params.dx;
  let mid = clamp(x - 0.5 * params.dt * sampleVelocity(x, 0u), vec3f(0.0), params.domain);
  let back = clamp(x - params.dt * sampleVelocity(mid, 0u), vec3f(0.0), params.domain);
  airAdv[id] = sampleComponent(axis, back, 0u);
}
`;
}

/** Cell submerged fraction: the aperture-weighted mean of its faces' (0 in solids). */
export function cellFractionSource(cfg: ShaderConfig): string {
  return `${prelude(cfg)}
@group(0) @binding(1) var<storage, read> faceFrac: array<f32>;
@group(0) @binding(2) var<storage, read> apertures: array<f32>;
@group(0) @binding(3) var<storage, read_write> cellFrac: array<f32>;
${LINEAR_ENTRY}
  if (id >= params.numCells) { return; }
  let c = cellCoords(id);
  var phi = 0.0;
  var open = 0.0;
  for (var axis = 0u; axis < 3u; axis = axis + 1u) {
    var up = c;
    up[axis] = up[axis] + 1;
    let f0 = faceIndex(axis, c);
    let f1 = faceIndex(axis, up);
    phi = phi + apertures[f0] * faceFrac[f0] + apertures[f1] * faceFrac[f1];
    open = open + apertures[f0] + apertures[f1];
  }
  cellFrac[id] = select(0.0, phi / open, open > 0.0);
}
`;
}

/** Dispersed classification (Eqs. 25-27): phi_q, the cell fraction at the particle
 * (trilinear over cell centres), into particlePhi; a dispersed particle marks the cells of its
 * stencil, and joins the spray list the renderer draws as droplets (an indirect draw: 6
 * vertices, sprayDraw[1] instances; resetSprayDrawSource empties it first). */
export function dispersedSource(cfg: ShaderConfig): string {
  return `${prelude(cfg)}
${constants(uf(cfg))}
@group(0) @binding(1) var<storage, read> positions: array<vec4f>;
@group(0) @binding(2) var<storage, read> cellFrac: array<f32>;
@group(0) @binding(3) var<storage, read_write> particlePhi: array<f32>;
@group(0) @binding(4) var<storage, read_write> dispersedCells: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> sprayList: array<u32>;
@group(0) @binding(6) var<storage, read_write> sprayDraw: array<atomic<u32>>;
${LINEAR_ENTRY}
  if (id >= params.numParticles) { return; }
  let pos4 = positions[id];
  if (pos4.x < 0.0) { return; }
  let d = vec3i(params.dims);
  let g = clamp(pos4.xyz * params.invDx - vec3f(0.5), vec3f(0.0), vec3f(d - vec3i(1)));
  let c0 = min(vec3i(floor(g)), max(d - vec3i(2), vec3i(0)));
  let t = g - vec3f(c0);
  var phq = 0.0;
  for (var n = 0u; n < 8u; n = n + 1u) {
    let o = vec3i(i32(n & 1u), i32((n >> 1u) & 1u), i32((n >> 2u) & 1u));
    let w = mix(1.0 - t, t, vec3f(o));
    phq = phq + w.x * w.y * w.z * cellFrac[cellIndex(min(c0 + o, d - vec3i(1)))];
  }
  particlePhi[id] = phq;
  if (phq >= UF_PHI_UR) { return; }
  sprayList[atomicAdd(&sprayDraw[1], 1u)] = id;
  for (var n = 0u; n < 8u; n = n + 1u) {
    let o = vec3i(i32(n & 1u), i32((n >> 1u) & 1u), i32((n >> 2u) & 1u));
    let w = mix(1.0 - t, t, vec3f(o));
    if (w.x * w.y * w.z > 0.0) { atomicAdd(&dispersedCells[cellIndex(min(c0 + o, d - vec3i(1)))], 1u); }
  }
}
`;
}

/** Per cell (Eqs. 22-28): closure = (effective radius, alpha, mixture density, phi), and the
 * cell-centred slip u_a - u_s (the transverse slip components at faces). */
export function cellClosureSource(cfg: ShaderConfig): string {
  return `${prelude(cfg)}
${constants(uf(cfg))}
@group(0) @binding(1) var<storage, read> cellFrac: array<f32>;
@group(0) @binding(2) var<storage, read> dispersedCells: array<u32>;
@group(0) @binding(3) var<storage, read> airAdv: array<f32>;
@group(0) @binding(4) var<storage, read> gridVel: array<f32>;
@group(0) @binding(5) var<storage, read_write> closure: array<vec4f>;
@group(0) @binding(6) var<storage, read_write> slipC: array<vec4f>;
${LINEAR_ENTRY}
  if (id >= params.numCells) { return; }
  let c = cellCoords(id);
  let ph = cellFrac[id];
  let dispersed = dispersedCells[id] > 0u;
  let alpha = select(1.0, min(ph / UF_PHI_UR, 1.0), dispersed);
  let rhoMix = ph + (1.0 - ph) * params.airDensity;
  let rR = sqrt(9.0 * UF_GAMMA_DT * params.dt * UF_MU / (2.0 * rhoMix));
  closure[id] = vec4f(alpha * rR + (1.0 - alpha) * UF_PSI_R * UF_R_PARTICLE, alpha, rhoMix, ph);
  var s = vec4f(0.0);
  for (var b = 0u; b < 3u; b = b + 1u) {
    var up = c;
    up[b] = up[b] + 1;
    let i0 = faceIndex(b, c);
    let i1 = faceIndex(b, up);
    s[b] = 0.5 * ((airAdv[i0] - gridVel[params.numFaces + i0]) + (airAdv[i1] - gridVel[params.numFaces + i1]));
  }
  slipC[id] = s;
}
`;
}

/** Per face (Eqs. 29-33, 43-44): the drag closure, gravity and the explicit half of virtual
 * mass, then the elimination of the face's two coupled momentum equations: coef = (A_s, A_a,
 * B_s, B_a) with u_s = A_s - dt B_s grad p and u_a = A_a - dt B_a grad p. Writes the mixture
 * flux phi_s A_s + phi_a A_a into gridVel (classify takes its divergence) and beta =
 * aperture (phi_s B_s + phi_a B_a). Whatever normalize's u_s gained since (surface tension)
 * is applied to both phases. Closed faces: all 0. */
export function faceSolveSource(cfg: ShaderConfig): string {
  const law = uf(cfg).drag;
  return `${prelude(cfg)}
${constants(uf(cfg))}
@group(0) @binding(1) var<storage, read> closure: array<vec4f>;
@group(0) @binding(2) var<storage, read> slipC: array<vec4f>;
@group(0) @binding(3) var<storage, read> airAdv: array<f32>;
@group(0) @binding(4) var<storage, read> faceFrac: array<f32>;
@group(0) @binding(5) var<storage, read> apertures: array<f32>;
@group(0) @binding(6) var<storage, read_write> gridVel: array<f32>;
@group(0) @binding(7) var<storage, read_write> coef: array<vec4f>;
@group(0) @binding(8) var<storage, read_write> beta: array<f32>;
${LINEAR_ENTRY}
  if (id >= params.numFaces) { return; }
  let aperture = apertures[id];
  if (aperture == 0.0) {
    coef[id] = vec4f(0.0);
    gridVel[id] = 0.0;
    beta[id] = 0.0;
    return;
  }
  let fc = faceCoords(id);
  let axis = u32(fc.w);
  let d = vec3i(params.dims);
  var lo = fc.xyz;
  lo[axis] = lo[axis] - 1;
  // A face on an open side has one cell; it stands in for both.
  let cl = closure[cellIndex(clamp(lo, vec3i(0), d - vec3i(1)))];
  let ch = closure[cellIndex(clamp(fc.xyz, vec3i(0), d - vec3i(1)))];
  let sl = slipC[cellIndex(clamp(lo, vec3i(0), d - vec3i(1)))];
  let sh = slipC[cellIndex(clamp(fc.xyz, vec3i(0), d - vec3i(1)))];
  let phs = faceFrac[id];
  let pha = 1.0 - phs;
  let rhoA = params.airDensity;
  let rhof = phs + pha * rhoA;
  // Radius and alpha weighted by the cells' submerged fractions (c2f_w).
  let W = cl.w + ch.w;
  let rf = max(select(0.5 * (cl.x + ch.x), (cl.x * cl.w + ch.x * ch.w) / W, W > 0.0), 1e-12);
  let af = select(0.5 * (cl.y + ch.y), (cl.y * cl.w + ch.y * ch.w) / W, W > 0.0);
  let u_s = gridVel[params.numFaces + id];
  let u_a = airAdv[id];
  let extra = gridVel[id] - u_s;
  let du = u_a - u_s;
  var slip2 = du * du;
  for (var b = 0u; b < 3u; b = b + 1u) {
    if (b == axis) { continue; }
    let t = 0.5 * (sl[b] + sh[b]);
    slip2 = slip2 + t * t;
  }
  let slip = sqrt(slip2);
  let pp = phs * pha;
  let DL = pp * 9.0 * UF_MU / (2.0 * rf * rf);
  ${
    law === "paper"
      ? "let DNL = UF_PSI_NL * (1.0 - af) * pp * 3.0 * rhof * slip / (8.0 * rf);"
      : "let DNL = (1.0 - af) * DL * 0.15 * pow(2.0 * rf * rhoA * slip / UF_MU, 0.687);"
  }
  let DVM = pp * rhoA * UF_PSI_VM / params.dt;
  let K = params.dt * (DL + DNL + DVM);
  let push = params.dt * params.gravity[axis] + extra;
  let uts = u_s - pha * rhoA * UF_PSI_VM * du + push;
  let uta = u_a + phs * UF_PSI_VM * du + push;
  let ms = max(phs, UF_EPS_M);
  let ma = max(pha * rhoA, UF_EPS_M);
  let det = ms * ma + K * (ms + ma);
  let As = ((ma + K) * ms * uts + K * ma * uta) / det;
  let Aa = (K * ms * uts + (ms + K) * ma * uta) / det;
  let Bs = ((ma + K) * phs + K * pha) / det;
  let Ba = (K * phs + (ms + K) * pha) / det;
  coef[id] = vec4f(As, Aa, Bs, Ba);
  gridVel[id] = phs * As + pha * Aa;
  beta[id] = aperture * (phs * Bs + pha * Ba);
}
`;
}

/** Both phases from the one pressure: u_s into gridVel (G2P's new field), u_a into airVel
 * (the liquid's where there is no air). Past an open side the pressure is the air's
 * hydrostatic (ghostPressure). */
export function projectSource(cfg: ShaderConfig): string {
  return `${prelude(cfg)}
@group(0) @binding(1) var<storage, read> coef: array<vec4f>;
@group(0) @binding(2) var<storage, read> pressure: array<f32>;
@group(0) @binding(3) var<storage, read> faceFrac: array<f32>;
@group(0) @binding(4) var<storage, read> apertures: array<f32>;
@group(0) @binding(5) var<storage, read_write> gridVel: array<f32>;
@group(0) @binding(6) var<storage, read_write> airVel: array<f32>;
@group(0) @binding(7) var<storage, read_write> valid: array<u32>;
${uf(cfg).airBand > 0 ? `@group(0) @binding(8) var<storage, read> airBand: array<u32>;
fn simulated(c: vec3i) -> bool {
  return cellInRange(c) && airBand[cellIndex(c)] != 0u && !sceneSink(cellCenter(c));
}` : `fn simulated(c: vec3i) -> bool {
  return cellInRange(c) && !sceneSink(cellCenter(c));
}`}
fn pressureAt(c: vec3i) -> f32 {
  return select(ghostPressure(c), pressure[cellIndex(c)], simulated(c));
}
${LINEAR_ENTRY}
  if (id >= params.numFaces) { return; }
  valid[id] = 1u;
  if (apertures[id] == 0.0) {
    gridVel[id] = 0.0;
    airVel[id] = 0.0;
    return;
  }
  let fc = faceCoords(id);
  let axis = u32(fc.w);
  var lo = fc.xyz;
  lo[axis] = lo[axis] - 1;
  // Between two cells past the air band: still air.
  if (!simulated(fc.xyz) && !simulated(lo)) {
    gridVel[id] = 0.0;
    airVel[id] = 0.0;
    return;
  }
  let gp = (pressureAt(fc.xyz) - pressureAt(lo)) * params.invDx;
  let k = coef[id];
  let us = k.x - params.dt * k.z * gp;
  let ua = k.y - params.dt * k.w * gp;
  gridVel[id] = us;
  airVel[id] = select(us, ua, faceFrac[id] < 1.0);
}
`;
}

/** The air band (UniFluidsParams.airBand), as a separable box dilation of the cells holding
 * any liquid: pass `axis` 0 reads cellFrac, 1 and 2 the previous pass's mask. The last pass's
 * mask (1: air simulated) is what classify and project read. A box, not a ball: the separable
 * max is three passes of 2B + 1 reads instead of one of (2B + 1)^3. */
export function airBandSource(cfg: ShaderConfig, axis: 0 | 1 | 2): string {
  const B = uf(cfg).airBand;
  return `${prelude(cfg)}
@group(0) @binding(1) var<storage, read> src: array<${axis === 0 ? "f32" : "u32"}>;
@group(0) @binding(2) var<storage, read_write> dst: array<u32>;
${LINEAR_ENTRY}
  if (id >= params.numCells) { return; }
  let c = cellCoords(id);
  var hit = 0u;
  for (var o = -${B}; o <= ${B}; o = o + 1) {
    var n = c;
    n[${axis}u] = n[${axis}u] + o;
    if (!cellInRange(n)) { continue; }
    if (${axis === 0 ? "src[cellIndex(n)] > 0.0" : "src[cellIndex(n)] != 0u"}) { hit = 1u; break; }
  }
  dst[id] = hit;
}
`;
}

/** Empties the spray list's indirect draw (6 vertices, 0 instances) before dispersedSource. */
export const RESET_SPRAY_DRAW_WGSL = /* wgsl */ `
@group(0) @binding(0) var<storage, read_write> sprayDraw: array<u32>;
@compute @workgroup_size(1)
fn main() {
  sprayDraw[0] = 6u;
  sprayDraw[1] = 0u;
  sprayDraw[2] = 0u;
  sprayDraw[3] = 0u;
}
`;
