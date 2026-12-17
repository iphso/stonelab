// WGSL kernels of Solver3D's gas core: an incompressible projection method on a MAC grid with an
// immersed cylindrical wall. One RK3 stage (Williamson low-storage, Wray's coefficients) is
//   wale     nu_t at cell centres (WALE: nu_t -> 0 as y^3 at a wall, no wall distance needed)
//   momentum q = a q + dt R(u);  u* = u + b q    R = -div(u u) + nu lap_SW(u) + div(2 nu_t S) + f
//   scalar   the same update for up to four cell-centred scalars (TVD advection, diffusion,
//            Dirichlet/Neumann walls, sources)
//   diverge  rhs = -div(u*)
//   (pressure: PeriodicPoisson, A phi = rhs)
//   project  u = u* - grad phi;  q -= grad phi / b   (the pressure gradient joins the RK register)
//
// Discretisation:
// - Advection: second-order central, divergence form on the staggered grid (Harlow-Welch); it
//   conserves kinetic energy for a solenoidal field, so all dissipation is the SGS model's and the
//   viscosity's -- the property LES needs.
// - Immersed wall, viscous term: Shortley-Weller. A fluid node whose neighbour along an axis is a
//   solid node sees the wall at the SDF's zero between them (distance theta*h, linear in the SDF),
//   with the wall velocity (0) there: second order for the wall-normal derivatives, which is the
//   Fadlun et al. (2000) / Gibou et al. (2002) treatment. theta is clamped at thetaMin so the
//   explicit step stays bounded.
// - Pressure: solid face nodes are closed faces (beta = 0); the projection is exactly discrete-
//   divergence-free (to the solver tolerance) on the open faces.
//
// Velocity is one vec4 per cell (u, v, w at the lower x/y/z faces, .w unused); scalars one vec4
// per cell (up to four scalars). Every index wraps on every axis (see geometry.ts).

import { atomicAddF32, uniformStruct } from "webgpu-compute-kit";
import { MASK } from "./geometry.js";

export const WG = 256;

export const FLOW_PARAMS = uniformStruct([
  ["nx", "u32"],
  ["ny", "u32"],
  ["nz", "u32"],
  ["n", "u32"],
  ["origin", "vec3f"],
  ["h", "f32"],
  ["invh", "vec3f"],
  ["hz", "f32"],
  ["force", "vec3f"],
  ["nu", "f32"],
  ["gravity", "vec3f"],
  ["dt", "f32"],
  ["rkA", "f32"],
  ["rkB", "f32"],
  ["cwDelta2", "f32"],
  ["thetaMin", "f32"],
  ["sgs", "u32"],
  ["nScalars", "u32"],
  ["wallModel", "u32"],
  ["matchDist", "f32"],
  ["openZ", "u32"],
  ["uOut", "f32"],
  ["nScalarsPad", "u32"],
  ["pad3", "u32"],
  ["kappa", "vec4f"],
  ["prtInv", "vec4f"],
  ["wallDirichlet", "vec4u"],
  ["wallValue", "vec4f"],
  ["src0", "vec4f"],
  ["src1", "vec4f"],
  ["buoyBeta", "vec4f"],
  ["buoyRef", "vec4f"],
  ["filmCfg", "vec4u"],
] as const);

export type FlowParamValues = Parameters<typeof FLOW_PARAMS.pack>[0];

const P_BINDING = { P: { uniform: FLOW_PARAMS, structName: "FlowParams" } } as const;

/** Index helpers and the geometry; `sdf` comes from geometry.sdfWgsl. */
export function commonWgsl(sdf: string): string {
  return /* wgsl */ `
${sdf}
fn wrapc(a: i32, n: u32) -> u32 { let m = i32(n); return u32(((a % m) + m) % m); }
fn cidx(p: vec3i) -> u32 { return wrapc(p.x, P.nx) + P.nx * (wrapc(p.y, P.ny) + P.ny * wrapc(p.z, P.nz)); }
fn ijk(c: u32) -> vec3i { return vec3i(i32(c % P.nx), i32((c / P.nx) % P.ny), i32(c / (P.nx * P.ny))); }
fn unit(a: u32) -> vec3i { return vec3i(select(0, 1, a == 0u), select(0, 1, a == 1u), select(0, 1, a == 2u)); }
fn spacing() -> vec3f { return vec3f(P.h, P.h, P.hz); }
// Cell centre and the position of component a's node (its lower face), in metres. Positions are
// not wrapped: the SDF is periodic in z itself, and x/y never reach the box edge.
fn centre(p: vec3i) -> vec3f { return P.origin + (vec3f(p) + vec3f(0.5)) * spacing(); }
fn nodePos(a: u32, p: vec3i) -> vec3f { return centre(p) - 0.5 * vec3f(unit(a)) * spacing(); }
fn isOpen(a: u32, m: u32) -> bool { return (m & (${MASK.U}u << a)) != 0u; }
`;
}

const VEL_READ = /* wgsl */ `
fn V(p: vec3i) -> vec4f { return vin[cidx(p)]; }
fn Vc(a: u32, p: vec3i) -> f32 { return vin[cidx(p)][a]; }
`;

// Open z (P.openZ): below layer 0 is the inflow plane (inflow[i + nx j]: u, v, w at z = 0), not the
// wrapped ghost layer: w there is the inflow w, and u, v (cell centres at z = -hz/2) are the ghost
// values that put the inflow u, v on the face (2 u_in - u_0).
const VEL_READ_OPEN = /* wgsl */ `
fn inflowAt(p: vec3i) -> vec4f { return inflow[wrapc(p.x, P.nx) + P.nx * wrapc(p.y, P.ny)]; }
fn Vc(a: u32, p: vec3i) -> f32 {
  if (P.openZ != 0u && p.z < 0) {
    let b = inflowAt(p);
    if (a == 2u) { return b.z; }
    return 2.0 * b[a] - vin[cidx(vec3i(p.x, p.y, 0))][a];
  }
  return vin[cidx(p)][a];
}
fn V(p: vec3i) -> vec4f { return vec4f(Vc(0u, p), Vc(1u, p), Vc(2u, p), 0.0); }
`;
/** Trilinear MAC interpolation and the SDF normal (need Vc and sdf). */
export const INTERP_WGSL = /* wgsl */ `
// Component a of the MAC velocity, trilinear at x (metres).
fn interpComp(a: u32, x: vec3f) -> f32 {
  let g = (x - P.origin) / spacing() - vec3f(0.5) + 0.5 * vec3f(unit(a));
  let fl = floor(g);
  let f = g - fl;
  let i0 = vec3i(fl);
  var acc = 0.0;
  for (var c = 0u; c < 8u; c++) {
    let o = vec3i(i32(c & 1u), i32((c >> 1u) & 1u), i32((c >> 2u) & 1u));
    let w = select(1.0 - f.x, f.x, o.x == 1) * select(1.0 - f.y, f.y, o.y == 1) * select(1.0 - f.z, f.z, o.z == 1);
    acc += w * Vc(a, i0 + o);
  }
  return acc;
}

fn sdfNormal(x: vec3f) -> vec3f {
  let e = 1e-3 * P.h;
  let g = vec3f(sdf(x + vec3f(e, 0.0, 0.0)) - sdf(x - vec3f(e, 0.0, 0.0)),
                sdf(x + vec3f(0.0, e, 0.0)) - sdf(x - vec3f(0.0, e, 0.0)),
                sdf(x + vec3f(0.0, 0.0, e)) - sdf(x - vec3f(0.0, 0.0, e)));
  return g / max(length(g), 1e-30);
}

`;

/** Reichardt's law of the wall, and the friction velocity at distance y for tangential speed U. */
export const WALL_LAW_WGSL = /* wgsl */ `
// Reichardt's law of the wall u+ (y+), and its derivative.
fn reichardt(yp: f32) -> vec2f {
  let k = 0.41;
  let e11 = exp(-yp / 11.0);
  let e3 = exp(-yp / 3.0);
  let u = log(1.0 + k * yp) / k + 7.8 * (1.0 - e11 - yp / 11.0 * e3);
  let du = 1.0 / (1.0 + k * yp) + 7.8 * (e11 / 11.0 - e3 / 11.0 + yp / 33.0 * e3);
  return vec2f(u, du);
}

fn frictionVelocity(U: f32, y: f32, nu: f32) -> f32 {
  if (U <= 1e-12) { return 0.0; }
  var utau = max(sqrt(nu * U / y), U / 30.0);
  for (var it = 0; it < 12; it++) {
    let yp = y * utau / nu;
    let r = reichardt(yp);
    utau = max(utau - (utau * r.x - U) / (r.x + yp * r.y), 1e-6 * U);
  }
  return utau;
}
// Kader (1981): the temperature (or concentration) wall law T+ (y+, Pr), for the scalar wall function.
fn kaderTplus(yp: f32, pr: f32) -> f32 {
  let gam = 0.01 * pow(pr * yp, 4.0) / (1.0 + 5.0 * pr * pr * pr * yp);
  let beta = pow(3.85 * pow(pr, 1.0 / 3.0) - 1.3, 2.0) + 2.12 * log(pr);
  return pr * yp * exp(-gam) + (2.12 * log(1.0 + yp) + beta) * exp(-1.0 / max(gam, 1e-30));
}
`;

const INFLOW_BINDINGS = { inflow: { storage: "array<vec4f>" }, inflowS: { storage: "array<vec4f>" } } as const;
// `lean` momentum/scalar kernels (a periodic run without a wall film, so every inflow and film read sits behind
// a runtime guard that is false): the inflow planes and the film buffers become private stubs, which brings
// the kernels within WebGPU's default 8 storage buffers per stage (browsers). Same arithmetic otherwise.
const INFLOW_STUB = /* wgsl */ `
var<private> inflow: array<vec4f, 1>;
var<private> inflowS: array<vec4f, 1>;
`;
const FILM_STUB = /* wgsl */ `
var<private> cellFilm: array<u32, 1> = array<u32, 1>(0xffffffffu);
var<private> film: array<vec4f, 1>;
fn filmAdd(index: u32, value: f32) {}
`;

/** WALE eddy viscosity at cell centres (0 where the centre is solid). */
export function waleSpec(sdf: string) {
  return {
    label: "solver3d/wale",
    workgroupSize: WG,
    bindings: { ...P_BINDING, mask: { storage: "array<u32>" }, vin: { storage: "array<vec4f>" }, ...INFLOW_BINDINGS, nut: { storage: "array<f32>", access: "read_write" } },
    preamble: commonWgsl(sdf) + VEL_READ_OPEN + /* wgsl */ `
// Component a's value interpolated to the centre of cell p.
fn uc(a: u32, p: vec3i) -> f32 { return 0.5 * (Vc(a, p) + Vc(a, p + unit(a))); }
`,
    body: /* wgsl */ `
if (index >= P.n) { return; }
if ((mask[index] & ${MASK.CENTRE}u) == 0u || P.sgs == 0u) { nut[index] = 0.0; return; }
let p = ijk(index);
var g: mat3x3f;  // g[b][a] = d u_a / d x_b (column b)
for (var a = 0u; a < 3u; a++) {
  for (var b = 0u; b < 3u; b++) {
    if (a == b) {
      g[b][a] = (Vc(a, p + unit(a)) - Vc(a, p)) * P.invh[a];
    } else {
      g[b][a] = (uc(a, p + unit(b)) - uc(a, p - unit(b))) * 0.5 * P.invh[b];
    }
  }
}
// G = grad u with G_ab = d u_a / d x_b: g as stored is G (column b, row a).
let G = g;
let S = 0.5 * (G + transpose(G));
let G2 = G * G;
let tr = (G2[0][0] + G2[1][1] + G2[2][2]) / 3.0;
var Sd = 0.5 * (G2 + transpose(G2));
Sd[0][0] -= tr; Sd[1][1] -= tr; Sd[2][2] -= tr;
var ss = 0.0;
var sdsd = 0.0;
for (var c = 0u; c < 3u; c++) {
  ss += dot(S[c], S[c]);
  sdsd += dot(Sd[c], Sd[c]);
}
if (P.sgs == 2u) {
  // Vreman (2004): nu_t = c sqrt(B_beta / (alpha:alpha)), alpha_ij = d u_j / d x_i, beta = Delta^2
  // alpha^T alpha; P.cwDelta2 holds c Delta^2 (c = 2.5 C_s^2).
  let al = transpose(G);
  let bt = transpose(al) * al;
  let Bb = bt[0][0] * bt[1][1] - bt[0][1] * bt[0][1] + bt[0][0] * bt[2][2] - bt[0][2] * bt[0][2] + bt[1][1] * bt[2][2] - bt[1][2] * bt[1][2];
  var aa = 0.0;
  for (var c = 0u; c < 3u; c++) { aa += dot(G[c], G[c]); }
  nut[index] = select(0.0, P.cwDelta2 * sqrt(max(Bb, 0.0) / aa), aa > 1e-30);
  return;
}
let num = pow(sdsd, 1.5);
let den = pow(ss, 2.5) + pow(sdsd, 1.25);
nut[index] = select(0.0, P.cwDelta2 * num / den, den > 1e-30);`,
  } as const;
}

/** Momentum RHS + RK register update: q = a q + dt R; vout = vin + b q (solid nodes held at 0). */
export function momentumSpec(sdf: string, lean = false) {
  return {
    label: "solver3d/momentum",
    workgroupSize: WG,
    bindings: {
      ...P_BINDING,
      ...(lean ? {} : INFLOW_BINDINGS),
      mask: { storage: "array<u32>" },
      vin: { storage: "array<vec4f>" },
      sclIn: { storage: "array<vec4f>" },
      nut: { storage: "array<f32>" },
      fsrc: { storage: "array<vec4f>" },
      wallF: { storage: "array<atomic<u32>>", access: "read_write" },
      q: { storage: "array<vec4f>", access: "read_write" },
      vout: { storage: "array<vec4f>", access: "read_write" },
    },
    preamble: (lean ? INFLOW_STUB : "") + commonWgsl(sdf) + VEL_READ_OPEN + INTERP_WGSL + WALL_LAW_WGSL + atomicAddF32("wallF", "wallFAdd") + /* wgsl */ `
fn M(p: vec3i) -> u32 { return mask[cidx(p)]; }
fn NT(p: vec3i) -> f32 { return nut[cidx(p)]; }
// Thin walls (geometry.MASK.CUT): the link from component a's node in a cell with mask m to its +b
// neighbour crosses the solid.
fn cutUp(a: u32, b: u32, m: u32) -> bool { return (m & (${MASK.CUT}u << (3u * a + b))) != 0u; }
// Component a's neighbour of node p along sg * e_b is open and reachable (no thin wall between).
fn nbOpen(a: u32, p: vec3i, b: u32, sg: i32) -> bool {
  let eb = unit(b);
  if (sg > 0) { return isOpen(a, M(p + eb)) && !cutUp(a, b, M(p)); }
  return isOpen(a, M(p - eb)) && !cutUp(a, b, M(p - eb));
}
// Wall distance fraction from node p toward the closed neighbour m along axis b: linear in the SDF
// between the two, or across a thin wall (m itself open, the link cut) the node's own distance to it.
fn thetaRaw(a: u32, p: vec3i, m: vec3i, b: u32) -> f32 {
  let phiP = sdf(nodePos(a, p));
  if (isOpen(a, M(m))) { return max(phiP, 0.0) / spacing()[b]; }
  return max(phiP, 0.0) / max(phiP - sdf(nodePos(a, m)), 1e-30);
}

// The advected value of component a at node q seen from node p: a solid node is 0 (no-slip), or with
// a wall model a zero-gradient ghost (va): the modelled near-wall velocity slips, and a 0 there would
// convect momentum into the wall through the staircase edges -- a sink the wall model doesn't see.
fn Vadv(a: u32, q: vec3i, va: f32) -> f32 {
  if (P.wallModel != 0u && !isOpen(a, M(q))) { return va; }
  return Vc(a, q);
}

// -d(u_b u_a)/dx_b summed over b, for component a at node p (divergence form, central).
fn convection(a: u32, p: vec3i, va: f32) -> f32 {
  let ea = unit(a);
  var s = 0.0;
  for (var b = 0u; b < 3u; b++) {
    let eb = unit(b);
    if (b == a) {
      let cp = 0.5 * (va + Vc(a, p + ea));
      let cm = 0.5 * (Vc(a, p - ea) + va);
      s += (cp * cp - cm * cm) * P.invh[b];
    } else {
      let advP = 0.5 * (Vc(b, p + eb - ea) + Vc(b, p + eb));
      let valP = 0.5 * (va + Vadv(a, p + eb, va));
      let advM = 0.5 * (Vc(b, p - ea) + Vc(b, p));
      let valM = 0.5 * (Vadv(a, p - eb, va) + va);
      s += (advP * valP - advM * valM) * P.invh[b];
    }
  }
  return -s;
}

// Distance fraction from fluid node p (component a) to the wall toward neighbour node m.
fn wallTheta(a: u32, p: vec3i, m: vec3i, b: u32) -> f32 {
  let phiP = sdf(nodePos(a, p));
  if (isOpen(a, M(m))) { return clamp(phiP / spacing()[b], P.thetaMin, 1.0); }
  return clamp(phiP / max(phiP - sdf(nodePos(a, m)), 1e-30), P.thetaMin, 1.0);
}

// nu * Laplacian of component a with Shortley-Weller walls (wall velocity 0). With a wall model,
// the wall-side gradient nu du_a/dx_b is replaced by the modelled stress: tau_a |n_b| (wall below in
// b) or -tau_a |n_b| (wall above) -- which is exactly the Shortley-Weller term when tau is the
// resolved nu du/dn, so the model reduces to no-slip as the grid resolves the wall. tw is
// (tau_x, tau_y, tau_z) kinematic and nw the wall normal (into the fluid).
fn viscous(a: u32, p: vec3i, va: f32, tw: vec3f, nw: vec3f) -> f32 {
  var s = 0.0;
  let hs = spacing();
  let wm = P.wallModel != 0u;
  for (var b = 0u; b < 3u; b++) {
    let eb = unit(b);
    let hb = hs[b];
    var dp = hb;
    var gp = 0.0;
    let openP = nbOpen(a, p, b, 1);
    let openM = nbOpen(a, p, b, -1);
    if (openP) { gp = P.nu * (Vc(a, p + eb) - va) / dp; } else {
      dp = wallTheta(a, p, p + eb, b) * hb;
      gp = select(P.nu * (0.0 - va) / dp, -tw[a] * abs(nw[b]), wm);
    }
    var dm = hb;
    var gm = 0.0;
    if (openM) { gm = P.nu * (va - Vc(a, p - eb)) / dm; } else {
      dm = wallTheta(a, p, p - eb, b) * hb;
      gm = select(P.nu * va / dm, tw[a] * abs(nw[b]), wm);
    }
    // Diagnostic: the wall's force on component a through this node's wall sides (stress x face area,
    // kinematic): slot a of wallF (the projection's sum over a step / dt is the mean wall force).
    if (P.nScalarsPad != 0u && P.rkB > 0.9) {
      let area = P.h * P.hz * select(1.0, P.h / P.hz, b == 2u);
      if (!openP) { wallFAdd(a, gp * area); }
      if (!openM) { wallFAdd(a, -gm * area); }
    }
    // A modelled wall flux is a finite-volume flux: divided by the node's own width h_b (the
    // Shortley-Weller 2/(dp + dm) would scale the wall force by up to 2/(1 + theta)).
    let fvWall = wm && (dp < hb || dm < hb || !openP || !openM);
    s += select(2.0 / (dp + dm), 1.0 / hb, fvWall) * (gp - gm);
  }
  return s;
}

struct WallStress { tau: vec3f, n: vec3f }

// Equilibrium wall model at component a's node p: the velocity at the matching point (P.matchDist
// from the wall along its normal, or the node itself if it is farther), its tangential part, u_tau
// from Reichardt's law by Newton, tau = u_tau^2 along the tangential velocity.
fn wallStress(a: u32, p: vec3i) -> WallStress {
  let xn = nodePos(a, p);
  let n = sdfNormal(xn);
  let phi = sdf(xn);
  let y = max(P.matchDist, phi);
  let xm = xn + (y - phi) * n;
  let um = vec3f(interpComp(0u, xm), interpComp(1u, xm), interpComp(2u, xm));
  let ut = um - dot(um, n) * n;
  let U = length(ut);
  var ws: WallStress;
  ws.n = n;
  ws.tau = vec3f(0.0);
  if (U <= 1e-12) { return ws; }
  var utau = max(sqrt(P.nu * U / y), U / 30.0);
  for (var it = 0; it < 12; it++) {
    let yp = y * utau / P.nu;
    let r = reichardt(yp);
    let gval = utau * r.x - U;
    let dg = r.x + yp * r.y;
    utau = max(utau - gval / dg, 1e-6 * U);
  }
  ws.tau = utau * utau * ut / U;
  return ws;
}

// Direct forcing (Fadlun et al. 2000) for a node closer than thetaMin cells to the wall: its value is
// the linear interpolation between the wall (0, at theta h) and the opposite neighbour (at h), not a
// clamped -- and stiff -- Shortley-Weller stencil. Returns (1, value) for a forced node, else (0, 0).
fn forcing(a: u32, p: vec3i) -> vec2f {
  var best = P.thetaMin;
  var val = 0.0;
  var forced = 0.0;
  for (var b = 0u; b < 3u; b++) {
    let eb = unit(b);
    for (var side = 0; side < 2; side++) {
      let sg = select(-1, 1, side == 1);
      let m = p + sg * eb;
      if (nbOpen(a, p, b, sg)) { continue; }
      let th = thetaRaw(a, p, m, b);
      let opp = p - sg * eb;
      if (th < best && nbOpen(a, p, b, -sg)) {
        best = th;
        val = Vc(a, opp) * th / (1.0 + th);
        forced = 1.0;
      }
    }
  }
  return vec2f(forced, val);
}

// Off-diagonal SGS stress tau_ab at the edge whose lower corner is cell e's.
fn tauEdge(a: u32, b: u32, e: vec3i) -> f32 {
  let ea = unit(a);
  let eb = unit(b);
  // With a wall model the wall's whole stress is modelled: no SGS flux through a wall face.
  if (P.wallModel != 0u && (!isOpen(a, M(e)) || !isOpen(a, M(e - eb)) || !isOpen(b, M(e)) || !isOpen(b, M(e - ea)))) { return 0.0; }
  // No SGS flux through a thin wall (the eddy viscosity vanishes at a resolved wall anyway).
  if (cutUp(a, b, M(e - eb)) || cutUp(b, a, M(e - ea))) { return 0.0; }
  let nuE = 0.25 * (NT(e) + NT(e - ea) + NT(e - eb) + NT(e - ea - eb));
  let dudb = (Vc(a, e) - Vc(a, e - eb)) * P.invh[b];
  let dbda = (Vc(b, e) - Vc(b, e - ea)) * P.invh[a];
  return nuE * (dudb + dbda);
}
fn tauCentre(a: u32, c: vec3i) -> f32 {
  if (P.wallModel != 0u && (!isOpen(a, M(c)) || !isOpen(a, M(c + unit(a))))) { return 0.0; }
  if (cutUp(a, a, M(c))) { return 0.0; }
  return 2.0 * NT(c) * (Vc(a, c + unit(a)) - Vc(a, c)) * P.invh[a];
}
// div(2 nu_t S) for component a at node p.
fn sgsForce(a: u32, p: vec3i) -> f32 {
  var s = 0.0;
  for (var b = 0u; b < 3u; b++) {
    if (b == a) {
      s += (tauCentre(a, p) - tauCentre(a, p - unit(a))) * P.invh[a];
    } else {
      s += (tauEdge(a, b, p + unit(b)) - tauEdge(a, b, p)) * P.invh[b];
    }
  }
  return s;
}
`,
    body: /* wgsl */ `
if (index >= P.n) { return; }
let p = ijk(index);
let m = mask[index];
let v0 = vin[index];
var qq = q[index];
var vo = vec4f(0.0);
if (P.openZ != 0u && (m & ${MASK.GHOST}u) != 0u) {
  // The outlet ghost layer: u, v copy the layer below (zero gradient); its w is the outlet face,
  // convected out at P.uOut (dw/dt + U dw/dz = 0).
  let below = vin[cidx(p - unit(2u))];
  var qg = vec4f(0.0);
  // Backflow through the outlet brings in gas without tangential momentum (a convective outflow
  // condition is unstable under backflow otherwise: the zero-gradient ghost feeds it back).
  let back = v0.z < 0.0;
  var vg = vec4f(select(below.x, 0.0, back), select(below.y, 0.0, back), 0.0, 0.0);
  if (isOpen(2u, m)) {
    let rr = -P.uOut * (v0.z - below.z) * P.invh.z;
    qg.z = P.rkA * qq.z + P.dt * rr;
    vg.z = v0.z + P.rkB * qg.z;
  }
  q[index] = qg;
  vout[index] = vg;
  return;
}
for (var a = 0u; a < 3u; a++) {
  if (!isOpen(a, m)) { qq[a] = 0.0; continue; }
  if (a == 2u && (m & ${MASK.INFLOW}u) != 0u) { qq[a] = 0.0; vo[a] = inflowAt(p).z; continue; }
  let va = v0[a];
  var tw = vec3f(0.0);
  var nw = vec3f(0.0);
  if (P.wallModel != 0u && (m & ${MASK.NEAR}u) != 0u) {
    let ws = wallStress(a, p);
    tw = ws.tau;
    nw = ws.n;
  }
  // fsrc: the spray's two-way coupling force per unit gas mass at this node (parcels.ts).
  var r = convection(a, p, va) + viscous(a, p, va, tw, nw) + P.force[a] + fsrc[index][a];
  if (P.sgs != 0u) { r += sgsForce(a, p); }
  if (P.nScalars > 0u) {
    // Boussinesq: -beta (s - ref) g, the scalars interpolated to the node.
    let sNode = 0.5 * (sclIn[index] + sclIn[cidx(p - unit(a))]);
    r += P.gravity[a] * dot(-P.buoyBeta, sNode - P.buoyRef);
  }
  qq[a] = P.rkA * qq[a] + P.dt * r;
  vo[a] = va + P.rkB * qq[a];
  if ((m & ${MASK.NEAR}u) != 0u && P.wallModel == 0u) {
    let fv = forcing(a, p);
    if (fv.x > 0.5) {
      vo[a] = fv.y;
      qq[a] = (fv.y - va) / P.rkB;
    }
  }
}
q[index] = qq;
vout[index] = vo;`,
  } as const;
}

/** Scalars on the pressure-unknown cells: conservative TVD (van Leer) advection through the open
 * faces, minus s div(u) (so a uniform field stays uniform to round-off whatever the solver
 * tolerance), diffusion (kappa + nu_t / Pr_t), walls through the closed faces, sources. */
export function scalarSpec(sdf: string, lean = false) {
  return {
    label: "solver3d/scalar",
    workgroupSize: WG,
    bindings: {
      ...P_BINDING,
      ...(lean ? {} : INFLOW_BINDINGS),
      mask: { storage: "array<u32>" },
      vin: { storage: "array<vec4f>" },
      sclIn: { storage: "array<vec4f>" },
      nut: { storage: "array<f32>" },
      qs: { storage: "array<vec4f>", access: "read_write" },
      sclOut: { storage: "array<vec4f>", access: "read_write" },
      ...(lean ? {} : {
        cellFilm: { storage: "array<u32>" },
        film: { storage: "array<vec4f>" },
        filmAcc: { storage: "array<atomic<u32>>", access: "read_write" },
      } as const),
    },
    preamble: (lean ? INFLOW_STUB + FILM_STUB : "") + commonWgsl(sdf) + VEL_READ_OPEN + INTERP_WGSL + WALL_LAW_WGSL + (lean ? "" : atomicAddF32("filmAcc", "filmAdd")) + /* wgsl */ `
fn S(p: vec3i) -> vec4f { return sclIn[cidx(p)]; }
// Scalars live on the cells whose centre is in the fluid; any other neighbour is wall.
fn known(p: vec3i) -> bool { return (mask[cidx(p)] & ${MASK.CENTRE}u) != 0u; }
fn limited(dU: vec4f, dD: vec4f) -> vec4f {
  // van Leer: 2 dU dD / (dU + dD) where the slopes agree, 0 otherwise.
  let prod = dU * dD;
  return select(vec4f(0.0), 2.0 * prod / (dU + dD), prod > vec4f(0.0));
}
// Total flux in +b through the lower b face of cell p (between p - eb and p), open faces only.
fn faceFlux(b: u32, p: vec3i) -> vec4f {
  let eb = unit(b);
  let un = Vc(b, p);
  let sL = S(p - eb);
  let sR = S(p);
  var sf: vec4f;
  if (un >= 0.0) {
    let uu = p - 2 * eb;
    let slope = select(vec4f(0.0), limited(sL - S(uu), sR - sL), known(uu));
    sf = sL + 0.5 * slope;
  } else {
    let uu = p + eb;
    let slope = select(vec4f(0.0), limited(sR - S(uu), sL - sR), known(uu));
    sf = sR + 0.5 * slope;
  }
  let nuF = 0.5 * (nut[cidx(p)] + nut[cidx(p - eb)]);
  let k = P.kappa + nuF * P.prtInv;
  return un * sf - k * (sR - sL) * P.invh[b];
}
// Wall term (per unit volume) through cell p's closed face toward neighbour cell m along axis b.
fn wallTerm(b: u32, p: vec3i, m: vec3i, s: vec4f) -> vec4f {
  let hb = spacing()[b];
  let cP = centre(p);
  let phiP = sdf(cP);
  let phiM = sdf(centre(m));
  var th = P.thetaMin;
  if (phiP > 0.0) { th = clamp(phiP / max(phiP - phiM, 1e-30), P.thetaMin, 1.0); }
  let dir = P.kappa * (P.wallValue - s) / (th * hb * hb);
  // Neumann: flux * |n_b| (the wall normal from the SDF's gradient at the face).
  let fp = 0.5 * (cP + centre(m));
  let e = 1e-3 * P.h;
  let gr = vec3f(sdf(fp + vec3f(e, 0.0, 0.0)) - sdf(fp - vec3f(e, 0.0, 0.0)),
                 sdf(fp + vec3f(0.0, e, 0.0)) - sdf(fp - vec3f(0.0, e, 0.0)),
                 sdf(fp + vec3f(0.0, 0.0, e)) - sdf(fp - vec3f(0.0, 0.0, e)));
  let nb = abs(gr[b]) / max(length(gr), 1e-30);
  let neu = P.wallValue * nb / hb;
  var out = select(neu, dir, P.wallDirichlet != vec4u(0u));
  // The wall film (film.ts): where this cell's film is wet the wall holds T = T_f and w = w_sat(T_f);
  // where dry it is adiabatic and impermeable. With a wall model the conductance is Kader's wall
  // function on the momentum wall model's u_tau (the molecular one would be the sublayer's, which a
  // wall-modelled cell doesn't resolve); without, it is the Shortley-Weller molecular conduction.
  let fc = cellFilm[cidx(p)];
  if (P.filmCfg.x != 0u && fc != 0xffffffffu) {
    let fs = film[fc];
    let sT = P.filmCfg.y;
    let sW = P.filmCfg.z;
    var kT = P.kappa[sT] / (th * hb) * nb;
    var kW = P.kappa[sW] / (th * hb) * nb;
    if (P.wallModel != 0u) {
      let y = max(phiP, 0.25 * hb);
      let n = -gr / max(length(gr), 1e-30);
      let uc = vec3f(interpComp(0u, cP), interpComp(1u, cP), interpComp(2u, cP));
      let ut = length(uc - dot(uc, n) * n);
      let utau = frictionVelocity(ut, y, P.nu);
      let yp = y * utau / P.nu;
      kT = max(kT, utau / max(kaderTplus(yp, P.nu / P.kappa[sT]), 1e-6) * nb);
      kW = max(kW, utau / max(kaderTplus(yp, P.nu / P.kappa[sW]), 1e-6) * nb);
    }
    let wet = fs.z > 0.5;
    let Tf = fs.y;
    let wf = 0.622 * pSatW(Tf) / (101325.0 - pSatW(Tf));
    let rT = select(0.0, kT * (Tf - s[sT]) / hb, wet);
    let rW = select(0.0, kW * (wf - s[sW]) / hb, wet);
    out[sT] = rT;
    out[sW] = rW;
    if (P.rkA == 0.0 && wet) {
      // Into the film over this step (stage 1's rate, the step's), per kg of gas x cell mass: heat (J)
      // = -(cp rT + (L0 + cp_v T) rW) rho_d V dt, vapour (kg) = -rW rho_d V dt.
      let T = s[sT];
      let w = s[sW];
      let rd = (101325.0 - w * 101325.0 / (0.622 + w)) / (287.05 * (T + 273.15));
      let mass = rd * P.h * P.h * P.hz;
      filmAdd(4u * fc + 2u, -((1006.0 + w * 1860.0) * rT + (2.501e6 + 1860.0 * T) * rW) * mass * P.dt);
      filmAdd(4u * fc + 3u, -rW * mass * P.dt);
    }
  }
  return out;
}
fn pSatW(T: f32) -> f32 { let t = clamp(T, -60.0, 150.0); return 611.21 * exp((18.678 - t / 234.5) * (t / (257.14 + t))); }
`,
    body: /* wgsl */ `
if (index >= P.n) { return; }
let m = mask[index];
let s0 = sclIn[index];
if ((m & ${MASK.CENTRE}u) == 0u || P.nScalars == 0u) { sclOut[index] = s0; qs[index] = vec4f(0.0); return; }
let p = ijk(index);
var r = vec4f(0.0);
var divu = 0.0;
for (var b = 0u; b < 3u; b++) {
  let eb = unit(b);
  let pu = p + eb;
  let mu = mask[cidx(pu)];
  var fm = vec4f(0.0);
  var fp = vec4f(0.0);
  // A face carries flux only between two fluid-centre cells through an open face; otherwise the
  // neighbour is wall (at the SDF's zero). divu counts the same faces, so s = const stays exact.
  if (b == 2u && (m & ${MASK.INFLOW}u) != 0u) {
    // Open z, inflow face: the inflow's advective flux and diffusion across the half cell.
    let wi = Vc(2u, p);
    let si = inflowS[wrapc(p.x, P.nx) + P.nx * wrapc(p.y, P.ny)];
    fm = wi * select(s0, si, wi >= 0.0) - P.kappa * (s0 - si) * 2.0 * P.invh.z;
    divu -= wi * P.invh.z;
  } else if (isOpen(b, m) && known(p - eb)) { fm = faceFlux(b, p); divu -= Vc(b, p) * P.invh[b]; } else { r += wallTerm(b, p, p - eb, s0); }
  if (b == 2u && (mu & ${MASK.GHOST}u) != 0u && isOpen(2u, mu)) {
    // Open z, outlet face: upwind outflow, no diffusion.
    let wo = Vc(2u, pu);
    fp = wo * s0;
    divu += wo * P.invh.z;
  } else if (isOpen(b, mu) && known(pu)) { fp = faceFlux(b, pu); divu += Vc(b, pu) * P.invh[b]; } else { r += wallTerm(b, p, pu, s0); }
  r -= (fp - fm) * P.invh[b];
}
r += s0 * divu;
let wc = 0.5 * (Vc(2u, p) + Vc(2u, p + unit(2u)));
r += P.src0 + P.src1 * wc;
var qq = P.rkA * qs[index] + P.dt * r;
var so = s0 + P.rkB * qq;
// Dirichlet walls closer than thetaMin cells: direct forcing, as for the velocity (s = s_w + (s_opp -
// s_w) theta / (1 + theta) along the nearest wall's axis).
if ((m & ${MASK.NEAR}u) != 0u && any(P.wallDirichlet != vec4u(0u))) {
  let phiC = sdf(centre(p));
  var best = P.thetaMin;
  var fval = vec4f(0.0);
  var forced = false;
  for (var b = 0u; b < 3u; b++) {
    let eb = unit(b);
    for (var side = 0; side < 2; side++) {
      let sg = select(-1, 1, side == 1);
      let nb = p + sg * eb;
      // The face toward nb: the lower face of p (side -1) or of nb (side +1).
      let faceOpen = select(isOpen(b, m), isOpen(b, mask[cidx(nb)]), side == 1) && known(nb);
      if (faceOpen) { continue; }
      let th = max(phiC, 0.0) / max(phiC - sdf(centre(nb)), 1e-30);
      let opp = p - sg * eb;
      let oppFace = select(isOpen(b, mask[cidx(p + eb)]), isOpen(b, m), side == 1);
      if (th < best && oppFace && known(opp)) {
        best = th;
        fval = P.wallValue + (S(opp) - P.wallValue) * th / (1.0 + th);
        forced = true;
      }
    }
  }
  if (forced) {
    let dir = P.wallDirichlet != vec4u(0u);
    so = select(so, fval, dir);
    qq = select(qq, (fval - s0) / P.rkB, dir);
  }
}
qs[index] = qq;
sclOut[index] = so;`,
  } as const;
}

/** rhs = -div(u) on the unknowns (0 elsewhere). */
export function divergenceSpec(sdf: string) {
  return {
    label: "solver3d/divergence",
    workgroupSize: WG,
    bindings: { ...P_BINDING, mask: { storage: "array<u32>" }, vin: { storage: "array<vec4f>" }, divSrc: { storage: "array<f32>" }, rhs: { storage: "array<f32>", access: "read_write" } },
    preamble: commonWgsl(sdf) + VEL_READ,
    body: /* wgsl */ `
if (index >= P.n) { return; }
if ((mask[index] & ${MASK.UNKNOWN}u) == 0u) { rhs[index] = 0.0; return; }
let p = ijk(index);
let v = vin[index];
let d = (Vc(0u, p + unit(0u)) - v.x) * P.invh.x + (Vc(1u, p + unit(1u)) - v.y) * P.invh.y + (Vc(2u, p + unit(2u)) - v.z) * P.invh.z;
// divSrc: the low-Mach expansion the spray's heat and vapour release (div u = S), 0 otherwise.
rhs[index] = divSrc[index] - d;`,
  } as const;
}

/** u -= grad phi and q -= grad phi / b on the open faces. */
export function projectSpec(sdf: string) {
  return {
    label: "solver3d/project",
    workgroupSize: WG,
    bindings: {
      ...P_BINDING,
      mask: { storage: "array<u32>" },
      phi: { storage: "array<f32>" },
      v: { storage: "array<vec4f>", access: "read_write" },
      q: { storage: "array<vec4f>", access: "read_write" },
    },
    preamble: commonWgsl(sdf),
    body: /* wgsl */ `
if (index >= P.n) { return; }
let m = mask[index];
let p = ijk(index);
let f = phi[index];
var g = vec4f(0.0);
for (var a = 0u; a < 3u; a++) {
  if (isOpen(a, m) && !(a == 2u && (m & ${MASK.INFLOW}u) != 0u)) { g[a] = (f - phi[cidx(p - unit(a))]) * P.invh[a]; }
}
v[index] -= g;
q[index] -= g / P.rkB;`,
  } as const;
}

/** Column statistics: for each (i, j), the z-mean of 16 cell-centred moments, added to `stats`
 * (sums over samples; the host divides). Slots: u v w uu vv ww uv uw vw s0 s0s0 ws0 us0 vs0 s1 ws1. */
export const STAT_SLOTS = ["u", "v", "w", "uu", "vv", "ww", "uv", "uw", "vw", "s0", "s0s0", "ws0", "us0", "vs0", "s1", "ws1"] as const;

export function statsSpec(sdf: string) {
  return {
    label: "solver3d/stats",
    workgroupSize: 64,
    bindings: { ...P_BINDING, vin: { storage: "array<vec4f>" }, sclIn: { storage: "array<vec4f>" }, stats: { storage: "array<f32>", access: "read_write" } },
    preamble: commonWgsl(sdf) + VEL_READ,
    body: /* wgsl */ `
if (index >= P.nx * P.ny) { return; }
let i = i32(index % P.nx);
let j = i32(index / P.nx);
var acc: array<f32, 16>;
for (var k = 0; k < i32(P.nz); k++) {
  let p = vec3i(i, j, k);
  let v = V(p);
  let u = 0.5 * (v.x + Vc(0u, p + unit(0u)));
  let vv = 0.5 * (v.y + Vc(1u, p + unit(1u)));
  let w = 0.5 * (v.z + Vc(2u, p + unit(2u)));
  let s = sclIn[cidx(p)];
  acc[0] += u; acc[1] += vv; acc[2] += w;
  acc[3] += u * u; acc[4] += vv * vv; acc[5] += w * w;
  acc[6] += u * vv; acc[7] += u * w; acc[8] += vv * w;
  acc[9] += s.x; acc[10] += s.x * s.x; acc[11] += w * s.x; acc[12] += u * s.x; acc[13] += vv * s.x;
  acc[14] += s.y; acc[15] += w * s.y;
}
let inv = 1.0 / f32(P.nz);
for (var t = 0u; t < 16u; t++) { stats[16u * index + t] += acc[t] * inv; }`,
  } as const;
}

/** Constant flow rate (a periodic precursor): after a step, w += target - (mean w over the fluid w
 * nodes), read from diag[slot] (the sum). For a straight periodic tube this keeps div u = 0 (with
 * discs the cells next to them get a divergence of the shift / hz, which the next projection removes:
 * the shift acts as the uniform driving force). diag[slot + 1] accumulates the shifts (the mean
 * driving force per unit mass is its increase over a time interval / the interval). */
export const CFR_PARAMS = uniformStruct([
  ["n", "u32"],
  ["slot", "u32"],
  ["invCount", "f32"],
  ["goal", "f32"],
] as const);

export const CFR_SPEC = {
  label: "solver3d/cfr",
  workgroupSize: WG,
  bindings: { C: { uniform: CFR_PARAMS, structName: "CfrParams" }, mask: { storage: "array<u32>" }, diag: { storage: "array<f32>", access: "read_write" }, v: { storage: "array<vec4f>", access: "read_write" } },
  body: /* wgsl */ `
if (index >= C.n) { return; }
let shift = C.goal - diag[C.slot] * C.invCount;
if (index == 0u) { diag[C.slot + 1u] += shift; }
let m = mask[index];
if ((m & ${MASK.W}u) == 0u || (m & ${MASK.INFLOW | MASK.GHOST}u) != 0u) { return; }
v[index].z += shift;`,
} as const;

/** Cross-section statistics per z layer (one workgroup per layer), over the fluid-centre cells,
 * added to zstats[16 k + slot]: area count, w, p (= phi / (b dt), the pressure per unit density at a
 * statistically steady state), s0..s3, w s0..w s3 (fluxes), w^2, u^2 + v^2. P is the last stage's. */
export const ZSTAT_SLOTS = ["count", "w", "p", "s0", "s1", "s2", "s3", "ws0", "ws1", "ws2", "ws3", "ww", "uv2", "pad13", "pad14", "pad15"] as const;

export function zStatsSpec(sdf: string) {
  return {
    label: "solver3d/zstats",
    workgroupSize: WG,
    bindings: { ...P_BINDING, mask: { storage: "array<u32>" }, vin: { storage: "array<vec4f>" }, sclIn: { storage: "array<vec4f>" }, phi: { storage: "array<f32>" }, zstats: { storage: "array<f32>", access: "read_write" } },
    preamble: commonWgsl(sdf) + VEL_READ + /* wgsl */ `
var<workgroup> red: array<array<f32, 16>, ${WG}>;`,
    body: /* wgsl */ `
let k = wid.x + wid.y * nwg.x;
if (k >= P.nz) { return; }
var acc: array<f32, 16>;
let plane = P.nx * P.ny;
let pScale = 1.0 / (P.rkB * P.dt);
for (var c = lid.x; c < plane; c += ${WG}u) {
  let idx = c + plane * k;
  if ((mask[idx] & ${MASK.CENTRE}u) == 0u) { continue; }
  let p = ijk(idx);
  let v = vin[idx];
  let up = vin[cidx(p + vec3i(0, 0, 1))];
  let w = 0.5 * (v.z + up.z);
  let u = 0.5 * (v.x + vin[cidx(p + vec3i(1, 0, 0))].x);
  let vv = 0.5 * (v.y + vin[cidx(p + vec3i(0, 1, 0))].y);
  let s = sclIn[idx];
  acc[0] += 1.0; acc[1] += w; acc[2] += phi[idx] * pScale;
  acc[3] += s.x; acc[4] += s.y; acc[5] += s.z; acc[6] += s.w;
  acc[7] += w * s.x; acc[8] += w * s.y; acc[9] += w * s.z; acc[10] += w * s.w;
  acc[11] += w * w; acc[12] += u * u + vv * vv;
}
red[lid.x] = acc;
workgroupBarrier();
for (var st = ${WG / 2}u; st > 0u; st = st >> 1u) {
  if (lid.x < st) { for (var t = 0u; t < 16u; t++) { red[lid.x][t] += red[lid.x + st][t]; } }
  workgroupBarrier();
}
if (lid.x == 0u) { for (var t = 0u; t < 16u; t++) { zstats[16u * k + t] += red[0][t]; } }`,
  } as const;
}

/** Time-averaged 3D fields: adds the cell-centred velocity (u, v, w, |u|^2) and the scalars to two
 * vec4 sums per cell (the host divides by the samples). */
export function mean3dSpec(sdf: string) {
  return {
    label: "solver3d/mean3d",
    workgroupSize: WG,
    bindings: { ...P_BINDING, vin: { storage: "array<vec4f>" }, sclIn: { storage: "array<vec4f>" }, meanV: { storage: "array<vec4f>", access: "read_write" }, meanS: { storage: "array<vec4f>", access: "read_write" } },
    preamble: commonWgsl(sdf) + VEL_READ,
    body: /* wgsl */ `
if (index >= P.n) { return; }
let p = ijk(index);
let v = vin[index];
let u = 0.5 * (v.x + Vc(0u, p + unit(0u)));
let vv = 0.5 * (v.y + Vc(1u, p + unit(1u)));
let w = 0.5 * (v.z + Vc(2u, p + unit(2u)));
meanV[index] += vec4f(u, vv, w, u * u + vv * vv + w * w);
meanS[index] += sclIn[index];`,
  } as const;
}

/** output.meanFlux: second moments at cell centres, summed like mean3d: meanX += (u s0, v s0, w s0, nu_t),
 * meanR += (u u, v v, w w, s0 s0), from the same centred velocity as mean3d. */
export function meanFluxSpec(sdf: string) {
  return {
    label: "solver3d/meanFlux",
    workgroupSize: WG,
    bindings: { ...P_BINDING, vin: { storage: "array<vec4f>" }, sclIn: { storage: "array<vec4f>" }, nut: { storage: "array<f32>" }, meanX: { storage: "array<vec4f>", access: "read_write" }, meanR: { storage: "array<vec4f>", access: "read_write" } },
    preamble: commonWgsl(sdf) + VEL_READ,
    body: /* wgsl */ `
if (index >= P.n) { return; }
let p = ijk(index);
let v = vin[index];
let u = 0.5 * (v.x + Vc(0u, p + unit(0u)));
let vv = 0.5 * (v.y + Vc(1u, p + unit(1u)));
let w = 0.5 * (v.z + Vc(2u, p + unit(2u)));
let s0 = sclIn[index].x;
meanX[index] += vec4f(u * s0, vv * s0, w * s0, nut[index]);
meanR[index] += vec4f(u * u, vv * vv, w * w, s0 * s0);`,
  } as const;
}
