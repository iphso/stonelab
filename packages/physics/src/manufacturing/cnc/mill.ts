// Level 0-1 milling evaluator: NC program + cutter + material + stock -> cycle time, cutter engagement,
// mechanistic forces, spindle load, tool deflection and breakage margin, and tool wear along the flute.
//
//   Engagement: before each sample's cut, the periphery point at immersion phi (measured clockwise from the
//   left of the feed, so r = sin(phi) f + cos(phi) n) is engaged at height z above the tip if the stock
//   there is higher than tip + z. Front half only: the chip thickness c sin(phi) is <= 0 behind.
//   Forces (Altintas, linear edge-force model), per axial disk dz on tooth j at phi:
//     dFt = Ktc c sin(phi) dz + Kte dz, dFr = Krc ..., dFa = Kac ... ;
//     Fx = -dFt cos(phi) - dFr sin(phi), Fy = dFt sin(phi) - dFr cos(phi)   (x = feed, y = n)
//   with the helix lag phi(z) = phi_tip - z tan(beta) / R. Tooth-period sampling gives peak and mean.
//   Wear: each engaged height z collects dt / T(V, Fe), Fe the mean tangential force per edge (tool.ts
//   lifeMinutes: Taylor in speed, power law in load). D(z) = 1 means wear to VB = 0.3 mm there; life used is
//   max_z D(z) and flankWear(D) the expected VB. A load law rather than a per-height chip-thickness law because
//   life on the NASA mill set falls as 1/depth (ap^-0.98), which a law local to each height cannot give.
//   Wear feeding back into force: the edge coefficients of disk iz rise as Kte + wearEdge.Kte D(iz) (and Kre),
//   linear in the life fraction worn there (flank rubbing on the engaged edge; tool.ts). Life is charged at the
//   fresh-edge load, since the life law and the flank-wear curve were fitted against fresh-tool loads and already
//   contain the accelerating stage.
//   Deflection: cantilever of the fluted core, load at the engaged centroid. Breakage margin: bending
//   stress at the holder face against `strength`.
//   Axial: dFa = Kac h dz + Kae dz, reported as a mean (Fa), not used in deflection.
//   Ball and bull-nose cutters (corner radius rc): disks below rc are probed round the whole circle at their own
//   radius rho(z); chip h = (feed per tooth) . (edge normal) = fz sin(phi) sin(k) - fv cos(k) with fv the vertical
//   feed per tooth, edge length rc dk (Lee & Altintas 1996, helix lag as for a constant lead).
//   End face (r < R - rc): cuts only while feeding down, h = -fv; plunges and ramps carry thrust and torque.
//   Runout: flute j's edge sits runout[j] mm off the nominal radius. Its in-plane chip is the least over k = 1..N of
//   k fz sin(phi) + runout[j] - runout[j - k] (the surface was left by the last flute that cut, Kline & DeVor 1983);
//   a flute with no chip there is out of the cut. The force is then sampled over a whole revolution. The stock is cut
//   and engagement probed at the nominal radius (runout well under the cell size is assumed).
// Not modelled (yet): dynamics/chatter, non-center-cutting tools,
// thermal softening, built-up edge, end-face wear.

import { plan, type Timed } from "../fdm/motion.js";
import type { Move } from "../fdm/gcode.js";
import type { NcProgram } from "./nc.js";
import { HeightField } from "./stock.js";
import { lifeMinutes, flankWear, type Endmill, type WorkMaterial } from "./tool.js";

/** Axial immersion of the corner at height z above the tip (0 at the tip, pi/2 at and above z = rc). */
function kappa(z: number, rc: number): number {
  return z >= rc ? Math.PI / 2 : Math.acos(Math.max(-1, Math.min(1, (rc - z) / rc)));
}
/** Exact integrals over the cutting edge between heights z1 < z2 above the tip (db: edge length in the meridian
 *  plane, k: axial immersion, rho: local radius): db, Az = int sin k db (= the height span), Ar = int cos k db (= the
 *  radius span), Me = int rho db, Mz = int rho sin k db, Mr = int rho cos k db. With h = fz sin(phi) sin k - fv cos k
 *  the chip area is fz sin(phi) Az - fv Ar and its moment fz sin(phi) Mz - fv Mr, so power is exact at any disk size. */
interface Span { db: number; Az: number; Ar: number; Me: number; Mz: number; Mr: number }
function span(z1: number, z2: number, R: number, rc: number, o: Span): Span {
  o.db = o.Az = o.Ar = o.Me = o.Mz = o.Mr = 0;
  if (z2 <= z1) return o;
  if (rc > 0 && z1 < rc) {
    const k1 = kappa(z1, rc), k2 = kappa(Math.min(z2, rc), rc), r0 = R - rc;
    const s1 = Math.sin(k1), s2 = Math.sin(k2), c1 = Math.cos(k1), c2 = Math.cos(k2);
    o.db = rc * (k2 - k1); o.Az = rc * (c1 - c2); o.Ar = rc * (s2 - s1);
    o.Me = r0 * o.db + rc * rc * (c1 - c2);
    o.Mz = r0 * o.Az + rc * rc * 0.5 * (k2 - s2 * c2 - (k1 - s1 * c1));
    o.Mr = r0 * o.Ar + rc * rc * 0.5 * (s2 * s2 - s1 * s1);
  }
  const L = Math.max(0, z2 - Math.max(z1, rc));
  o.db += L; o.Az += L; o.Me += R * L; o.Mz += R * L;
  return o;
}

export interface MillOptions {
  /** Sample spacing along the path, mm (default: stock cell size). */
  ds?: number;
  /** Immersion bins over the front half (default 90, i.e. 2 deg). */
  bins?: number;
  /** Rotation samples per tooth period (default 24). */
  rot?: number;
  /** Axial disk height, mm (default D / 40). */
  dz?: number;
  /** Keep per-sample traces (default true). */
  trace?: boolean;
  /** Also keep each sample's force over one tooth period (tool frame), for comparison with measurements. */
  waves?: boolean;
  /** Life fraction D already used by each tool at the start (uniform along the flute), default 0. Reported
   *  lifeUsed includes it. */
  initialWear?: number | ((tool: number) => number);
  /** Let wear raise the edge forces (material wearEdge), default true. */
  wearForces?: boolean;
  /** Radial offset of each flute's edge from the nominal radius, mm (length = flutes; see axisRunout). */
  runout?: number[];
}

/** Per-flute radial offsets of a cutter whose axis is offset `offset` mm at `angleDeg` from flute 0. */
export const axisRunout = (offset: number, angleDeg: number, flutes: number) =>
  Array.from({ length: flutes }, (_, j) => offset * Math.cos((angleDeg * Math.PI) / 180 - (2 * Math.PI * j) / flutes));

export interface Sample {
  /** NC tool number. */
  tool: number;
  t: number; x: number; y: number; z: number;
  /** NC source line. */
  line: number;
  /** Feed per tooth, mm; cutting speed, m/min; max chip thickness over the engaged arc, mm. */
  fz: number; V: number; hmax: number;
  /** Load-weighted cutting speed over the engaged side and corner edges, m/min (V for a flat cutter; lower on a ball). */
  Veff: number;
  /** Engaged immersion arc at the tip, rad, and max axial depth, mm. */
  arc: number; ap: number;
  /** Peak and mean resultant xy force on the tool, N; mean torque N m; mean spindle power W. */
  Fpeak: number; Fmean: number; torque: number; power: number;
  /** Mean force on the tool along the feed and along n (left of the feed), N. */
  Ff: number; Fn: number;
  /** Mean axial force on the tool, N, positive pulling it out of the holder (-z): on a cylinder sum dFa = Kac h db +
   *  Kae db (Altintas' sign, a right-hand helix pulls); on a corner dFa sin k - dFr cos k; on the end face -dFr, so
   *  the thrust of a plunge or ramp is negative. */
  Fa: number;
  /** With `waves`: force along feed, n, and axial over one tooth period, `rot` points from tooth 0 at phi = 0 (with
   *  runout: one revolution, rot x flutes points). */
  wave?: { f: number[]; n: number[]; a: number[] };
  /** Peak tool deflection at the load, mm. */
  deflection: number;
  /** Removed volume per second, mm^3/s. */
  mrr: number;
}

export interface MillEvent { kind: "rapid-in-material" | "spindle-off-in-material" | "plunge" | "shank-contact" | "over-power" | "over-torque" | "over-rpm" | "breakage-risk"; t: number; line: number; value?: number }

export interface SectionStats { section: string; /** Planned time of all its moves, s. */ time: number; cuttingTime: number; removed: number; maxForce: number; maxPower: number; maxDeflection: number; minSafety: number; maxLine: number }

export interface MillResult {
  /** Per CAM section (operation comment), in order of first appearance. */
  sections: SectionStats[];
  cycleTime: number;
  cuttingTime: number;
  removed: number;
  maxForce: number;
  maxPower: number;
  maxTorque: number;
  maxDeflection: number;
  /** strength / peak bending stress; < 1 means the model expects the tool to snap. */
  minSafety: number;
  /** max over tools of max_z D(z): fraction of one Taylor life used (including initialWear). */
  lifeUsed: number;
  /** Per tool number (programs with tool changes): wear profile and peak load. */
  tools: { tool: number; diameter: number; lifeUsed: number; flankWear: number; wear: Float64Array; dz: number; maxForce: number; cuttingTime: number }[];
  /** D(z) at each axial disk from the tip, for the first tool that cut. */
  wear: Float64Array;
  dz: number;
  /** Events, deduplicated per source line and kind. */
  events: MillEvent[];
  samples: Sample[];
  warnings: string[];
}

/** `tools`: one cutter for the whole program, or one per NC tool number (T word before M6). */
export function mill(nc: NcProgram, tools: Endmill | ((t: number) => Endmill), mat: WorkMaterial, stock: HeightField, machine: { power: number; torque: number; maxRpm: number }, o: MillOptions = {}): MillResult {
  const ds = o.ds ?? stock.h;
  const B = o.bins ?? 90, ROT0 = o.rot ?? 24, ro = o.runout;
  const dphi = Math.PI / B;
  const trace = o.trace ?? true;
  const wTe = o.wearForces === false ? 0 : mat.wearEdge?.Kte ?? 0, wRe = o.wearForces === false ? 0 : mat.wearEdge?.Kre ?? 0;
  const { timed, duration } = plan(nc.gcode);
  // Per-tool constants and wear, built on first use.
  // Corner (ball / bull-nose) geometry per axial disk: local radius rho, axial immersion kappa (angle of the
  // edge normal from the tool axis, pi/2 on the cylinder), NCo disks whose centre lies on the corner.
  type TS = { tool: Endmill; num: number; NF: number; R: number; rc: number; full: Span[]; rhoL: Float64Array; N: number; tanB: number; dz: number; NZ: number; NCo: number; rho: Float64Array; sk: Float64Array; ck: Float64Array; Rq: number; I: number; c: number; wear: Float64Array; maxForce: number; cuttingTime: number };
  const ts = new Map<number, TS>();
  const toolState = (num: number): TS => {
    let x = ts.get(num);
    if (x) return x;
    const tool = typeof tools === "function" ? tools(num) : tools;
    const dz = o.dz ?? tool.diameter / 40, NZ = Math.ceil(tool.fluteLength / dz);
    const R = tool.diameter / 2, rc = Math.min(tool.cornerRadius ?? 0, R);
    const rho = new Float64Array(NZ).fill(R), sk = new Float64Array(NZ).fill(1), ck = new Float64Array(NZ);
    let NCo = 0;
    for (let iz = 0; iz < NZ; iz++) {
      const z = (iz + 0.5) * dz;
      if (z >= rc) break;
      const k = kappa(z, rc);
      rho[iz] = R - rc + rc * Math.sin(k); sk[iz] = Math.sin(k); ck[iz] = Math.cos(k); NCo = iz + 1;
    }
    const rhoL = new Float64Array(NCo + 1).map((_, k) => R - rc + rc * Math.sin(kappa(k * dz, rc)));
    const full = Array.from({ length: NZ }, (_, iz) => span(iz * dz, (iz + 1) * dz, R, rc, { db: 0, Az: 0, Ar: 0, Me: 0, Mz: 0, Mr: 0 }));
    x = { tool, num, NF: Math.ceil((R - rc) / dz - 1e-9), R, rc, full, rhoL, NCo, rho, sk, ck, N: tool.flutes, tanB: Math.tan((tool.helix * Math.PI) / 180), dz, NZ, Rq: tool.diameter / 2 + 0.5 * stock.h,
      I: (Math.PI * Math.pow(tool.coreRatio * tool.diameter, 4)) / 64, c: (tool.coreRatio * tool.diameter) / 2, wear: new Float64Array(NZ).fill(typeof o.initialWear === "function" ? o.initialWear(num) : o.initialWear ?? 0), maxForce: 0, cuttingTime: 0 };
    ts.set(num, x);
    return x;
  };

  const part: Span = { db: 0, Az: 0, Ar: 0, Me: 0, Mz: 0, Mr: 0 };
  const top = new Float64Array(B); // stock top at each bin's periphery point, relative to the tip
  // Corner: stock top relative to the tip at each full-circle bin, at the edge radius of each disk boundary k dz
  // (the edge's radius changes across a disk, so one probe would miss the crescent a ball cuts ahead of itself).
  let ctop = new Float64Array(0);
  // End face (r < R - rc, flat and bull-nose), probed only while feeding down: stock top relative to the tip at
  // ring radii k (R - rc) / NF. It cuts with h = -fv (its normal is -z).
  let ftop = new Float64Array(0);
  // Engaged part [lo, hi] of corner disk iz at bin b: where the stock at the edge's radius is above the edge,
  // linear between the disk's two boundaries. hi <= lo: not engaged.
  let lo = 0, hi = 0;
  const cornerSpan = (iz: number, b: number, dz: number) => {
    const z1 = iz * dz, g1 = ctop[iz * 2 * B + b]! - z1, g2 = ctop[(iz + 1) * 2 * B + b]! - (z1 + dz);
    if (g1 > 0 && g2 > 0) { lo = z1; hi = z1 + dz; }
    else if (g1 > 0) { lo = z1; hi = z1 + (dz * g1) / (g1 - g2); }
    else if (g2 > 0) { lo = z1 + dz - (dz * g2) / (g2 - g1); hi = z1 + dz; }
    else { lo = hi = 0; }
  };
  const samples: Sample[] = [];
  const events: MillEvent[] = [];
  const seen = new Set<string>();
  const event = (e: MillEvent) => { const k = `${e.kind}:${e.line}`; if (!seen.has(k)) { seen.add(k); events.push(e); } };
  const warnings = [...nc.gcode.warnings];
  for (const [k, v] of nc.gcode.unmodelled) warnings.push(`unmodelled ${k} x${v}`);

  const secs = new Map<string, SectionStats>();
  const sec = (name: string) => { let x = secs.get(name); if (!x) { x = { section: name, time: 0, cuttingTime: 0, removed: 0, maxForce: 0, maxPower: 0, maxDeflection: 0, minSafety: Infinity, maxLine: 0 }; secs.set(name, x); } return x; };
  let removed = 0, cuttingTime = 0, maxF = 0, maxP = 0, maxT = 0, maxDef = 0, minSafety = Infinity;
  // Life per bin and chip thickness, reused per sample.
  const sinB = new Float64Array(2 * B), cosB = new Float64Array(2 * B);
  for (let b = 0; b < 2 * B; b++) { const p = (b + 0.5) * dphi; sinB[b] = Math.sin(p); cosB[b] = Math.cos(p); }

  for (let mi = 0; mi < nc.moves.length; mi++) {
    const nm = nc.moves[mi]!;
    const TSx = toolState(nm.tool);
    const { tool, NF, R, rc, full, rhoL, N, tanB, dz, NZ, NCo, sk, ck, Rq, I, c, wear } = TSx;
    if (ro && ro.length !== N) throw new Error(`runout has ${ro.length} entries for ${N} flutes`);
    // Rotation samples: one tooth period, or a whole revolution with runout.
    const ROT = ro ? ROT0 * N : ROT0, turn = ro ? 2 * Math.PI : (2 * Math.PI) / N;
    if (ctop.length < (NCo + 1) * 2 * B) ctop = new Float64Array((NCo + 1) * 2 * B);
    if (ftop.length < (NF + 1) * 2 * B) ftop = new Float64Array((NF + 1) * 2 * B);
    const tm = timed[nm.item] as Timed;
    const mv = (tm.item as { move: Move }).move;
    sec(nm.section).time += tm.t1 - tm.t0;
    const [ax, ay, az] = mv.a, [bx, by, bz] = mv.b;
    const L = Math.hypot(bx - ax, by - ay, bz - az), Lxy = Math.hypot(bx - ax, by - ay);
    if (L === 0) continue;
    const fx = Lxy > 1e-9 ? (bx - ax) / Lxy : 1, fy = Lxy > 1e-9 ? (by - ay) / Lxy : 0;
    const nx = -fy, ny = fx;
    const n = Math.max(1, Math.ceil(L / ds));
    const rpm = Math.abs(nm.rpm);
    const V = (Math.PI * tool.diameter * rpm) / 1000;
    if (rpm > machine.maxRpm) event({ kind: "over-rpm", t: tm.t0, line: mv.line, value: rpm });
    let movedCut = false;
    for (let k = 1; k <= n; k++) {
      const s = (k / n) * L, u = k / n;
      const px = ax + (bx - ax) * u, py = ay + (by - ay) * u, pz = az + (bz - az) * u;
      // Speed along the move at s, from the planner's trapezoid.
      // Midpoint of the sample interval, so a move that ends at rest does not divide by zero.
      const sm = s - 0.5 * (L / n);
      const v = Math.min(tm.vCruise, Math.sqrt(tm.vIn * tm.vIn + 2 * tm.accel * sm), Math.sqrt(tm.vOut * tm.vOut + 2 * tm.accel * (L - sm)));
      const dt = (L / n) / Math.max(v, 1e-9);
      // Engagement before this sample's cut. Queried half a cell outside the edge: cells whose centres lie
      // just outside a disk are never cut, so at R itself the sides of the arc alias (about 8 deg each side
      // were missed at h = R/100). Costs a false sliver where a finished wall sits exactly at R.
      let apMax = 0, arc = 0, hmax = 0;
      const vertical = Lxy / L < 1e-6;
      // Feed per tooth along the path (xy) and vertically (signed), mm.
      const fz = rpm > 0 ? (v * (Lxy / L) * 60) / (rpm * N) : 0, fv = rpm > 0 ? (v * ((bz - az) / L) * 60) / (rpm * N) : 0;
      // Cylinder (z >= rc): front half at the periphery; the chip c sin(phi) is <= 0 behind.
      for (let b = 0; b < B && !vertical; b++) {
        const qx = px + Rq * (sinB[b]! * fx + cosB[b]! * nx), qy = py + Rq * (sinB[b]! * fy + cosB[b]! * ny);
        const tz = stock.at(qx, qy) - pz;
        top[b] = tz;
        if (tz > rc + 1e-9) { arc += dphi; if (tz > apMax) apMax = tz; hmax = Math.max(hmax, fz * sinB[b]!); }
      }
      if (vertical) top.fill(-Infinity);
      // Corner disks: the whole circle at the disk's own radius; a point cuts where h = f . normal > 0, which with a
      // vertical feed component includes the back half (ramping down) and excludes the front (ramping up).
      const down = fv < -1e-12 && NF > 0;
      for (let k = 0; k <= NF && down; k++) {
        const rq = (k * (R - rc)) / NF;
        for (let b = 0; b < 2 * B; b++) ftop[k * 2 * B + b] = stock.at(px + rq * (sinB[b]! * fx + cosB[b]! * nx), py + rq * (sinB[b]! * fy + cosB[b]! * ny)) - pz;
        for (let b = 0; b < 2 * B; b++) if (ftop[k * 2 * B + b]! > 1e-9) { apMax = Math.max(apMax, 1e-6); hmax = Math.max(hmax, -fv); }
      }
      for (let k = 0; k <= NCo; k++) {
        const rq = rhoL[k]! + 0.5 * stock.h;
        for (let b = 0; b < 2 * B; b++) ctop[k * 2 * B + b] = stock.at(px + rq * (sinB[b]! * fx + cosB[b]! * nx), py + rq * (sinB[b]! * fy + cosB[b]! * ny)) - pz;
      }
      for (let iz = 0; iz < NCo; iz++) {
        let a = 0;
        for (let b = 0; b < 2 * B; b++) {
          const h = fz * sinB[b]! * sk[iz]! - fv * ck[iz]!;
          if (h <= 0) continue;
          cornerSpan(iz, b, dz);
          if (hi > lo + 1e-9) { a += dphi; apMax = Math.max(apMax, hi); hmax = Math.max(hmax, h); }
        }
        arc = Math.max(arc, a);
      }
      const rem = stock.cut(px, py, pz, R, rc);
      removed += rem;
      // Only a sample that removes material cuts: the half-cell probe also sees walls the tool merely grazes.
      if (rem <= 0) continue;
      movedCut = true;
      const S = sec(nm.section);
      S.removed += rem; S.cuttingTime += dt;
      if (nm.rapid) event({ kind: "rapid-in-material", t: tm.t0, line: mv.line });
      if (rpm === 0) event({ kind: "spindle-off-in-material", t: tm.t0, line: mv.line });
      cuttingTime += dt; TSx.cuttingTime += dt;
      if (apMax > tool.fluteLength) event({ kind: "shank-contact", t: tm.t0, line: mv.line, value: apMax });
      if (Lxy / L < 0.2) { event({ kind: "plunge", t: tm.t0, line: mv.line, value: (bz - az) / L }); }
      if (rpm === 0 || nm.rapid) continue;
      // Forces over one tooth period.
      const nzc = Math.min(NZ, Math.ceil(apMax / dz));
      let sFx = 0, sFy = 0, sFa = 0, sT = 0, sFt = 0, eT = 0, eFt = 0, peak = 0, zmom = 0, zw = 0;
      const wave = o.waves ? { f: [] as number[], n: [] as number[], a: [] as number[] } : undefined;
      for (let r = 0; r < ROT; r++) {
        const psi = (r / ROT) * turn;
        let Fx = 0, Fy = 0, Fa = 0, T = 0;
        for (let j = 0; j < N; j++) {
          for (let iz = 0; iz < nzc; iz++) {
            const z = (iz + 0.5) * dz;
            let phi = psi + (j * 2 * Math.PI) / N - (z * tanB) / R;
            phi = ((phi % (2 * Math.PI)) + 2 * Math.PI) % (2 * Math.PI);
            const z1 = iz * dz;
            if (iz < NCo) cornerSpan(iz, Math.min(2 * B - 1, Math.floor(phi / dphi)), dz);
            else { if (phi >= Math.PI) continue; lo = z1; hi = Math.min(z1 + dz, top[Math.min(B - 1, Math.floor(phi / dphi))]!); }
            if (!(hi > lo)) continue;
            // The engaged part of this disk's edge (the corner's arc, then the cylinder), integrated exactly.
            const g = lo === z1 && hi >= z1 + dz ? full[iz]! : span(lo, hi, R, rc, part);
            const sp = Math.sin(phi), cp = Math.cos(phi);
            let cf = fz * sp; // in-plane feed into the edge normal
            if (ro && sp > 0) { let m = Infinity; for (let k = 1; k <= N; k++) m = Math.min(m, k * cf + ro[j]! - ro[(j - k + N * k) % N]!); cf = m; }
            const H = cf * g.Az - fv * g.Ar; // chip area: int h db
            if (H < 0) continue;
            const db = g.db, s_ = g.Az / db, c_ = g.Ar / db;
            const Dw = wear[iz]!, kte = mat.Kte + wTe * Dw, kre = mat.Kre + wRe * Dw;
            const dFt = mat.Ktc * H + kte * db, dFr = mat.Krc * H + kre * db, dFa = mat.Kac * H + mat.Kae * db;
            // Altintas (ball end mill): the radial and axial loads act along the edge normal and the meridian
            // tangent; their in-plane part is (dFr sin k + dFa cos k) along -r. Fa reported as dFa sin k - dFr cos k.
            const dRad = dFr * s_ + dFa * c_;
            const ex = -dFt * cp - dRad * sp, ey = dFt * sp - dRad * cp;
            const dT0 = mat.Ktc * (cf * g.Mz - fv * g.Mr) + mat.Kte * g.Me, dT = dT0 + (kte - mat.Kte) * g.Me;
            // Life is charged at the fresh-edge load (eT, eFt); see the header.
            Fx += ex; Fy += ey; T += dT; sFt += dFt; eT += dT0; eFt += mat.Ktc * H + mat.Kte * db;
            Fa += dFa * s_ - dFr * c_;
            const fm = Math.hypot(ex, ey);
            zmom += fm * z; zw += fm;
          }
          // End face of tooth j (no helix lag at z = 0): rings between radii a < b, engaged part by linear crossing.
          for (let k = 0; k < NF && down; k++) {
            let phi = psi + (j * 2 * Math.PI) / N;
            phi = ((phi % (2 * Math.PI)) + 2 * Math.PI) % (2 * Math.PI);
            const bb = Math.min(2 * B - 1, Math.floor(phi / dphi));
            const g1 = ftop[k * 2 * B + bb]!, g2 = ftop[(k + 1) * 2 * B + bb]!, w = (R - rc) / NF, r0 = k * w;
            let a: number, b2: number;
            if (g1 > 0 && g2 > 0) { a = r0; b2 = r0 + w; } else if (g1 > 0) { a = r0; b2 = r0 + (w * g1) / (g1 - g2); } else if (g2 > 0) { a = r0 + w - (w * g2) / (g2 - g1); b2 = r0 + w; } else continue;
            const db = b2 - a, H = -fv * db, Me = 0.5 * (b2 * b2 - a * a);
            const dFt = mat.Ktc * H + mat.Kte * db, dFr = mat.Krc * H + mat.Kre * db, dFa = mat.Kac * H + mat.Kae * db;
            const sp = Math.sin(phi), cp = Math.cos(phi);
            // kappa = 0: in-plane part dFa along -r, Fa = -dFr.
            const ex = -dFt * cp - dFa * sp, ey = dFt * sp - dFa * cp;
            Fx += ex; Fy += ey; T += (mat.Ktc * -fv + mat.Kte) * Me; sFt += dFt; Fa += -dFr;
            zw += Math.hypot(ex, ey);
          }
        }
        sFx += Fx; sFy += Fy; sFa += Fa; sT += T;
        if (wave) { wave.f.push(Fx); wave.n.push(Fy); wave.a.push(Fa); }
        peak = Math.max(peak, Math.hypot(Fx, Fy));
      }
      const Fmean = Math.hypot(sFx, sFy) / ROT, torque = sT / ROT / 1000;
      const power = torque * (rpm * 2 * Math.PI) / 60;
      const zbar = zw > 0 ? zmom / zw : 0;
      const arm = Math.max(0, tool.stickout - zbar);
      const deflection = (peak * arm ** 3) / (3 * tool.E * I);
      const stress = (peak * arm * c) / I;
      const safety = stress > 0 ? tool.strength / stress : Infinity;
      if (safety < 1) event({ kind: "breakage-risk", t: tm.t0, line: mv.line, value: safety });
      if (power > machine.power) event({ kind: "over-power", t: tm.t0, line: mv.line, value: power });
      if (torque > machine.torque) event({ kind: "over-torque", t: tm.t0, line: mv.line, value: torque });
      if (peak > S.maxForce) { S.maxForce = peak; S.maxLine = mv.line; }
      S.maxPower = Math.max(S.maxPower, power); S.maxDeflection = Math.max(S.maxDeflection, deflection); S.minSafety = Math.min(S.minSafety, safety);
      TSx.maxForce = Math.max(TSx.maxForce, peak);
      maxF = Math.max(maxF, peak); maxP = Math.max(maxP, power); maxT = Math.max(maxT, torque);
      maxDef = Math.max(maxDef, deflection); minSafety = Math.min(minSafety, safety);
      // Wear: life fraction at the mean tangential load per edge and its load-weighted cutting speed (lifeMinutes),
      // on every engaged height, from the side and corner edges only. The life law was fitted on peripheral loads;
      // the end face during a ramp is mostly edge rubbing on micron chips, and charging it would triple the wear
      // of a helical entry on no evidence. End-face wear is not modelled.
      const Fe = eFt / ROT / N, Veff = eFt > 0 ? (V * (eT / eFt)) / R : V;
      const inc = Fe > 0 ? dt / 60 / lifeMinutes(mat, Veff, Fe) : 0;
      // Every engaged point wears at the full rate (a partly engaged bin is not partly worn).
      for (let iz = 0; iz < nzc; iz++) wear[iz] += inc;
      if (trace) samples.push({ tool: nm.tool, t: tm.t0 + (k / n) * (tm.t1 - tm.t0), line: mv.line, x: px, y: py, z: pz, fz, V, Veff, hmax, arc, ap: apMax, Fpeak: peak, Fmean, Ff: sFx / ROT, Fn: sFy / ROT, Fa: sFa / ROT, wave, torque, power, deflection, mrr: rem / dt });
    }
    void movedCut;
  }
  const perTool = [...ts.values()].filter((x) => x.cuttingTime > 0).map((x) => ({ tool: x.num, diameter: x.tool.diameter, lifeUsed: Math.max(0, ...x.wear), flankWear: flankWear(Math.max(0, ...x.wear)), wear: x.wear, dz: x.dz, maxForce: x.maxForce, cuttingTime: x.cuttingTime }));
  const first = perTool[0] ?? (() => { const x = toolState(nc.moves[0]?.tool ?? 0); return { wear: x.wear, dz: x.dz }; })();
  const lifeUsed = Math.max(0, ...perTool.map((x) => x.lifeUsed));
  return { sections: [...secs.values()], cycleTime: duration, cuttingTime, removed, maxForce: maxF, maxPower: maxP, maxTorque: maxT, maxDeflection: maxDef, minSafety, lifeUsed, wear: first.wear, dz: first.dz, tools: perTool, events, samples, warnings };
}
