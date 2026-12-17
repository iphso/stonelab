// A whole parallel-channel cold plate: N straight channels between an inlet and an outlet header,
// machined into a metal base and closed by a lid, heated from below by one or more footprints. This
// is the geometry the unit-cell cases cannot represent: the headers decide how the flow divides
// among the channels (maldistribution), and the heater footprint decides how heat spreads.
//
//   x: [end wall] | inlet header | channels (lCh) | outlet header | [end wall]
//   y: side wall | ch | fin | ch | ... | ch | side wall        (headers span the inner width)
//   z: base | [header extra depth] | channel depth | lid
//
// Ports, on the headers:
//   "Z": inlet through the y- side wall at the inlet header, outlet through the y+ side wall at the
//        outlet header (flow enters and leaves on opposite sides);
//   "U": both through the y- side wall (enters and leaves on the same side);
//   "I": inlet through the middle of the x- end wall into the inlet header, outlet through the middle
//        of the x+ end wall (inline ports).
// Every port has a straight tube stub (`portTube`): uniform inlet velocity at the far end of the inlet
// tube, fixed pressure at the far end of the outlet tube. Without the stub the outlet plane sits on
// the header, where the channel jets arrive, and backflow through it makes the problem ill-posed.
// Heater footprints are given in plate coordinates (origin at the plate's x-, y- corner).

import type { ChtProblem, Coolant } from "../cht.js";
import type { Material } from "../conduction.js";
import { Grid3, axisFaces, paintBox as paint, type Box, type Segment } from "../grid.js";

export interface PlateHeater {
  name?: string;
  /** Footprint on the base's bottom face, m: [x0, x1, y0, y1], plate coordinates (origin at the
   *  plate's corner, before the port tubes). */
  rect: readonly [number, number, number, number];
  /** Total power, W (spread uniformly over the faces whose centres lie in the footprint). */
  power: number;
}

export interface PlateSpec {
  nCh: number;
  wCh: number;
  wFin: number;
  hCh: number;
  lCh: number;
  /** Solid under the channels and above them (lid), m. */
  base: number;
  lid: number;
  /** Solid margin outside the outermost channels, m. */
  sideWall: number;
  /** Header length along x at each end, m, and its depth (default the channel depth; deeper headers
   *  are cut further into the base). */
  header: { length: number; depth?: number };
  /** Solid beyond the headers in x, m (0 for "I" ports). */
  endWall: number;
  ports: "U" | "Z" | "I";
  /** Port opening width, m: along x for U/Z (default the header length, centred on the header), along
   *  y for I (default min(10 mm, inner width), centred on the end wall). Depth = header depth. */
  portLength?: number;
  /** Straight tube stub at each port, m (default 20 mm); the inlet velocity is uniform at its far end
   *  and the outlet pressure is applied at the far end of the outlet tube. */
  portTube?: number;
  metal: Material;
  /** Lid material (default the metal). */
  lidMaterial?: Material;
  coolant: Coolant;
  /** Total volumetric flow, m^3/s. */
  flowRate: number;
  Tin: number;
  heaters: readonly PlateHeater[];
  /** Cells: across a channel, across a fin, along the channels, along a header, through base, channel
   *  depth, lid and port tube (defaults 6, 3, 60, 10, 6, 10, 4, 12). */
  cells?: Partial<{ ch: number; fin: number; x: number; header: number; base: number; depth: number; lid: number; tube: number }>;
}

export interface PlateCase extends ChtProblem {
  spec: PlateSpec;
  /** Channel y-ranges [y0, y1], and the x of the channel mid-length section. */
  channels: [number, number][];
  xMid: number;
  zCh: [number, number];
  inletArea: number;
  power: number;
  /** Heaters in grid coordinates (the spec's footprints shifted by the port-tube offset). */
  heaters: readonly PlateHeater[];
  /** The boxes painted, in order (later ones overwrite), over a background of material 3: the
   *  geometry as solids, e.g. to export to STL. */
  boxes: { box: Box; material: number }[];
}

/** Split segments (laid from `origin`) so that every point in `pts` is a face; cell counts are shared
 *  in proportion to length (at least 1 per piece). Clustering is dropped on split segments. */
function splitAt(segs: Segment[], origin: number, pts: number[]): Segment[] {
  let out = segs;
  for (const p of pts) {
    const next: Segment[] = [];
    let x = origin;
    for (const sg of out) {
      const a = x, b = x + sg.length;
      if (p > a + 1e-12 && p < b - 1e-12) {
        // Mirror-consistent rounding: a point at fraction f and its mirror at 1 - f must split as n1|n2
        // and n2|n1, so an exact half-cell tie gets ceil on both sides (one extra cell).
        const x = sg.n * ((p - a) / sg.length), tie = Math.abs(x - Math.floor(x) - 0.5) < 1e-9;
        const n1 = Math.max(1, tie ? Math.ceil(x) : Math.round(x)), n2 = Math.max(1, tie ? Math.ceil(sg.n - x) : sg.n - n1);
        next.push({ length: p - a, n: n1 }, { length: b - p, n: n2 });
      } else next.push(sg);
      x = b;
    }
    out = next;
  }
  return out;
}

export function parallelPlate(s: PlateSpec): PlateCase {
  const c = { ch: 6, fin: 3, x: 60, header: 10, base: 6, depth: 10, lid: 4, tube: 12, ...s.cells };
  const hDepth = s.header.depth ?? s.hCh;
  if (hDepth < s.hCh || hDepth - s.hCh >= s.base) throw new Error("parallelPlate: header depth must be >= channel depth and leave some base");
  const Lh = s.header.length;
  const PY = 2 * s.sideWall + s.nCh * s.wCh + (s.nCh - 1) * s.wFin;
  const PX = 2 * s.endWall + 2 * Lh + s.lCh;
  // Port tubes: straight stubs of the port's cross-section, so the outlet boundary sits away from the
  // header (a pressure outlet on the header itself sees the channel jets and backflow).
  const T = s.portTube ?? 20e-3;
  const portL = s.ports === "I" ? Math.min(s.portLength ?? Math.min(10e-3, PY - 2 * s.sideWall), PY - 2 * s.sideWall) : Math.min(s.portLength ?? Lh, Lh);
  const ox = s.ports === "I" ? T : 0, oy = s.ports === "I" ? 0 : T;
  const xs: Segment[] = [];
  if (ox > 0) xs.push({ length: T, n: c.tube, cluster: "end", beta: 1.5 });
  if (s.endWall > 0) xs.push({ length: s.endWall, n: 2 });
  xs.push({ length: Lh, n: c.header, cluster: "end", beta: 1.5 });
  xs.push({ length: s.lCh, n: c.x, cluster: "both", beta: 1.5 });
  xs.push({ length: Lh, n: c.header, cluster: "start", beta: 1.5 });
  if (s.endWall > 0) xs.push({ length: s.endWall, n: 2 });
  if (ox > 0) xs.push({ length: T, n: c.tube, cluster: "start", beta: 1.5 });
  const ys: Segment[] = [];
  if (oy > 0) ys.push({ length: T, n: c.tube, cluster: "end", beta: 1.5 });
  ys.push({ length: s.sideWall, n: 2 });
  for (let k = 0; k < s.nCh; k++) {
    if (k > 0) ys.push({ length: s.wFin, n: c.fin });
    ys.push({ length: s.wCh, n: c.ch, cluster: "both", beta: 1.3 });
  }
  ys.push({ length: s.sideWall, n: 2 });
  if (s.ports === "Z") ys.push({ length: T, n: c.tube, cluster: "start", beta: 1.5 });
  const x0 = ox + s.endWall, xa = x0 + Lh, xb = xa + s.lCh, x1 = xb + Lh;
  const y0 = oy + s.sideWall, y1 = oy + PY - s.sideWall;
  const pc = (h0: number) => [h0 + (Lh - portL) / 2, h0 + (Lh + portL) / 2] as const;
  const [pi0, pi1] = pc(x0), [po0, po1] = pc(xb);
  const yp0 = oy + PY / 2 - portL / 2, yp1 = oy + PY / 2 + portL / 2;
  const xsF = s.ports === "I" ? xs : splitAt(xs, 0, [pi0, pi1, po0, po1]);
  const ysF = s.ports === "I" ? splitAt(ys, 0, [yp0, yp1]) : ys;
  const zs: Segment[] = [];
  const extra = hDepth - s.hCh;
  zs.push({ length: s.base - extra, n: c.base });
  if (extra > 0) zs.push({ length: extra, n: Math.max(2, Math.round((c.depth * extra) / s.hCh)) });
  zs.push({ length: s.hCh, n: c.depth, cluster: "both", beta: 1.3 });
  zs.push({ length: s.lid, n: c.lid });
  const grid = new Grid3(axisFaces(xsF), axisFaces(ysF), axisFaces(zs));

  const X = grid.xf[grid.nx]!, Y = grid.yf[grid.ny]!;
  const zc0 = s.base, zc1 = s.base + s.hCh, zh0 = zc1 - hDepth, ZT = zc1 + s.lid;
  // Materials: 0 metal, 1 coolant, 2 lid, 3 surroundings of the port tubes (air: they only pad the
  // box; the tubes are thin-walled fittings, adiabatic to first order).
  const mat = new Uint8Array(grid.n).fill(3);
  const boxes: { box: Box; material: number }[] = [];
  const paintBox = (g: Grid3, m: Uint8Array, box: Box, id: number) => { boxes.push({ box, material: id }); paint(g, m, box, id); };
  paintBox(grid, mat, [ox, ox + PX, oy, oy + PY, 0, zc1], 0);
  paintBox(grid, mat, [ox, ox + PX, oy, oy + PY, zc1, ZT], 2);
  const channels: [number, number][] = [];
  for (let k = 0; k < s.nCh; k++) {
    const ya = y0 + k * (s.wCh + s.wFin);
    channels.push([ya, ya + s.wCh]);
    paintBox(grid, mat, [xa, xb, ya, ya + s.wCh, zc0, zc1], 1);
  }
  paintBox(grid, mat, [x0, xa, y0, y1, zh0, zc1], 1);
  paintBox(grid, mat, [xb, x1, y0, y1, zh0, zc1], 1);
  let flowBoundaries: ChtProblem["flowBoundaries"];
  if (s.ports === "I") {
    paintBox(grid, mat, [0, x0, yp0, yp1, zh0, zc1], 1);
    paintBox(grid, mat, [x1, X, yp0, yp1, zh0, zc1], 1);
    flowBoundaries = [
      { name: "inlet", side: "x-", kind: "inlet", velocity: s.flowRate / (portL * hDepth), rect: [yp0, yp1, zh0, zc1] },
      { name: "outlet", side: "x+", kind: "outlet", p: 0, rect: [yp0, yp1, zh0, zc1] },
    ];
  } else {
    paintBox(grid, mat, [pi0, pi1, 0, y0, zh0, zc1], 1);
    if (s.ports === "Z") paintBox(grid, mat, [po0, po1, y1, Y, zh0, zc1], 1);
    else paintBox(grid, mat, [po0, po1, 0, y0, zh0, zc1], 1);
    flowBoundaries = [
      { name: "inlet", side: "y-", kind: "inlet", velocity: s.flowRate / (portL * hDepth), rect: [pi0, pi1, zh0, zc1] },
      { name: "outlet", side: s.ports === "Z" ? "y+" : "y-", kind: "outlet", p: 0, rect: [po0, po1, zh0, zc1] },
    ];
  }
  const inletArea = portL * hDepth;
  // Footprints are clipped to the plate (the port-tube padding around it is not heated).
  const heaters = s.heaters.map((h, i) => {
    const r = [Math.max(h.rect[0], 0) + ox, Math.min(h.rect[1], PX) + ox, Math.max(h.rect[2], 0) + oy, Math.min(h.rect[3], PY) + oy] as const;
    if (r[1] <= r[0] || r[3] <= r[2]) throw new Error(`parallelPlate: heater ${i} lies outside the plate`);
    return { ...h, rect: r };
  });
  // Heaters: flux = power / (area of the bottom faces whose centres fall in the footprint).
  const thermalBoundaries: ChtProblem["thermalBoundaries"] = heaters.map((h, i) => {
    const [a0, a1, b0, b1] = h.rect;
    let area = 0;
    for (let j = 0; j < grid.ny; j++) for (let ii = 0; ii < grid.nx; ii++) if (grid.xc[ii]! >= a0 && grid.xc[ii]! <= a1 && grid.yc[j]! >= b0 && grid.yc[j]! <= b1) area += grid.dx[ii]! * grid.dy[j]!;
    if (area === 0) throw new Error(`parallelPlate: heater ${i} covers no bottom face`);
    return { name: h.name ?? `heater${i}`, side: "z-" as const, kind: "flux" as const, q: h.power / area, rect: h.rect };
  });
  const kF = s.coolant.k;
  return {
    grid, mat, fluidMaterial: 1, coolant: s.coolant,
    materials: [s.metal, { name: s.coolant.name, k: typeof kF === "number" ? kF : kF(s.Tin) }, s.lidMaterial ?? s.metal, { name: "air (port surroundings)", k: 0.026 }],
    flowBoundaries, thermalBoundaries, Tin: s.Tin,
    spec: s, channels, xMid: xa + s.lCh / 2, zCh: [zc0, zc1], inletArea, heaters, boxes,
    power: s.heaters.reduce((a, h) => a + h.power, 0),
  };
}

export interface PlateMetrics {
  /** Volumetric flow per channel at mid-length, m^3/s, and (max - min) / mean. */
  channelFlow: number[];
  maldistribution: number;
  /** Area-averaged pressure over the inlet port minus the outlet pressure, Pa. */
  dp: number;
  /** Hottest and mean temperature over the heated faces (cell centres of the bottom layer), K. */
  heaterMax: number;
  heaterMean: number;
  /** Mixed-mean outlet temperature from the energy balance, K. */
  outletBulk: number;
  /** (heaterMax - Tin) / power, K/W. */
  resistance: number;
}

export function plateMetrics(p: PlateCase, vel: readonly Float64Array[], pres: Float64Array, T: Float64Array): PlateMetrics {
  const g = p.grid;
  // Channel flow: u on the x face nearest mid-length.
  let iF = 0;
  for (let i = 0; i <= g.nx; i++) if (Math.abs(g.xf[i]! - p.xMid) < Math.abs(g.xf[iF]! - p.xMid)) iF = i;
  const u = vel[0]!, X = g.nx + 1;
  const channelFlow = p.channels.map(([a, b]) => {
    let q = 0;
    for (let k = 0; k < g.nz; k++) for (let j = 0; j < g.ny; j++) if (g.yc[j]! > a && g.yc[j]! < b && g.zc[k]! > p.zCh[0] && g.zc[k]! < p.zCh[1]) q += u[iF + X * (j + g.ny * k)]! * g.dy[j]! * g.dz[k]!;
    return q;
  });
  const mean = channelFlow.reduce((a, b) => a + b, 0) / channelFlow.length;
  const maldistribution = (Math.max(...channelFlow) - Math.min(...channelFlow)) / mean;
  // Inlet pressure: coolant cells of the inlet patch only. (Until 2026-12-04 this averaged every coolant
  // cell on the inlet's side, which for U ports included the outlet, at p ~ 0: U-plate dp read ~half.)
  const inl = p.flowBoundaries[0]!;
  const r = inl.rect ?? [-Infinity, Infinity, -Infinity, Infinity];
  let pa = 0, A = 0;
  if (inl.side === "x-") {
    for (let k = 0; k < g.nz; k++) for (let j = 0; j < g.ny; j++) { const c = g.idx(0, j, k); if (p.mat[c] === 1 && g.yc[j]! >= r[0] && g.yc[j]! <= r[1] && g.zc[k]! >= r[2] && g.zc[k]! <= r[3]) { pa += pres[c]! * g.dy[j]! * g.dz[k]!; A += g.dy[j]! * g.dz[k]!; } }
  } else {
    for (let k = 0; k < g.nz; k++) for (let i = 0; i < g.nx; i++) { const c = g.idx(i, 0, k); if (p.mat[c] === 1 && g.xc[i]! >= r[0] && g.xc[i]! <= r[1] && g.zc[k]! >= r[2] && g.zc[k]! <= r[3]) { pa += pres[c]! * g.dx[i]! * g.dz[k]!; A += g.dx[i]! * g.dz[k]!; } }
  }
  let hMax = -Infinity, hSum = 0, hA = 0;
  for (const h of p.heaters) {
    const [a0, a1, b0, b1] = h.rect;
    for (let j = 0; j < g.ny; j++) for (let i = 0; i < g.nx; i++) if (g.xc[i]! >= a0 && g.xc[i]! <= a1 && g.yc[j]! >= b0 && g.yc[j]! <= b1) {
      const t = T[g.idx(i, j, 0)]!, a = g.dx[i]! * g.dy[j]!;
      hMax = Math.max(hMax, t); hSum += t * a; hA += a;
    }
  }
  const outletBulk = p.Tin + p.power / (p.coolant.rho * p.coolant.cp * p.spec.flowRate);
  return { channelFlow, maldistribution, dp: pa / A, heaterMax: hMax, heaterMean: hSum / hA, outletBulk, resistance: (hMax - p.Tin) / p.power };
}
