// Sub-grid point emitters for the ion corona: the sub-grid Kaptsov edge (ions.ts `subgrid`) applied to
// tips, e.g. the apices of a sheet-metal emitter that no flow-scale grid can resolve.
//
// Each tip is one emitter segment. Its Kaptsov field is E_tip = g M, with M a linear functional of phi:
// the resolved field along the tip's Laplace field line at a probe point a few mm out,
//   M = (phi(P - dl e) - phi(P + dl e)) / (2 dl),   P = the field line's point at arc length `probeD`,
// e the field line's direction there (trilinear phi, dl = h/4), and g = E_tip^L |V| / M^L calibrated by
// IonCorona.start() against the grid's own Laplace solution, with E_tip^L the tip's surface field per
// volt from the nested Laplace boxes (nested.ts). The onset field is the ionization criterion's surface
// field on the same nested profile (stonelab.corona_onset), so the Kaptsov switch-on
// voltage is the criterion's onset by construction. Ions are injected into an emission volume, the gas
// cells within `emitR` of the apex (as the disc edge's emission volume: injecting through the cut links of a sheet sends
// ions out sideways into a cloud the real tip never has).

import type { ElectroSystem } from "./electrostatics.js";
import type { EmitterSpec } from "./ions.js";

type V3 = [number, number, number];

export interface TipSite {
  /** The tip's surface point of maximum field (m). */
  apex: V3;
  /** Probe point on the tip's field line and the field direction there (unit). */
  probe: V3;
  dir: V3;
}

/** The directional-derivative probe at P along e as trilinear weights on cells (every stencil cell must be gas). */
export function pointProbe(sys: ElectroSystem, P: V3, e: V3, dl?: number): { cells: number[]; weights: number[] } {
  const { nx, ny, nz, h, hz, origin } = sys.geom;
  const d = dl ?? 0.25 * h;
  const m = new Map<number, number>();
  const addTri = (x: number, y: number, z: number, w: number) => {
    const fx = (x - origin[0]) / h - 0.5, fy = (y - origin[1]) / h - 0.5, fz = (z - origin[2]) / hz - 0.5;
    const i0 = Math.floor(fx), j0 = Math.floor(fy), k0 = Math.floor(fz);
    const tx = fx - i0, ty = fy - j0, tz = fz - k0;
    for (let dk = 0; dk < 2; dk++) for (let dj = 0; dj < 2; dj++) for (let di = 0; di < 2; di++) {
      const c = ((i0 + di + nx) % nx) + nx * (((j0 + dj + ny) % ny) + ny * ((k0 + dk + nz) % nz));
      const wt = w * (di ? tx : 1 - tx) * (dj ? ty : 1 - ty) * (dk ? tz : 1 - tz);
      if (wt === 0) continue;
      if (!sys.gas[c]) throw new Error("pointProbe: probe stencil touches a non-gas cell (move the probe out)");
      m.set(c, (m.get(c) ?? 0) + wt);
    }
  };
  addTri(P[0] - d * e[0], P[1] - d * e[1], P[2] - d * e[2], 1 / (2 * d));
  addTri(P[0] + d * e[0], P[1] + d * e[1], P[2] + d * e[2], -1 / (2 * d));
  return { cells: [...m.keys()], weights: [...m.values()] };
}

/** The sub-grid tip emitter on `electrode`: segment k = tip k (cut links within `segR` of its apex), the
 * last segment the rest of the electrode (never emits). `laplaceTipField`: E_tip^L per volt (nested.ts);
 * `onsetField`: the criterion's surface onset field.
 *
 * measure "gauss" (default): M_k is segment k's own charge (Gauss over its cut links, the conductor within
 * segR of the apex). The tip field follows the local surface charge, whose response to an outside space
 * charge decays smoothly with distance (Green reciprocity), so ions are injected into a shell just outside
 * the segment: gas cells at distance [segR, segR + shellW) from the apex within `coneDeg` of the
 * apex -> probe-point direction (TipSite.probe at arc length segR on the field line). The space charge
 * inside segR is not represented (ions move at ~mu E_tip there, so it holds little of the gap's charge).
 * measure "probe": M_k the directional derivative at TipSite.probe, injection into a ball of radius emitR.
 * measure "reciprocity": no calibration -- the tip field is E0 V + sum W s rho + c_near s I (ions.ts), with
 * the shell injection of "gauss"; W from nested.ts adjointTipWeights, c_near from the near-tip line charge. */
export function tipEmitter(sys: ElectroSystem, o: {
  electrode: number; tips: TipSite[]; onsetField: number; laplaceTipField: number;
  measure?: "gauss" | "probe" | "reciprocity"; segR?: number; shellW?: number; coneDeg?: number; emitR?: number;
  /** Reciprocity: per tip, the adjoint weights W on the gas cells (nested.ts adjointTipWeights) and c_near. */
  weights?: { cells: number[]; weights: number[] }[]; nearCoef?: number[];
}): EmitterSpec {
  const g = sys.geom;
  const nT = o.tips.length;
  const measure = o.measure ?? "gauss";
  const segR = o.segR ?? Math.max(3e-3, 2 * g.h);
  const emitR = o.emitR ?? 1.5 * g.h;
  const shellW = o.shellW ?? 1.5 * g.h;
  const cosCone = Math.cos(((o.coneDeg ?? 45) * Math.PI) / 180);
  const probes = new Map<number, { cells: number[]; weights: number[] }>();
  const emitCells = new Map<number, { cells: number[]; weights: number[] }>();
  o.tips.forEach((t, k) => {
    if (measure === "probe") probes.set(k, pointProbe(sys, t.probe, t.dir));
    if (measure === "reciprocity") probes.set(k, o.weights![k]!);
    const ax = [t.probe[0] - t.apex[0], t.probe[1] - t.apex[1], t.probe[2] - t.apex[2]];
    const al = Math.hypot(ax[0]!, ax[1]!, ax[2]!) || 1;
    const ec = { cells: [] as number[], weights: [] as number[] };
    const shell = measure !== "probe";
    const rOut = shell ? segR + shellW : emitR;
    const r = Math.ceil(rOut / g.h) + 1;
    const ic = Math.floor((t.apex[0] - g.origin[0]) / g.h), jc = Math.floor((t.apex[1] - g.origin[1]) / g.h), kc = Math.floor((t.apex[2] - g.origin[2]) / g.hz);
    for (let dk = -r; dk <= r; dk++) for (let dj = -r; dj <= r; dj++) for (let di = -r; di <= r; di++) {
      const i = ic + di, j = jc + dj, kk = (((kc + dk) % g.nz) + g.nz) % g.nz;
      const x = g.origin[0] + (i + 0.5) * g.h, y = g.origin[1] + (j + 0.5) * g.h, z = g.origin[2] + (kc + dk + 0.5) * g.hz;
      const dx = x - t.apex[0], dy = y - t.apex[1], dz = z - t.apex[2];
      const d = Math.hypot(dx, dy, dz);
      if (shell) {
        if (d < segR || d >= segR + shellW) continue;
        if ((dx * ax[0]! + dy * ax[1]! + dz * ax[2]!) / (al * d) < cosCone) continue;
      } else if (d > emitR) continue;
      const c = i + g.nx * (j + g.ny * kk);
      if (!sys.gas[c]) continue;
      ec.cells.push(c);
      ec.weights.push(1);
    }
    if (!ec.cells.length) throw new Error(`tipEmitter: empty emission volume for tip ${k}`);
    emitCells.set(k, ec);
  });
  return {
    electrode: o.electrode, onsetField: o.onsetField, segments: nT + 1,
    segmentOf: (x, y, z) => {
      for (let k = 0; k < nT; k++) {
        const a = o.tips[k]!.apex;
        if (Math.hypot(x - a[0], y - a[1], z - a[2]) < segR) return k;
      }
      return nT;
    },
    subgrid: { laplaceEdgeField: o.laplaceTipField, probes, emitCells, measure, nearCoef: o.nearCoef ? new Map(o.nearCoef.map((v, k) => [k, v])) : undefined },
  };
}
