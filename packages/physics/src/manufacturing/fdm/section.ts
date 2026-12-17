// As-printed cross-section of parallel roads: where the plastic actually goes, at a resolution far below a voxel.
//
// Lengths in nozzle diameters D. A road of area A (from the G-code: the plastic is conserved) leaves a nozzle whose tip
// is at zn. It lands on the layers below, at their mean height under the nozzle's face (|y - yc| < D/2; roads of the
// same layer beside it are walls, not floor), and takes the height Serdeczny et al. 2018 give for that gap g and flow
// ratio V/U = (pi/4) / A (their Fig. 9, figure-read, PLA, 0.4 mm nozzle; bilinear between their points, clamped
// outside). By default their CFD heights (~0.9 D once the strand is free), not their measured single strands on the
// bed (~0.75-0.8 D): stacked at 0.8 D, volume alone leaves almost no voids, against 6-15 % measured. That default and
// the spill rule were chosen AFTER comparing four variants with the porosities (scripts/section-validate.test.ts).
//
// Against Serdeczny 2019 Table 2 (measured 0.15 / 0.10 aligned, 0.06 / 0.11 skewed) it gives 0.09 / 0.18 / 0.06 / 0.10;
// the commanded stadium 0.22 / 0.18 / 0.22 / 0.32. Details in docs/manufacturing.md, "Bead shape". Its shape is a stadium of that height and
// area (Luo et al. 2021 checked the flat width to ~0.03 mm given H and A). Plastic that would land where plastic already
// is (the neighbour's flank, a crest) is not lost: it flows into the nearest empty space, lowest first, never above the
// nozzle's face (the excess fills pores, Serdeczny et al. 2019). Previously laid roads are rigid, as in their CFD.
//
// `commanded` is the old assumption, for comparison: the bead is the commanded layer tall, its top at the nozzle, and
// plastic landing on plastic is dropped.
//
// What it leaves out: sintering after landing (small, Kallel 2019), die swell, flow not as commanded, shrinkage, and
// that Fig. 9 is one PLA at one speed on a flat bed (a road on rounded roads below is not a flat bed).

/** Serdeczny 2018 Fig. 9, measured bead height H/D at g/D = 0.4 .. 1.2, for V/U = 1, 0.75, 0.5. */
const SER18_G = [0.4, 0.6, 0.8, 1.0, 1.2], SER18_VU = [0.5, 0.75, 1.0];
const SER18_H = [
  [0.68, 0.68, 0.78, 0.88, 0.95], // V/U 0.5
  [0.55, 0.58, 0.66, 0.78, 0.83], // V/U 0.75
  [0.46, 0.5, 0.68, 0.75, 0.8], // V/U 1
];
/** The same figure's CFD heights (Comminal's model, which Serdeczny 2019 then validated on stacked porosity). */
const SER18_H_CFD = [
  [0.52, 0.64, 0.78, 0.85, 0.9],
  [0.43, 0.61, 0.74, 0.89, 0.9],
  [0.41, 0.55, 0.74, 0.89, 0.9],
];
const lerp1 = (xs: readonly number[], x: number) => {
  const c = Math.min(xs[xs.length - 1]!, Math.max(xs[0]!, x));
  let i = 0; while (i < xs.length - 2 && c > xs[i + 1]!) i++;
  return [i, (c - xs[i]!) / (xs[i + 1]! - xs[i]!)] as const;
};
/** Bead height over D on a flat substrate at gap g/D and flow ratio V/U (Serdeczny 2018, clamped to their range). */
export function beadHeight(gD: number, VU: number, table: "measured" | "cfd" = "measured"): number {
  const [i, f] = lerp1(SER18_G, gD), [j, e] = lerp1(SER18_VU, VU), T = table === "cfd" ? SER18_H_CFD : SER18_H;
  const row = (r: readonly number[]) => r[i]! + f * (r[i + 1]! - r[i]!);
  return row(T[j]!) + e * (row(T[j + 1]!) - row(T[j]!));
}

export interface SectionSpec {
  /** Road area over D^2; layer pitch t and road pitch s over D. */
  A: number; t: number; s: number;
  layers: number; roads: number;
  /** Skewed: odd layers shifted by s/2. */
  layout: "aligned" | "skewed";
  model?: "gap" | "commanded";
  /** Bead heights: Serdeczny 2018's CFD (default) or their measured single strands on the bed. */
  heights?: "measured" | "cfd";
  /** Where displaced plastic goes: "low" (default), the nearest empty cells to the road, lowest first, down into the
   *  grooves below too; "beside", the nearest empty cells to where it hit plastic, never below the road's bottom
   *  (the layers below are rigid and the road sits on them). */
  spill?: "low" | "beside";
  /** Cells per D (default 80). */
  res?: number;
}

export interface Section {
  /** Void fraction of the interior (between road centres, an even number of layers). */
  porosity: number;
  /** Top of the stack over the interior columns, and mean layer pitch in the interior, over D. */
  thickness: number; pitch: number;
  /** Bond lines in the interior, projected (Serdeczny 2019's bond densities): horizontal per road pitch per layer, vertical per layer pitch per road. */
  bondLayer: number; bondRoad: number;
  /** Plastic that had to move (fraction of all), and that found no room: commanded model, or a road boxed in by
   *  the nozzle face and plastic (over-filled layers, ~1 % at 12 % over). */
  moved: number; lost: number;
  /** Per layer: mean gap under the nozzle and bead height, over D. */
  gap: number[]; height: number[];
  /** Cell owner (road index, -1 empty), ny x nz, y fastest; cell size over D; y of the first road centre. */
  id: Int32Array; ny: number; nz: number; dx: number; y0: number;
}

export function printSection(o: SectionSpec): Section {
  const res = o.res ?? 80, dx = 1 / res, model = o.model ?? "gap";
  const margin = 2.5, y0 = margin, ny = Math.ceil((2 * margin + (o.roads - 1) * o.s + o.s) / dx), nz = Math.ceil((o.layers * Math.max(o.t, (1.5 * o.A) / o.s) + 2) / dx);
  const id = new Int32Array(ny * nz).fill(-1), top = new Int32Array(ny); // top: first empty cell above the column's highest plastic
  const cellsPerRoad = Math.round(o.A / (dx * dx));
  const zc: number[][] = [], gap: number[] = [], height: number[] = [];
  let moved = 0, lost = 0, all = 0, road = 0;
  const yOf = (L: number, r: number) => y0 + r * o.s + (o.layout === "skewed" && L % 2 ? o.s / 2 : 0);
  for (let L = 0; L < o.layers; L++) {
    const zn = (L + 1) * o.t, zs: number[] = [], prev = top.slice();
    let gSum = 0, hSum = 0;
    for (let r = 0; r < o.roads; r++, road++) {
      const yc = yOf(L, r), ja = Math.max(0, Math.floor((yc - 0.5) / dx)), jb = Math.min(ny - 1, Math.ceil((yc + 0.5) / dx) - 1);
      let base = 0; for (let j = ja; j <= jb; j++) base += prev[j]!;
      base /= jb - ja + 1;
      const g = zn - base * dx;
      let H: number, zb: number;
      if (model === "commanded") { H = o.t; zb = zn - H; }
      else { H = Math.min(beadHeight(g, Math.PI / 4 / o.A, o.heights ?? "cfd"), Math.max(g, 0.05)); zb = base * dx; }
      // Stadium of area A and height H (a circle if A is too small for H).
      if (o.A < (Math.PI * H * H) / 4) H = Math.sqrt((4 * o.A) / Math.PI);
      const W = o.A / H + H * (1 - Math.PI / 4), flat = (W - H) / 2, R = H / 2, zm = zb + R;
      gSum += g; hSum += H;
      const mine: number[] = [], hit: number[] = [];
      let placed = 0, zsum = 0;
      for (let k = Math.max(0, Math.floor(zb / dx)); k <= Math.min(nz - 1, Math.ceil((zb + H) / dx)); k++) {
        const z = (k + 0.5) * dx;
        for (let j = Math.max(0, Math.floor((yc - W / 2) / dx)); j <= Math.min(ny - 1, Math.ceil((yc + W / 2) / dx)); j++) {
          const y = (j + 0.5) * dx, ey = Math.max(0, Math.abs(y - yc) - flat);
          if (ey * ey + (z - zm) ** 2 > R * R || Math.abs(z - zm) > R) continue;
          const c = j + ny * k;
          if (id[c]! < 0) { id[c] = road; mine.push(c); placed++; zsum += z; } else hit.push(c);
        }
      }
      let left = cellsPerRoad - placed;
      all += cellsPerRoad;
      if (left > 0 && model === "commanded") { lost += left; left = 0; }
      if (left > 0) {
        // Flow into the nearest empty cells, ring by ring outward from the road, lowest first in each ring.
        moved += left;
        const beside = o.spill === "beside", floor = beside ? Math.floor(zb / dx) : 0;
        const seen = new Uint8Array(ny * nz); for (const c of mine) seen[c] = 1;
        let ring = beside && hit.length ? hit : mine.concat(hit); // from the plastic it hit too: a road may land entirely on plastic
        while (left > 0 && ring.length) {
          const next: number[] = [];
          for (const c of ring) {
            const j = c % ny, k = (c - j) / ny;
            for (const [dj, dk] of [[1, 0], [-1, 0], [0, 1], [0, -1]] as const) {
              const jj = j + dj, kk = k + dk; if (jj < 0 || jj >= ny || kk < 0 || kk >= nz) continue;
              const q = jj + ny * kk; if (seen[q] || id[q]! >= 0 || kk < floor) continue;
              seen[q] = 1;
              if ((kk + 0.5) * dx > zn && Math.abs((jj + 0.5) * dx - yc) < 0.5) continue; // the nozzle's face
              next.push(q);
            }
          }
          next.sort((a, b) => a - b); // row-major from the bottom: lowest first
          for (const q of next) { if (left <= 0) break; id[q] = road; left--; zsum += (Math.floor(q / ny) + 0.5) * dx; placed++; }
          ring = next;
        }
        if (left > 0) { lost += left; moved -= left; }
      }
      for (let j = 0; j < ny; j++) for (let k = nz - 1; k >= top[j]!; k--) if (id[j + ny * k]! >= 0) { top[j] = k + 1; break; }
      zs.push(placed ? zsum / placed : zm);
    }
    zc.push(zs); gap.push(gSum / o.roads); height.push(hSum / o.roads);
  }
  // Interior window: road centres 2 .. roads-3 of layer 0; layers 2 .. (2 + an even count).
  const ya = yOf(0, 2), yb = yOf(0, o.roads - 3), mean = (a: number[]) => a.reduce((s, v) => s + v, 0) / a.length;
  const La = Math.min(2, o.layers - 1), Lb = La + 2 * Math.max(1, Math.floor((o.layers - 1 - La) / 2) - 1);
  const za = mean(zc[La]!), zb = mean(zc[Math.min(Lb, o.layers - 1)]!);
  let empty = 0, cells = 0, bl = 0, br = 0, T = 0;
  for (let j = Math.ceil(ya / dx); j < Math.floor(yb / dx); j++) {
    T = Math.max(T, top[j]!);
    for (let k = Math.ceil(za / dx); k < Math.floor(zb / dx); k++) {
      const c = j + ny * k; cells++; if (id[c]! < 0) { empty++; continue; }
      const up = c + ny, rt = c + 1;
      if (id[up]! >= 0 && id[up] !== id[c]) bl++;
      if (id[rt]! >= 0 && id[rt] !== id[c]) br++;
    }
  }
  const nl = (zb - za) / ((Lb - La) || 1), roadsIn = (yb - ya) / o.s, layersIn = Lb - La;
  return {
    porosity: empty / cells, thickness: T * dx, pitch: nl,
    bondLayer: (bl * dx) / (roadsIn * o.s * layersIn), bondRoad: (br * dx) / (roadsIn * layersIn * nl),
    moved: moved / all, lost: lost / all, gap, height, id, ny, nz, dx, y0,
  };
}
