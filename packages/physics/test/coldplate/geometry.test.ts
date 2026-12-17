/**
 * Geometry import (geometry.ts): mesh voxelisation, feature-plane grids, openings and ports.
 *   - boxes voxelise to exactly the cells whose centres they contain, with overlapping shells,
 *     inverted normals and rays through triangle diagonals;
 *   - an open mesh is reported as leaking;
 *   - the hand-built parallel plates (Z, U, I), exported box by box as meshes and voxelised onto their
 *     own grids, reproduce the hand-painted materials cell for cell;
 *   - importPlate on the U plate's meshes (mm) puts every wall on a grid face: coolant volume exact,
 *     two openings on y-, inlet velocity = flow / port area, heater area exact, and no cut cells;
 *   - cut-cell wall distances put each fluid/solid link's wall on the cylinder, and a stepped round
 *     pipe's developed dp/dx (CPU flow solver, D/h 8) moves from -8% to within 4% of Hagen-Poiseuille;
 *   - cut-cell apertures (cutCellApertures) give each face and cell the sampled open fraction along
 *     all three axes (a cylinder along each axis: face and volume fractions sum to the exact areas), and
 *     plane Poiseuille flow between slabs whose walls sit inside cells comes within 1.5% of 3 mu U / b^2.
 */
import { describe, expect, it } from "vitest";
import { boxMesh, cutCellApertures, cutCellWalls, cylinderMesh, findPlateOpenings, importPlate, mergeMeshes, orientOutward, signedVolume, voxelizeMesh } from "../../src/coldplate/geometry";
import { FlowSolver } from "../../src/coldplate/flow";
import { roundPipe } from "./fixtures";
import { Grid3, uniformFaces, type Box } from "../../src/coldplate/grid";
import { parallelPlate, type PlateSpec } from "../../src/coldplate/cases/parallelPlate";
import { parseStl, writeStl, type Mesh } from "../../src/mesh/io";

const unit = () => new Grid3(uniformFaces(0, 1, 10), uniformFaces(0, 1, 10), uniformFaces(0, 1, 10));
const count = (m: Uint8Array) => m.reduce((s, v) => s + v, 0);
const flip = (m: Mesh): Mesh => { const i = new Uint32Array(m.indices); for (let t = 0; t < i.length; t += 3) [i[t + 1], i[t + 2]] = [i[t + 2]!, i[t + 1]!]; return { positions: m.positions, indices: i }; };

describe("geometry: voxelisation", () => {
  it("a box holds exactly the cells whose centres it contains (rays through its diagonals too)", () => {
    const g = unit();
    const r = voxelizeMesh(g, boxMesh([0.2, 0.6, 0.2, 0.6, 0.2, 0.6]), 1);
    expect(count(r.inside)).toBe(64);
    expect(r.leaks).toBe(0);
    // Inverted normals: the orientation comes from the signed volume.
    expect(count(voxelizeMesh(g, flip(boxMesh([0.2, 0.6, 0.2, 0.6, 0.2, 0.6])), 1).inside)).toBe(64);
  });
  it("overlapping shells form a union (winding number, not parity)", () => {
    const g = unit();
    const m = mergeMeshes([boxMesh([0, 0.6, 0, 0.6, 0, 1]), boxMesh([0.4, 1, 0.4, 1, 0, 1])]);
    expect(count(voxelizeMesh(g, m, 1).inside)).toBe(10 * (36 + 36 - 4));
  });
  it("an open mesh is reported as leaking", () => {
    const b = boxMesh([0.2, 0.6, 0.2, 0.6, 0.2, 0.6]);
    const open = { positions: b.positions, indices: b.indices.slice(0, b.indices.length - 6) }; // drop one face
    expect(voxelizeMesh(unit(), open, 1).leaks).toBeGreaterThan(0);
  });
  it("cylinders are closed and outward, and survive an STL round trip", () => {
    for (const axis of [0, 1, 2]) {
      const c = cylinderMesh(axis, 0, 2, 0, 0, 1, 64);
      expect(signedVolume(c)).toBeCloseTo(2 * 0.5 * 64 * Math.sin((2 * Math.PI) / 64), 5); // float32 positions
      const back = parseStl(writeStl(c));
      expect(signedVolume(back)).toBeCloseTo(signedVolume(c), 5);
    }
    expect(signedVolume(orientOutward(flip(boxMesh([0, 1, 0, 2, 0, 3]))))).toBeCloseTo(6, 12);
  });
});

const demo = (ports: PlateSpec["ports"]): PlateSpec => ({
  nCh: 10, wCh: 1e-3, wFin: 1e-3, hCh: 3e-3, lCh: 50e-3, base: 3e-3, lid: 2e-3, sideWall: 3e-3,
  header: { length: 6e-3 }, endWall: 3e-3, ports,
  metal: { name: "copper", k: 390 }, coolant: { name: "water", rho: 998, cp: 4182, k: 0.6, mu: 1e-3 },
  flowRate: 0.3e-3 / 60, Tin: 298.15, heaters: [{ rect: [19e-3, 49e-3, 0, 1], power: 200 }],
});

describe("geometry: the hand-built plates as meshes", () => {
  it("voxelising each painted box reproduces the plate's materials cell for cell (Z, U, I)", () => {
    for (const ports of ["Z", "U", "I"] as const) {
      const p = parallelPlate(demo(ports));
      const mat = new Uint8Array(p.grid.n).fill(3);
      for (const { box, material } of p.boxes) {
        const { inside, leaks } = voxelizeMesh(p.grid, boxMesh(box), 1);
        expect(leaks).toBe(0);
        for (let c = 0; c < mat.length; c++) if (inside[c]) mat[c] = material;
      }
      let diff = 0;
      for (let c = 0; c < mat.length; c++) if (mat[c] !== p.mat[c]) diff++;
      expect(diff, ports).toBe(0);
    }
  });

  it("importPlate (U plate, mm meshes) puts every wall on a grid face", () => {
    const p = parallelPlate(demo("U"));
    const s = p.spec, T = 20e-3; // the case's port-tube offset in y
    const plate: Box = [0, 2 * s.endWall + 2 * s.header.length + s.lCh, T, T + 2 * s.sideWall + 10 * s.wCh + 9 * s.wFin, 0, s.base + s.hCh + s.lid];
    const clip = (b: Box): Box | null => {
      const c: Box = [Math.max(b[0], plate[0]), Math.min(b[1], plate[1]), Math.max(b[2], plate[2]), Math.min(b[3], plate[3]), Math.max(b[4], plate[4]), Math.min(b[5], plate[5])];
      return c[1] > c[0] && c[3] > c[2] && c[5] > c[4] ? c : null;
    };
    // Parts in mm, shifted so the plate's corner is at the origin.
    const mm = (b: Box): Box => [b[0] * 1e3, b[1] * 1e3, (b[2] - T) * 1e3, (b[3] - T) * 1e3, b[4] * 1e3, b[5] * 1e3];
    const byMat = (m: number) => mergeMeshes(p.boxes.filter((b) => b.material === m).map((b) => clip(b.box)).filter((b): b is Box => !!b).map((b) => boxMesh(mm(b))));
    const fluidVol = (() => { // exact: channels + two headers + two port cuts through the side wall
      const hd = s.hCh;
      return 10 * s.wCh * s.hCh * s.lCh + 2 * s.header.length * (10 * s.wCh + 9 * s.wFin) * hd + 2 * s.header.length * s.sideWall * hd;
    })();
    const parts = [{ name: "body", mesh: byMat(0), material: 0 }, { name: "lid", mesh: byMat(2), material: 2 }, { name: "coolant", mesh: byMat(1), material: 1 }];
    const imp = importPlate({
      parts,
      units: "mm", materials: [s.metal, { name: "water", k: 0.6 }, s.metal], fluidMaterial: 1, coolant: s.coolant, Tin: s.Tin,
      ports: [
        { name: "in", side: "y-", near: [6, 4.5], kind: "inlet", flowRate: s.flowRate, extend: 20e-3 },
        { name: "out", side: "y-", near: [65, 4.5], kind: "outlet", extend: 20e-3 },
      ],
      heaters: [{ side: "z-", rect: [19, 49, 0, 100], power: 200 }],
      cellSize: 0.5e-3,
    });
    const g = imp.grid;
    expect(Object.values(imp.diagnostics.leaks).every((l) => l === 0)).toBe(true);
    // Every wall is on a face, so cut cells change nothing.
    expect(imp.diagnostics.wallLinks!.cut).toBe(0);
    expect(imp.wallDist).toBeUndefined();
    let vol = 0;
    for (let k = 0; k < g.nz; k++) for (let j = 0; j < g.ny; j++) for (let i = 0; i < g.nx; i++)
      if (imp.mat[g.idx(i, j, k)] === 1 && g.yc[j]! > 0) vol += g.volume(i, j, k);
    expect(vol / fluidVol - 1).toBeLessThan(1e-9);
    expect(1 - vol / fluidVol).toBeLessThan(1e-9);
    expect(imp.openings.filter((o) => o.side === "y-").length).toBe(2);
    // The openings a UI offers before ports are chosen are the same ones.
    const pre = findPlateOpenings({ parts, units: "mm", materials: [s.metal, { name: "water", k: 0.6 }, s.metal], fluidMaterial: 1, coolant: s.coolant, Tin: s.Tin, cellSize: 0.5e-3 });
    expect(pre.openings.map((o) => [o.side, o.area, ...o.centroid])).toEqual(imp.openings.map((o) => [o.side, o.area, ...o.centroid]));
    expect(imp.ports[0]!.opening.area).toBeCloseTo(s.header.length * s.hCh, 12);
    expect(imp.ports[0]!.velocity).toBeCloseTo(s.flowRate / (s.header.length * s.hCh), 9);
    expect(g.yf[0]).toBeCloseTo(-20e-3, 12);
    // Heater: x 19..49 mm over the full width (the rect is clipped to the solid faces).
    const hp = imp.heaterPatches[0]!;
    if (hp.kind !== "flux") throw new Error("heater is not a flux patch");
    const q = hp.q as (x: number, y: number, z: number) => number;
    expect(q(30e-3, 10e-3, 0) * 30e-3 * (plate[3] - plate[2])).toBeCloseTo(200, 6);
    expect(q(30e-3, -10e-3, 0)).toBe(0); // under the port stub: surroundings, not heated
  });
});

describe("geometry: cut-cell walls", () => {
  it("wall distances land on the cylinder surface", () => {
    const g = new Grid3(uniformFaces(0, 1, 4), uniformFaces(0, 1, 16), uniformFaces(0, 1, 12));
    const R = 0.37, n = 512;
    const { inside } = voxelizeMesh(g, cylinderMesh(0, -0.1, 1.1, 0.5, 0.5, R, n), 1);
    const r = cutCellWalls(g, (c) => inside[c] === 1, [cylinderMesh(0, -0.1, 1.1, 0.5, 0.5, R, n)], 1);
    expect(r.missing).toBe(0);
    expect(r.cut).toBeGreaterThan(0.9 * r.links); // a few crossings fall on the face itself
    let worst = 0;
    for (let k = 0; k < g.nz; k++)
      for (let j = 0; j < g.ny; j++) {
        const c = g.idx(1, j, k);
        for (const [a, side] of [[1, 0], [1, 1], [2, 0], [2, 1]] as const) {
          const w = r.wallDist[6 * c + 2 * a + side]!;
          if (!(w > 0)) continue;
          const y = g.yc[j]! + (a === 1 ? (side ? w : -w) : 0), z = g.zc[k]! + (a === 2 ? (side ? w : -w) : 0);
          worst = Math.max(worst, Math.abs(Math.hypot(y - 0.5, z - 0.5) - R));
        }
        expect(r.wallDist[6 * c]).toBe(0); // no walls along the axis
      }
    expect(worst).toBeLessThan(R * (1 - Math.cos(Math.PI / n)) + 1e-6); // polygon chord error
  });

  it("a stepped round pipe's dp/dx comes within 4% of Hagen-Poiseuille with cut cells (CPU flow)", () => {
    const err = (cut: boolean) => {
      const { p, dpdxError } = roundPipe(cut);
      const fs = new FlowSolver({ grid: p.grid, fluid: p.mat.map((m) => (m === 1 ? 1 : 0)), rho: p.coolant.rho, mu: 1e-3, boundaries: p.flowBoundaries, wallDist: p.wallDist });
      expect(fs.solve({ tol: 1e-9, maxOuter: 4000 }).converged).toBe(true);
      return dpdxError(fs.p);
    };
    expect(err(false)).toBeLessThan(-0.07);
    expect(Math.abs(err(true))).toBeLessThan(0.04);
  });

});

describe("geometry: cut-cell apertures", () => {
  it("open fractions of a cylinder along each axis add up to its true areas and volume", () => {
    const g = new Grid3(uniformFaces(-1, 1, 16), uniformFaces(-1, 1, 16), uniformFaces(-1, 1, 16));
    const R = 0.63;
    for (let ax = 0; ax < 3; ax++) {
      const m = cylinderMesh(ax, -2, 2, 0.05, -0.03, R, 512);
      const ap = cutCellApertures(g, () => true, [m], 1, 8, 0);
      // Solid volume and the solid area of a face plane normal to each axis.
      let vs = 0;
      for (let c = 0; c < g.n; c++) vs += (1 - ap.vfrac[c]!) * 0.125 ** 3;
      expect(Math.abs(vs / (Math.PI * R * R * 2) - 1)).toBeLessThan(0.01);
      for (let a = 0; a < 3; a++) {
        if (a === ax) continue; // planes along the axis: the solid area is a 2 R x 2 strip
        const [d0, d1] = a === 0 ? [17, 16] : a === 1 ? [16, 17] : [16, 16];
        let As = 0;
        for (let q = 0; q < 16 * 16; q++) {
          const u = q % 16, v = Math.floor(q / 16);
          // Face (u, v) of the plane through x_a = 0 (face index 8 along a).
          const idx = a === 0 ? 8 + d0 * (u + d1 * v) : a === 1 ? u + d0 * (8 + d1 * v) : u + d0 * (v + d1 * 8);
          As += (1 - ap.apert[a][idx]!) * 0.125 ** 2;
        }
        expect(Math.abs(As / (2 * Math.sqrt(R * R - (a === 0 ? 0.05 : a === 1 ? -0.03 : 0) ** 2) * 2) - 1)).toBeLessThan(0.02);
      }
    }
  });
  it("plane Poiseuille between slabs whose walls cut cells: dp/dx within 1.5% (CPU flow)", () => {
    const ny = 20;
    for (const b of [0.73, 0.7625, 0.81]) {
      const g = new Grid3(uniformFaces(0, 2, 10), uniformFaces(-1, 1, ny), uniformFaces(0, 0.1, 1));
      const ap = cutCellApertures(g, () => true, [boxMesh([-1, 3, -2, -b, -1, 1]), boxMesh([-1, 3, b, 2, -1, 1])], 1, 8, 0.02);
      const fs = new FlowSolver({
        grid: g, fluid: ap.fluid, rho: 1, mu: 1, apert: ap.apert, vfrac: ap.vfrac, boundaries: [
          { name: "in", side: "x-", kind: "inlet", velocity: (_x, y) => Math.max(0, 1.5 * (1 - (y / b) ** 2)) },
          { name: "out", side: "x+", kind: "outlet", p: 0 },
          { name: "z-", side: "z-", kind: "symmetry" }, { name: "z+", side: "z+", kind: "symmetry" },
        ],
      });
      expect(fs.solve({ tol: 1e-10, maxOuter: 5000 }).converged).toBe(true);
      let Q = 0;
      for (let j = 0; j < ny; j++) Q += fs.vel[0]![5 + 11 * j]! * ap.apert[0][5 + 11 * j]! * 0.1;
      // The sampled wall: the open fraction of the cut cells (8 samples per cell).
      let open = 0;
      for (let j = 0; j < ny; j++) open += ap.vfrac[g.idx(5, j, 0)]! * 0.1;
      const bs = open / 2, dpdx = (fs.p[g.idx(3, 10, 0)]! - fs.p[g.idx(7, 10, 0)]!) / 0.8;
      expect(Math.abs(dpdx / ((3 * (Q / (2 * bs))) / bs ** 2) - 1)).toBeLessThan(0.015);
    }
  });
  it("importPlate with cutCells 'apertures': the round pipe's dp/dx within 2% of Hagen-Poiseuille at the imposed flow (CPU flow)", () => {
    const { p, dpdxError } = roundPipe("apertures");
    expect(p.cut).toBeDefined();
    const fs = new FlowSolver({ grid: p.grid, fluid: p.cut!.fluid, rho: p.coolant.rho, mu: 1e-3, boundaries: p.flowBoundaries, apert: p.cut!.apert, vfrac: p.cut!.vfrac });
    fs.solve({ tol: 1e-9, maxOuter: 4000 });
    // The mass flow carried is the specified one.
    const g = p.grid;
    let Q = 0;
    for (let k = 0; k < g.nz; k++) for (let j = 0; j < g.ny; j++) { const f = 5 + (g.nx + 1) * (j + g.ny * k); Q += fs.vel[0]![f]! * p.cut!.apert[0][f]! * g.dy[j]! * g.dz[k]!; }
    expect(Math.abs(Q / p.flowRate - 1)).toBeLessThan(1e-6);
    expect(Math.abs(dpdxError(fs.p))).toBeLessThan(0.02);
  });
});
