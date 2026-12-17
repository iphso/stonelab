import { describe, expect, it } from "vitest";
import { unzipSync } from "fflate";
import { resolveConfig } from "../../src/solver3d/config.js";
import { buildHierarchy, buildMask, coarsenLevel, fineLevel, gridGeom, makeSdf, MASK } from "../../src/solver3d/geometry.js";
import { encodeNpy, encodeNpz } from "../../src/solver3d/output.js";
import { besselJ1, initialVelocity, J1_ZERO } from "../../src/solver3d/init.js";

const tube = (nx = 24, nz = 8, h = 0.1, hz = 0.1) =>
  resolveConfig({ grid: { nx, ny: nx, nz, h, hz }, geometry: { tube: { radius: 1.0 } }, fluid: { nu: 1 }, time: { tEnd: 1 } });

describe("solver3d geometry", () => {
  it("classifies nodes by the SDF and marks unknowns", () => {
    const c = tube();
    const g = gridGeom(c);
    const mask = buildMask(g, makeSdf(c));
    let w = 0;
    for (const m of mask) if (m & MASK.W) w++;
    // w nodes sit at the cell centres in x/y: their count per plane approximates pi R^2 / h^2.
    expect(w / g.nz).toBeGreaterThan(0.95 * (Math.PI / 0.01));
    expect(w / g.nz).toBeLessThan(1.05 * (Math.PI / 0.01));
    // Every open face's two cells are unknowns.
    for (let k = 0; k < g.nz; k++) for (let j = 0; j < g.ny; j++) for (let i = 1; i < g.nx; i++) {
      const c0 = i + g.nx * (j + g.ny * k);
      if (mask[c0]! & MASK.U) {
        expect(mask[c0]! & MASK.UNKNOWN).toBeTruthy();
        expect(mask[c0 - 1]! & MASK.UNKNOWN).toBeTruthy();
      }
    }
  });

  it("rejects a tube touching the box edge", () => {
    expect(() => resolveConfig({ grid: { nx: 20, ny: 20, nz: 4, h: 0.1, hz: 0.1 }, geometry: { tube: { radius: 1.0 } }, fluid: { nu: 1 }, time: { tEnd: 1 } })).toThrow();
  });

  it("the fine operator is symmetric with diag = sum of the face coefficients", () => {
    const c = tube(24, 4);
    const g = gridGeom(c);
    const L = fineLevel(g, buildMask(g, makeSdf(c)));
    const { nx, ny, nz } = g;
    for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
      const q = i + nx * (j + ny * k);
      const ip = ((i + 1) % nx) + nx * (j + ny * k), jp = i + nx * (((j + 1) % ny) + ny * k), kp = i + nx * (j + ny * ((k + 1) % nz));
      const d = L.coef[4 * q]! + L.coef[4 * ip]! + L.coef[4 * q + 1]! + L.coef[4 * jp + 1]! + L.coef[4 * q + 2]! + L.coef[4 * kp + 2]!;
      expect(L.coef[4 * q + 3]).toBeCloseTo(d, 3);
    }
  });

  it("coarsening reproduces the rediscretised coefficients on an open region", () => {
    // An all-open 8^3 periodic level with h = 1: beta = 1 everywhere.
    const n = 8;
    const coef = new Float32Array(4 * n ** 3);
    for (let c = 0; c < n ** 3; c++) coef.set([1, 1, 1, 6], 4 * c);
    const C = coarsenLevel({ dims: [n, n, n], factor: [1, 1, 1], coef, dir: new Float32Array(n ** 3), unknowns: n ** 3, singular: true }, [2, 2, 2]);
    expect(Array.from(C.coef.slice(0, 4))).toEqual([0.25, 0.25, 0.25, 1.5]);
    // Semi-coarsening (x, y only): z keeps beta = 1.
    const S = coarsenLevel({ dims: [n, n, n], factor: [1, 1, 1], coef, dir: new Float32Array(n ** 3), unknowns: n ** 3, singular: true }, [2, 2, 1]);
    expect(Array.from(S.coef.slice(0, 4))).toEqual([0.25, 0.25, 1, 3]);
  });

  it("semi-coarsens anisotropic cells first", () => {
    const c = tube(32, 32, 0.075, 0.15);
    const g = gridGeom(c);
    const H = buildHierarchy(g, buildMask(g, makeSdf(c)));
    expect(H[1]!.factor).toEqual([2, 2, 1]);
    expect(H[2]!.factor).toEqual([2, 2, 2]);
  });

  it("discs and a rod enter the SDF", () => {
    const c = resolveConfig({ grid: { nx: 24, ny: 24, nz: 8, h: 0.1, hz: 0.1 }, geometry: { tube: { radius: 1 }, rodRadius: 0.1, discs: [{ z: 0.4, radius: 0.5, thickness: 0.1 }] }, fluid: { nu: 1 }, time: { tEnd: 1 } });
    const sdf = makeSdf(c);
    expect(sdf(0.3, 0, 0.4)).toBeLessThan(0); // inside the disc
    expect(sdf(0.7, 0, 0.4)).toBeGreaterThan(0); // between disc edge and tube
    expect(sdf(0.05, 0, 0.0)).toBeLessThan(0); // inside the rod
    expect(sdf(0.3, 0, 0.0)).toBeGreaterThan(0);
    expect(sdf(0.3, 0, 0.4 + 0.8)).toBeLessThan(0); // the periodic image (Lz = 0.8)
  });
});

describe("solver3d init", () => {
  it("J1 has its first zero at j11", () => {
    expect(Math.abs(besselJ1(J1_ZERO))).toBeLessThan(1e-12);
    expect(besselJ1(1)).toBeCloseTo(0.44005058574, 10);
  });

  it("the turbulent perturbation is discretely divergence-free before masking", () => {
    const c = resolveConfig({ grid: { nx: 24, ny: 24, nz: 16, h: 0.1, hz: 0.1 }, geometry: { tube: { radius: 1 } }, fluid: { nu: 1 }, init: { type: "turbulent", bulk: 1, amplitude: 1, seed: 2 }, time: { tEnd: 1 } });
    const g = gridGeom(c);
    // A mask with every node open (so nothing is zeroed): the curl's divergence is round-off.
    const open = new Uint32Array(g.nx * g.ny * g.nz).fill(MASK.U | MASK.V | MASK.W | MASK.UNKNOWN);
    const v = initialVelocity(c, g, open);
    const { nx, ny, nz } = g;
    let maxDiv = 0, maxV = 0;
    for (let k = 0; k < nz; k++) for (let j = 0; j < ny - 1; j++) for (let i = 0; i < nx - 1; i++) {
      const q = i + nx * (j + ny * k);
      const d = v[4 * (q + 1)]! - v[4 * q]! + v[4 * (q + nx) + 1]! - v[4 * q + 1]! + v[4 * (i + nx * (j + ny * ((k + 1) % nz))) + 2]! - v[4 * q + 2]!;
      maxDiv = Math.max(maxDiv, Math.abs(d));
      maxV = Math.max(maxV, Math.abs(v[4 * q]!));
    }
    expect(maxV).toBeGreaterThan(0.1);
    expect(maxDiv).toBeLessThan(1e-5 * maxV);
  });
});

describe("solver3d output", () => {
  it("writes .npy v1.0 with 64-byte-aligned headers inside a stored zip", () => {
    const a = new Float32Array([1, 2, 3, 4, 5, 6]);
    const npy = encodeNpy(a, [2, 3]);
    expect(Array.from(npy.slice(0, 8))).toEqual([0x93, 0x4e, 0x55, 0x4d, 0x50, 0x59, 1, 0]);
    const hl = npy[8]! | (npy[9]! << 8);
    expect((10 + hl) % 64).toBe(0);
    const header = new TextDecoder().decode(npy.slice(10, 10 + hl));
    expect(header).toContain("'descr': '<f4'");
    expect(header).toContain("'shape': (2, 3)");
    expect(Array.from(new Float32Array(npy.slice(10 + hl).buffer))).toEqual([1, 2, 3, 4, 5, 6]);
    const files = unzipSync(encodeNpz({ a: { data: a, shape: [6] }, m: { data: new Uint32Array([7]), shape: [1] } }));
    expect(Object.keys(files).sort()).toEqual(["a.npy", "m.npy"]);
    expect(new TextDecoder().decode(files["m.npy"]!.slice(10, 60))).toContain("'<u4'");
  });
});

describe("solver3d thin walls (geometry.thinWalls)", () => {
  // A 0.05-thick disc (radius 0.6) in a tube of radius 1 on h = hz = 0.1: thinner than a cell.
  const disc = (z: number, thinWalls: boolean) =>
    resolveConfig({ grid: { nx: 24, ny: 24, nz: 8, h: 0.1, hz: 0.1 }, geometry: { tube: { radius: 1.0 }, discs: [{ z, radius: 0.6, thickness: 0.05 }], thinWalls }, fluid: { nu: 1 }, time: { tEnd: 1 } });
  // Does the column of cells (i, j) have an open w face at every level (an axial leak path)?
  const leaks = (mask: Uint32Array, nx: number, nz: number, i: number, j: number) => {
    for (let k = 0; k < nz; k++) if (!(mask[i + nx * (j + nx * k)]! & MASK.W)) return false;
    return true;
  };

  it("a disc between two w-face planes vanishes from the node mask, and thin walls close it", () => {
    // z = 0.43: between the w faces at 0.4 and 0.5 and clear of both (and of the centre at 0.45).
    for (const thin of [false, true]) {
      const c = disc(0.43, thin);
      const g = gridGeom(c);
      const mask = buildMask(g, makeSdf(c), false, false, thin);
      let leaking = 0, inside = 0;
      for (let j = 0; j < g.ny; j++) for (let i = 0; i < g.nx; i++) {
        const x = (i + 0.5 - g.nx / 2) * g.h, y = (j + 0.5 - g.ny / 2) * g.h;
        if (Math.hypot(x, y) > 0.55) continue;
        inside++;
        if (leaks(mask, g.nx, g.nz, i, j)) leaking++;
      }
      expect(inside).toBeGreaterThan(80);
      if (thin) expect(leaking).toBe(0);
      else expect(leaking).toBe(inside);
    }
  });

  it("a disc on a w-face plane closes those w nodes and cuts the u/v links across it", () => {
    const c = disc(0.4, true);
    const g = gridGeom(c);
    const mask = buildMask(g, makeSdf(c), false, false, true);
    const i = 12, j = 12; // a column near the axis
    const at = (k: number) => mask[i + g.nx * (j + g.ny * k)]!;
    expect(at(4) & MASK.W).toBe(0); // the w node on the disc
    expect(at(3) & MASK.W).toBeTruthy();
    // u in cell k = 3 (z = 0.35) and k = 4 (z = 0.45) are open; their z link crosses the disc.
    expect(at(3) & MASK.U).toBeTruthy();
    expect(at(4) & MASK.U).toBeTruthy();
    expect(at(3) & (MASK.CUT << (3 * 0 + 2))).toBeTruthy();
    expect(at(3) & (MASK.CUT << (3 * 1 + 2))).toBeTruthy();
    expect(at(2) & (MASK.CUT << (3 * 0 + 2))).toBe(0);
    expect(at(3) & MASK.NEAR).toBeTruthy();
    expect(at(4) & MASK.NEAR).toBeTruthy();
    // Outside the disc radius nothing is cut.
    const o = 2 + g.nx * (12 + g.ny * 3);
    expect(mask[o]! >>> 8).toBe(0);
    // Without the flag the same mask has no cut bits.
    const plain = buildMask(g, makeSdf(c), false, false, false);
    expect(plain.some((m) => m >>> 8 !== 0)).toBe(false);
  });
});
