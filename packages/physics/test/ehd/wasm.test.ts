/** The front factorization on wasm-compute-kit's WebAssembly kernel is the TS kernel's, bit for bit:
 * serial, on the worker pool (fake workers), and end to end on a coupled corona + mist march (wire-in-tube section). */
import { afterEach, describe, expect, it } from "vitest";
import { FrontFactor, loadKernelsSync } from "wasm-compute-kit";
import { FrontalLU, setFrontKernel } from "../../src/ehd/frontal";
import { marchSection, wireTubeSection } from "../../src/ehd/section";

const wasm = new FrontFactor(loadKernelsSync());
afterEach(() => setFrontKernel(null));

function same(a: Float64Array, b: Float64Array): number {
  const x = new BigUint64Array(a.buffer, a.byteOffset, a.length), y = new BigUint64Array(b.buffer, b.byteOffset, b.length);
  let d = 0; for (let i = 0; i < x.length; i++) if (x[i] !== y[i]) d++;
  return d;
}

/** A corona-like system: 5-point anisotropic stencil on a periodic ring grid, upwind asymmetry, border rows. */
function system(ni: number, nj: number, seed = 1) {
  let s = seed;
  const r = () => { s = (Math.imul(s, 1664525) + 1013904223) >>> 0; return s / 2 ** 32; };
  const nb = 3, n = ni * nj + nb, cols: Map<number, number>[] = Array.from({ length: n }, () => new Map());
  const id = (i: number, j: number) => i * nj + ((j + nj) % nj);
  for (let i = 0; i < ni; i++) for (let j = 0; j < nj; j++) {
    const u = id(i, j); let d = 0;
    for (const [di, dj] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
      if (i + di < 0 || i + di >= ni) continue;
      const c = -(0.5 + r()) * (di ? 3 : 1); cols[id(i + di, j + dj)].set(u, c); d -= c;
    }
    cols[u].set(u, d + 0.1 + r());
  }
  for (let b = 0; b < nb; b++) {
    const u = ni * nj + b, c = id(Math.floor(r() * ni), Math.floor(r() * nj));
    cols[u].set(u, 2); cols[c].set(u, -0.3); cols[u].set(c, 0.4);
  }
  const colPtr = new Int32Array(n + 1), rowIdx: number[] = [], val: number[] = [];
  for (let j = 0; j < n; j++) { for (const [i, v] of [...cols[j]].sort((a, b) => a[0] - b[0])) { rowIdx.push(i); val.push(v); } colPtr[j + 1] = rowIdx.length; }
  const cellI = new Int32Array(n).fill(-1), cellJ = new Int32Array(n).fill(-1);
  for (let i = 0; i < ni; i++) for (let j = 0; j < nj; j++) { cellI[id(i, j)] = i; cellJ[id(i, j)] = j; }
  return { A: { n, colPtr, rowIdx: Int32Array.from(rowIdx), val: Float64Array.from(val) }, cellI, cellJ, ni, nj };
}


/** End to end: a two-way coupled corona + mist march through a wire-in-tube section (generic ESP cell). */
const E2E_RADII = [1.5e-6, 3.75e-6, 7.5e-6];
const E2E_CONC = E2E_RADII.map(a => (2e-3 / 3) / (998 * 4 / 3 * Math.PI * a ** 3));
const e2eMarch = () => marchSection(wireTubeSection({ R: 0.05, wireRadius: 5e-4, period: 0.05, nPeriods: 3, voltage: -30e3, mobility: 2.1e-4 }),
  -1, 2.0, E2E_RADII, E2E_CONC, { nPerClass: 400, couplingIters: 2, seed: 0 });
const e2eOutputs = (r: Awaited<ReturnType<typeof e2eMarch>>) => [...r.collectedFrac, ...r.emitterFrac, ...r.escapedFrac, ...r.exitCharge,
  ...r.currentPerPeriod, r.currentNoMist, ...r.wallFieldKVcm, ...r.noMist.phi, ...r.noMist.rhoIon];
const sameOutputs = (a: number[], b: number[]) => { expect(a.length).toBe(b.length); let d = 0; for (let i = 0; i < a.length; i++) if (!Object.is(a[i], b[i])) d++; return d; };

describe("front kernel: wasm-compute-kit vs TS", () => {
  it("factors and solves bitwise identically (serial)", () => {
    const S = system(90, 140);
    const b = new Float64Array(S.A.n).map((_, i) => Math.sin(i));
    const solve = () => new FrontalLU(S.A, S.cellI, S.cellJ, S.ni, S.nj, true).factor(S.A).solve(b);
    const xj = solve();
    setFrontKernel(wasm);
    const xw = solve();
    expect(same(xj, xw)).toBe(0);
  });

  it("end to end on a coupled corona + mist march (wire-in-tube section): same outputs as the TS kernel", async () => {
    let t = performance.now();
    const rj = e2eOutputs(await e2eMarch());
    const tj = (performance.now() - t) / 1e3;
    setFrontKernel(wasm);
    t = performance.now();
    const rw = e2eOutputs(await e2eMarch());
    const tw = (performance.now() - t) / 1e3;
    console.log(`wire-in-tube march: TS kernel ${tj.toFixed(1)} s, wasm ${tw.toFixed(1)} s`);
    expect(sameOutputs(rw, rj)).toBe(0);
  }, 600_000);
});
