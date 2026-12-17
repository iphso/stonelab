// Inputs for a crack-map surrogate: for every judged shape that has a crack map (restarts.test.ts output), the static
// physics the loop already has, per design cell. DIR=dir IDS=h0,h1 [GPU=0] npx vitest run --root . scripts/crack-features.test.ts
// Writes <id>-features.f32: per mapped shape, CH channels x NX*NY*NZ (channel-major), in -cracks.f32 order of the
// mapped rows; <id>-features.json lists, per entry, the shape index and its row (arm, n, restart, score).
//   0 rho  1 solid (rho >= 0.5 or pad)  2 pad  3 clamped  4 loaded
//   5 crack index (TopoOpt.index: beads along the local principal stress, welds 0.6, the optimizer's own measure)
//   6..11 stress (xx yy zz yz xz xy, MPa at 100 N)  12, 13 cos, sin of twice the streamline bead angle  14 its weight
// The solve is the one stressField makes (binary shape, stiffness problem, up z), so 12..14 are the print's own beads.
import { readFileSync, writeFileSync, appendFileSync } from "node:fs";
import { it } from "vitest";
import { installNodeWebGpu, selectNvidiaGpu } from "webgpu-compute-kit/node-gpu";
import { requestComputeDevice } from "webgpu-compute-kit";
import { GpuTopo } from "@stonelab/physics/solid/gpuTopo";
import { TopoOpt } from "@stonelab/physics/solid/topopt";
import { NX, NY, NZ, topo } from "../src/design/cases";
import { caseById } from "../src/design/family";

const N = NX * NY * NZ, CH = 15, REACH = 2;
it("crack-map surrogate features", async () => {
  const E = process.env; await selectNvidiaGpu(E.GPU ? +E.GPU : "auto", 2048); await installNodeWebGpu();
  const { device } = await requestComputeDevice({ raiseLimits: ["maxStorageBuffersPerShaderStage", "maxStorageBufferBindingSize", "maxBufferSize"], onUncapturedError: (e) => { throw new Error(e.message); } });
  const dir = E.DIR!, t0 = performance.now();
  for (const id of (E.IDS ?? "h0").split(",")) {
    const k = caseById(id), rows: Record<string, any>[] = JSON.parse(readFileSync(`${dir}/${id}-family.json`, "utf8")).rows;
    const shapes = new Float32Array(readFileSync(`${dir}/${id}-shapes.f32`).buffer.slice(0)), cracks = new Float32Array(readFileSync(`${dir}/${id}-cracks.f32`).buffer.slice(0));
    const g = new GpuTopo(device, 3e-4), t = new TopoOpt(topo(k, { volume: 0.2, up: 2, objective: "stiffness", weld: 0.6 }), g.solve), p = t.p, mx = NX + 1, my = NY + 1;
    const node = (c: number, a: number) => (c % NX) + (a & 1) + mx * ((Math.floor(c / NX) % NY) + ((a >> 1) & 1) + my * (Math.floor(c / (NX * NY)) + (a >> 2)));
    const clamp = new Float32Array(N), load = new Float32Array(N);
    for (let c = 0; c < N; c++) for (let a = 0; a < 8; a++) { const q = node(c, a); if (!Number.isNaN(p.fixed[3 * q]!)) clamp[c] = 1; if (p.force[3 * q] || p.force[3 * q + 1] || p.force[3 * q + 2]) load[c] = 1; }
    writeFileSync(`${dir}/${id}-features.f32`, ""); const list: Record<string, any>[] = [];
    for (const r of rows) {
      if (!("shape" in r) || Number.isNaN(cracks[N * r.shape]!)) continue;
      const rho = shapes.subarray(N * r.shape, N * (r.shape + 1)), bin = Float64Array.from({ length: N }, (_, c) => (Number.isNaN(p.keep[c]!) ? (rho[c]! >= 0.5 ? 1 : 0) : p.keep[c]!));
      t.forward = () => ({ rho: bin, back: (q: Float64Array) => q }); await t.evaluate(true);
      const f = new Float32Array(CH * N), C = new Float64Array(N), S = new Float64Array(N);
      for (let c = 0; c < N; c++) {
        f[c] = rho[c]!; f[N + c] = bin[c]!; f[2 * N + c] = p.keep[c] === 1 ? 1 : 0; f[3 * N + c] = clamp[c]!; f[4 * N + c] = load[c]!; f[5 * N + c] = t.index[c]!;
        if (!bin[c]) continue;
        const s = (t as any).stress(t.u, c) as Float64Array; for (let i = 0; i < 6; i++) f[(6 + i) * N + c] = s[i]!;
        const [x, y, v] = t.principal(c), w = Math.abs(v); C[c] = w * (x * x - y * y); S[c] = w * 2 * x * y;
      }
      // The streamline field exactly as stressField smooths it (align.ts).
      for (let q = 0; q < NZ; q++) for (let j = 0; j < NY; j++) for (let i = 0; i < NX; i++) {
        let a = 0, b = 0;
        for (let z = -REACH; z <= REACH; z++) for (let y = -REACH; y <= REACH; y++) for (let x = -REACH; x <= REACH; x++) {
          const u = i + x, v = j + y, w2 = q + z; if (u < 0 || v < 0 || w2 < 0 || u >= NX || v >= NY || w2 >= NZ) continue;
          const w = 1 - Math.hypot(x, y, z) / (REACH + 1); if (w <= 0) continue; const c = u + NX * (v + NY * w2); a += w * C[c]!; b += w * S[c]!;
        }
        const c = i + NX * (j + NY * q), m = Math.hypot(a, b); f[12 * N + c] = m ? a / m : 0; f[13 * N + c] = m ? b / m : 0; f[14 * N + c] = m;
      }
      appendFileSync(`${dir}/${id}-features.f32`, Buffer.from(f.buffer)); list.push({ shape: r.shape, arm: r.arm, n: r.n, restart: r.restart, score: r.score });
    }
    writeFileSync(`${dir}/${id}-features.json`, JSON.stringify({ CH, rows: list })); g.destroy();
    console.log(`${id} ${((performance.now() - t0) / 1000).toFixed(0)}s ${list.length} shapes`);
  }
}, 24 * 3600_000);
