// Bead-layout inputs for the crack-map surrogate: the print the judge breaks, per design cell. Run after
// crack-features.test.ts (reads its stresses). DIR=dir IDS=h0,h1 [GPU=0] npx vitest run --root . scripts/crack-beads.test.ts
// Per mapped shape (same rows, same order as <id>-features.json), the shape is printed again exactly as the judge printed
// it (streamline program from its own stress field, the row's iso, fine grid, weld 0.6) and its break field is summed
// into the design cells. Writes <id>-beads.f32 (CB channels x N, channel-major) and <id>-beads.json (mass check).
//   0 occupancy (judge elements present / cell volume)  1 mean fill phi  2 mean void
//   3, 4 cos, sin of twice the printed bead angle (fill-weighted mean)  5 its coherence (1: one direction, 0: crossing)
//   6 bead ends and starts in the cell (count)  7 weakest across-bead strength in the cell (MPa)
//   8..11 the print's own crack index, worst element in the cell: along the bead, across it, between layers, in-plane shear
//   12 the worst of 8..11  13 its mean over the cell's elements
// 8..13 put the design cell's stress (features ch 6..11, 100 N) on each element's own bead axes and lamina strengths:
// the optimizer's index (features ch 5) with the beads it assumes replaced by the ones printed.
import { readFileSync, writeFileSync, appendFileSync } from "node:fs";
import { it } from "vitest";
import { installNodeWebGpu, selectNvidiaGpu } from "webgpu-compute-kit/node-gpu";
import { requestComputeDevice } from "webgpu-compute-kit";
import { GpuTopo } from "@stonelab/physics/solid/gpuTopo";
import { breakField } from "@stonelab/physics/manufacturing/fdm/failure";
import { field, H, NX, NY, NZ, part } from "../src/design/cases";
import { caseById } from "../src/design/family";
import { aligned, stressField } from "../src/design/align";
import { PLA_DESIGN, printed } from "../src/design/evaluate";
import { AXES } from "../src/break/parts";

const N = NX * NY * NZ, CB = 14, CF = 15;
it("crack-map surrogate bead features", async () => {
  const E = process.env; await selectNvidiaGpu(E.GPU ? +E.GPU : "auto", 2048); await installNodeWebGpu();
  const { device } = await requestComputeDevice({ raiseLimits: ["maxStorageBuffersPerShaderStage", "maxStorageBufferBindingSize", "maxBufferSize"], onUncapturedError: (e) => { throw new Error(e.message); } });
  const dir = E.DIR!, t0 = performance.now();
  for (const id of (E.IDS ?? "h0").split(",")) {
    const k = caseById(id), rows: Record<string, any>[] = JSON.parse(readFileSync(`${dir}/${id}-family.json`, "utf8")).rows;
    const shapes = new Float32Array(readFileSync(`${dir}/${id}-shapes.f32`).buffer.slice(0)), feats = new Float32Array(readFileSync(`${dir}/${id}-features.f32`).buffer.slice(0));
    const list: Record<string, any>[] = JSON.parse(readFileSync(`${dir}/${id}-features.json`, "utf8")).rows, g = new GpuTopo(device, 3e-4), out: Record<string, any>[] = [];
    writeFileSync(`${dir}/${id}-beads.f32`, "");
    for (const [e, L] of list.entries()) {
      const r = rows.find((q) => q.shape === L.shape)!, rho = shapes.subarray(N * L.shape, N * (L.shape + 1)), walls = +(/(\d+) wall/.exec(r.program)![1]!);
      const p0 = aligned(await stressField(k, rho, g.fresh()), walls, [0], "own"), prog = { ...p0, name: `${p0.name}, stream`, o: { ...p0.o, paths: "stream" as const } };
      const P = part(k, field(rho), r.iso), rec = printed(P, prog), f = breakField(rec.deposit, { ...PLA_DESIGN, weld: 0.6 }, { plane: 1 }), ax = AXES[prog.pose];
      const o = new Float32Array(CB * N), cnt = new Float64Array(N), wsum = new Float64Array(N), C2 = new Float64Array(N), S2 = new Float64Array(N);
      o.fill(0); for (let c = 0; c < N; c++) o[7 * N + c] = Infinity;
      const cell = (x: number, y: number, z: number) => { const p = [0, 0, 0]; [x, y, z].forEach((v, i) => { p[ax[i]!] = v - (i < 2 ? 60 : 0); }); const i = Math.floor(p[0]! / H), j = Math.floor(p[1]! / H), q = Math.floor(p[2]! / H); return i < 0 || j < 0 || q < 0 || i >= NX || j >= NY || q >= NZ ? -1 : i + NX * (j + NY * q); };
      const vol = (f.h[0] * f.h[1] * f.h[2]) / H ** 3;
      for (let q = 0; q < f.nx * f.ny * f.nz; q++) {
        if (f.mat[q]! < 0) continue;
        const c = cell(f.origin[0] + f.h[0] * ((q % f.nx) + 0.5), f.origin[1] + f.h[1] * ((Math.floor(q / f.nx) % f.ny) + 0.5), f.origin[2] + f.h[2] * (Math.floor(q / (f.nx * f.ny)) + 0.5)); if (c < 0) continue;
        const L2 = f.palette[f.mat[q]!]!, ph = f.phi[q]!, th = f.angle[q]!, cs = Math.cos(th), sn = Math.sin(th);
        cnt[c]!++; o[N + c] += ph; o[2 * N + c] += f.rho[q]!; wsum[c] += ph; C2[c] += ph * Math.cos(2 * th); S2[c] += ph * Math.sin(2 * th);
        o[7 * N + c] = Math.min(o[7 * N + c]!, L2.T[1]);
        // The design cell's stress (xx yy zz yz xz xy) on this element's axes: b along the bead, a across, z up.
        const s = (i: number) => feats[(e * CF + 6 + i) * N + c]!, xx = s(0), yy = s(1), zz = s(2), yz = s(3), xz = s(4), xy = s(5);
        const bb = xx * cs * cs + yy * sn * sn + 2 * xy * cs * sn, aa = xx * sn * sn + yy * cs * cs - 2 * xy * cs * sn, ba = (yy - xx) * cs * sn + xy * (cs * cs - sn * sn);
        const bz = xz * cs + yz * sn, az = -xz * sn + yz * cs;
        const v = [Math.max(0, bb) / L2.T[0], Math.max(0, aa) / L2.T[1], Math.max(0, zz) / L2.T[2], Math.max(Math.abs(ba) / L2.S[0], Math.hypot(bz, az) / L2.S[2])];
        for (let i = 0; i < 4; i++) o[(8 + i) * N + c] = Math.max(o[(8 + i) * N + c]!, v[i]!);
        const w = Math.max(...v); o[12 * N + c] = Math.max(o[12 * N + c]!, w); o[13 * N + c] += w;
      }
      for (let c = 0; c < N; c++) {
        const n = cnt[c]!; o[c] = n * vol;
        if (!n) { o[7 * N + c] = 0; continue; }
        o[N + c] /= n; o[2 * N + c] /= n; o[13 * N + c] /= n;
        const m = Math.hypot(C2[c]!, S2[c]!); o[3 * N + c] = m ? C2[c]! / m : 0; o[4 * N + c] = m ? S2[c]! / m : 0; o[5 * N + c] = wsum[c] ? m / wsum[c]! : 0;
      }
      // Bead ends: where a bead does not continue the one before (a travel, a seam, a turn onto a new line), and its end.
      const b = rec.beads, bp = Float64Array.from(b.p, (v) => v * 1e3); // m -> mm
      for (let i = 0; i < b.n; i++) {
        const cont = i > 0 && Math.hypot(bp[6 * i]! - bp[6 * i - 3]!, bp[6 * i + 1]! - bp[6 * i - 2]!, bp[6 * i + 2]! - bp[6 * i - 1]!) < 1e-3;
        const next = i + 1 < b.n && Math.hypot(bp[6 * i + 6]! - bp[6 * i + 3]!, bp[6 * i + 7]! - bp[6 * i + 4]!, bp[6 * i + 8]! - bp[6 * i + 5]!) < 1e-3;
        const zc = (z: number) => z - 0.5e3 * b.height[i]!;
        if (!cont) { const c = cell(bp[6 * i]!, bp[6 * i + 1]!, zc(bp[6 * i + 2]!)); if (c >= 0) o[6 * N + c]!++; }
        if (!next) { const c = cell(bp[6 * i + 3]!, bp[6 * i + 4]!, zc(bp[6 * i + 5]!)); if (c >= 0) o[6 * N + c]!++; }
      }
      appendFileSync(`${dir}/${id}-beads.f32`, Buffer.from(o.buffer));
      out.push({ shape: L.shape, mass: rec.mass * 1e3, judged: r.mass, beads: b.n });
      if (e === 0) console.log(`${id} first: mass ${(rec.mass * 1e3).toFixed(2)} g (judged ${r.mass.toFixed(2)}), ${b.n} beads, element ${f.h.map((v) => v.toFixed(2)).join("x")} mm, occupancy of solid cells ${(() => { let s = 0, n = 0; for (let c = 0; c < N; c++) if (feats[(e * CF + 1) * N + c]) { s += o[c]!; n++; } return (s / n).toFixed(2); })()}`);
    }
    writeFileSync(`${dir}/${id}-beads.json`, JSON.stringify({ CB, rows: out })); g.destroy();
    console.log(`${id} ${((performance.now() - t0) / 1000).toFixed(0)}s ${out.length} shapes`);
  }
}, 24 * 3600_000);
