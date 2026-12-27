// Vortex shedding behind a cut-cell cylinder, Re_D 100, 2-D laminar (nz 1): mean drag, lift amplitude and
// Strouhal number with stair-stepped walls (whole cells) and cut-cell apertures, time-stepped (GPU BDF2).
// References (unconfined): Williamson (1996, Annu. Rev. Fluid Mech. 28:477) St 0.164; Park, Kwon & Choi
// (1998, KSME Int. J. 12:1200) Cd 1.33, Cl' amplitude 0.33, St 0.165; Henderson (1995, Phys. Fluids
// 7:2102) Cd 1.35. The domain is 30 D across (blockage 1/30: Cd ~+2-3%, St ~+1%).
// Internal consistency, both modes: the drag from the x-momentum balance over the domain boundaries
// (inlet, outlet; symmetry sides carry no flux or shear) minus the rate of change of the domain's
// x-momentum must equal the force from the discrete pressure on the body, sum_C p_C dA (A_in - A_out),
// plus the viscous drag. The pressure part is reported separately (Park et al.: Cd_p ~ 1.0 of 1.33).
// Usage: npx vite-node run_cylinder_shed.ts [D/h,...]   env: MODES (stair,apert), RE (100), T (end time,
//   D/U units, 150), DT (D/U units, 0.4 / (D/h)), SCHEME (momentum scheme, default the solver's).
import { requestComputeDevice } from "webgpu-compute-kit";
import { installNodeWebGpu, selectNvidiaGpu } from "webgpu-compute-kit/node-gpu";
import { cutCellApertures, cylinderMesh, voxelizeMesh } from "../../../packages/physics/src/coldplate/geometry";
import { Grid3, axisFaces, uniformFaces } from "../../../packages/physics/src/coldplate/grid";
import { FlowSolver } from "../../../packages/physics/src/coldplate/flow";
import { GpuSimplec } from "../../../packages/physics/src/coldplate/gpuSimplec";

await selectNvidiaGpu("auto", 2048);
await installNodeWebGpu();
const { device } = await requestComputeDevice({ raiseLimits: ["maxStorageBuffersPerShaderStage"] });
const nds = (process.argv[2] ?? "16").split(",").map(Number);
const modes = (process.env.MODES ?? "stair,apert").split(",");
const Re = Number(process.env.RE ?? 100), Tend = Number(process.env.T ?? 150);
const D = 1, U = 1, rho = 1, mu = (rho * U * D) / Re;
const scheme = process.env.SCHEME as "vanleer" | "linearUpwind" | "central" | undefined;

for (const nd of nds) for (const mode of modes) {
  const h = D / nd, dt = Number(process.env.DT ?? 0.4) / nd;
  // Uniform h over -1.5 < x < 8, |y| < 2; stretched to x -20 .. 30, |y| 15.
  const xs = axisFaces([
    { length: 18.5, n: Math.round(14 + 3 * Math.log2(nd)), cluster: "end", beta: 2.2 },
    { length: 9.5, n: Math.round(9.5 * nd) },
    { length: 22, n: Math.round(14 + 3 * Math.log2(nd)), cluster: "start", beta: 2.2 },
  ], -20);
  const ys = axisFaces([
    { length: 13, n: Math.round(12 + 3 * Math.log2(nd)), cluster: "end", beta: 2.2 },
    { length: 4, n: 4 * nd },
    { length: 13, n: Math.round(12 + 3 * Math.log2(nd)), cluster: "start", beta: 2.2 },
  ], -15);
  const grid = new Grid3(xs, ys, uniformFaces(0, h, 1));
  const mesh = cylinderMesh(2, -1, 1, 0.013 * h, 0.029 * h, D / 2, 2048);
  let fluid = Uint8Array.from(voxelizeMesh(grid, mesh, 1).inside, (v) => (v ? 0 : 1));
  const ap = mode === "apert" ? cutCellApertures(grid, () => true, [mesh], 1) : undefined;
  if (ap) fluid = ap.fluid;
  const flow = new FlowSolver({
    grid, fluid, rho, mu, apert: ap?.apert,
    boundaries: [
      { name: "in", side: "x-", kind: "inlet", velocity: U }, { name: "out", side: "x+", kind: "outlet", p: 0 },
      { name: "y-", side: "y-", kind: "symmetry" }, { name: "y+", side: "y+", kind: "symmetry" },
      { name: "z-", side: "z-", kind: "symmetry" }, { name: "z+", side: "z+", kind: "symmetry" },
    ],
  });
  const { nx, ny } = grid;
  // Start: the steady (symmetric) solution, then a transverse kick behind the cylinder.
  const gs = new GpuSimplec(device, flow, { dt, timeScheme: "bdf2", ...(scheme ? { scheme } : {}) });
  const v = flow.vel[1]!;
  for (let j = 0; j <= ny; j++) for (let i = 0; i < nx; i++) {
    const x = grid.xc[i]!, y = j === 0 ? grid.yc[0]! : grid.yc[j - 1]!;
    const open = j > 0 && j < ny && fluid[i + nx * (j - 1)] && fluid[i + nx * j] && (!ap || ap.apert[1][i + nx * j]! > 0);
    if (open && x > 0.6 && x < 3 && y > -1 && y < 1) v[i + nx * j] = 0.3 * U;
  }
  // Uniform u on the open x-faces only (closed faces are the wall's velocity, 0).
  for (let i = 0; i <= nx; i++) for (let j = 0; j < ny; j++) {
    const f = i + (nx + 1) * j;
    const open = (i === 0 || fluid[i - 1 + nx * j]) && (i === nx || fluid[i + nx * j]) && (!ap || ap.apert[0][f]! > 0);
    if (open) flow.vel[0]![f] = U;
  }
  gs.upload();

  // Open fraction of the x-face (1 open, 0 closed: whole-cell walls) and the pressure drag on the body.
  const ax = ap ? ap.apert[0] : null;
  const Ax = (f: number) => {
    const i = f % (nx + 1), j = Math.floor(f / (nx + 1));
    if (i === 0 || i === nx) return ax ? ax[f]! : 1;
    const both = fluid[i - 1 + nx * j] && fluid[i + nx * j];
    return ax ? (both ? ax[f]! : 0) : both ? 1 : 0;
  };
  const sample = () => {
    const u = flow.vel[0]!, p = flow.p;
    let F = 0, M = 0, Fp = 0;
    for (let j = 0; j < ny; j++) {
      const dy = grid.dy[j]!;
      const f0 = (nx + 1) * j, f1 = nx + (nx + 1) * j;
      F += (p[grid.idx(0, j, 0)]! + rho * u[f0]! ** 2) * dy * Ax(f0) - rho * u[f1]! ** 2 * dy * Ax(f1);
      for (let i = 0; i < nx; i++) {
        const c = grid.idx(i, j, 0);
        if (!fluid[c]) continue;
        const aL = Ax(i + (nx + 1) * j), aR = Ax(i + 1 + (nx + 1) * j);
        Fp += p[c]! * dy * (aL - aR); // force on the body: the open-area step inside cell c is wall
        M += rho * 0.5 * (aL * u[i + (nx + 1) * j]! + aR * u[i + 1 + (nx + 1) * j]!) * grid.dx[i]! * dy;
      }
    }
    // Transverse probe 2 D behind the cylinder on the axis.
    let ip = 0; while (grid.xc[ip]! < 2.5) ip++;
    let jp = 0; while (grid.yc[jp]! < 0) jp++; // v-face at y ~ 0
    return { F, Fp, M, vp: flow.vel[1]![ip + nx * jp]! };
  };

  const t0 = performance.now();
  const steps = Math.round(Tend / dt), every = Math.max(1, Math.round(0.05 / dt));
  const hist: { t: number; F: number; Fp: number; M: number; vp: number }[] = [];
  let outerSum = 0, maxOuterHit = 0;
  for (let s = 1; s <= steps; s++) {
    const r = await gs.step({ tol: 1e-5, maxOuter: 40 });
    outerSum += r.outer; if (r.outer >= 40) maxOuterHit++;
    if (s % every === 0) { await gs.download(); hist.push({ t: s * dt, ...sample() }); }
    if (!Number.isFinite(hist.at(-1)?.F ?? 0)) { console.log("NaN"); break; }
  }
  // Statistics over the last 40% of the run.
  const win = hist.filter((x) => x.t >= 0.6 * Tend);
  const q = 0.5 * rho * U * U * D;
  const T = win.at(-1)!.t - win[0]!.t;
  const mean = (k: "F" | "Fp") => win.reduce((s, x) => s + x[k], 0) / win.length;
  const dM = (win.at(-1)!.M - win[0]!.M) / T;
  const Cd = (mean("F") - dM) / q, Cdp = mean("Fp") / q;
  // Strouhal from upward zero crossings of the probe's v.
  const ups: number[] = [];
  for (let k = 1; k < win.length; k++) {
    const a = win[k - 1]!, b = win[k]!;
    if (a.vp < 0 && b.vp >= 0) ups.push(a.t + ((b.t - a.t) * -a.vp) / (b.vp - a.vp));
  }
  const St = ups.length > 1 ? ((ups.length - 1) / (ups.at(-1)! - ups[0]!)) * (D / U) : NaN;
  const vAmp = Math.max(...win.map((x) => Math.abs(x.vp)));
  const Fs = win.map((x) => x.F);
  console.log(`Re ${Re} D/h ${nd} ${mode.padEnd(5)} ${scheme ?? "default"}: Cd ${Cd.toFixed(4)} (pressure ${Cdp.toFixed(4)}, viscous ${(Cd - Cdp).toFixed(4)}), drag swing ${((Math.max(...Fs) - Math.min(...Fs)) / q).toFixed(3)}, St ${St.toFixed(4)} (${ups.length} cycles), probe |v| ${vAmp.toFixed(3)}; dM/dt ${(dM / q).toExponential(1)}; ${grid.n} cells, dt ${dt.toFixed(4)}, ${steps} steps, mean outer ${(outerSum / steps).toFixed(1)} (${maxOuterHit} at cap), ${((performance.now() - t0) / 1e3).toFixed(0)} s`);
}
process.exit(0);
