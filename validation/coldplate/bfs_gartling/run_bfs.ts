import { FlowSolver } from "../../../packages/physics/src/coldplate/flow";
import { Grid3, axisFaces, uniformFaces } from "../../../packages/physics/src/coldplate/grid";
// Gartling (1990): x 0..30, y -0.5..0.5, inlet u = 24 y (0.5 - y) on 0 <= y <= 0.5, Re 800 (nu = 1/800).
const [mx, my] = process.argv.slice(2).map(Number) as [number, number];
const grid = new Grid3(
  axisFaces([{ length: 15, n: Math.round(mx * 0.75), cluster: "start", beta: 1.2 }, { length: 15, n: Math.round(mx * 0.25), cluster: "start", beta: 1.5 }]),
  axisFaces([{ length: 0.5, n: my / 2, cluster: "both", beta: 1.2 }, { length: 0.5, n: my / 2, cluster: "both", beta: 1.2 }], -0.5),
  uniformFaces(0, 0.1, 1),
);
const s = new FlowSolver({ grid, fluid: new Uint8Array(grid.n).fill(1), rho: 1, mu: 1 / 800, boundaries: [
  { name: "inlet", side: "x-", kind: "inlet", rect: [0, 0.5, -1, 1], velocity: (_x, y) => 24 * y * (0.5 - y) },
  { name: "outlet", side: "x+", kind: "outlet", p: 0 },
  { name: "z-", side: "z-", kind: "symmetry" }, { name: "z+", side: "z+", kind: "symmetry" },
]});
const t0 = performance.now();
const r = s.solve({ tol: 1e-9, maxOuter: 20000 });
const u = s.vel[0]!, X = grid.nx + 1;
// Zero crossings of the near-wall u along x (linear interpolation between x faces).
const crossings = (j: number) => { const out: [number, string][] = []; for (let i = 1; i < grid.nx; i++) { const a = u[i + X * j]!, b = u[i + 1 + X * j]!; if ((a < 0) !== (b < 0)) out.push([grid.xf[i]! + (grid.xf[i + 1]! - grid.xf[i]!) * (a / (a - b)), a < 0 ? "reattach" : "separate"]); } return out; };
console.log(`BFS ${grid.nx}x${grid.ny}: outer ${r.outer} conv ${r.converged} ${((performance.now() - t0) / 1e3).toFixed(0)} s; lower ${JSON.stringify(crossings(0).map(([x, k]) => k + " " + x.toFixed(3)))} upper ${JSON.stringify(crossings(grid.ny - 1).map(([x, k]) => k + " " + x.toFixed(3)))}`);
