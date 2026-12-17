// Multigrid design study on a skived-plate conduction section (copper fins, water channels, k ratio
// 650, fin-aligned stretched grid). PCG iterations to ||r|| <= 1e-8 ||b|| for each coarse-operator
// and smoother choice, at fin thickness 1/2/4 cells, plus an all-copper baseline. Run:
//   npx vite-node scripts/coldplate-mg-study.ts
import { assembleConduction, relativeRhs } from "../src/coldplate/conduction.js";
import { skivedSection } from "../test/coldplate/fixtures.js";
import { buildMg, strengthSemi, type MgOptions } from "../src/stencil/mg.js";
import { pcg, sgsPreconditioner } from "../src/stencil/krylov.js";

const plate = (finCells: number, water: boolean, scale: number) => skivedSection({ finCells, water, scale });

const configs: [string, MgOptions | null][] = [
  ["series + line-x", { coarse: "series", smoother: "line-x" }],
  ["galerkin + line-x", { coarse: "galerkin", smoother: "line-x" }],
  ["series + semi + rbgs", { coarse: "series", smoother: "rbgs", semi: strengthSemi(0.25) }],
  ["galerkin + semi + rbgs", { coarse: "galerkin", smoother: "rbgs", semi: strengthSemi(0.25) }],
  ["series + semi.1 + rbgs", { coarse: "series", smoother: "rbgs", semi: strengthSemi(0.1) }],
  ["series + semi + line-x", { coarse: "series", smoother: "line-x", semi: strengthSemi(0.25) }],
];

const scale = Number(process.argv[2] ?? 1);
for (const [label, water, fin] of [["all copper", false, 2], ["fin 1 cell", true, 1], ["fin 2 cells", true, 2], ["fin 4 cells", true, 4]] as const) {
  const p = plate(fin, water, scale);
  const op = assembleConduction(p);
  const b = relativeRhs(op, 300);
  const row: string[] = [];
  for (const [name, o] of configs) {
    const x = new Float64Array(op.grid.n);
    const t0 = performance.now();
    const mg = o ? buildMg(op, o) : null;
    const res = pcg(op, b, x, { tol: 1e-8, maxIter: 5000, precond: mg ? mg.precond : sgsPreconditioner(op) });
    const ms = performance.now() - t0;
    row.push(`${name}: ${res.iterations}${res.converged ? "" : "!"} (${(ms / 1e3).toFixed(1)} s${mg ? `, ${mg.levels.length} lv` : ""})`);
  }
  console.log(`${label} [${op.grid.nx}x${op.grid.ny}x${op.grid.nz} = ${op.grid.n}]\n  ${row.join("\n  ")}`);
}
