// A sim cache (cinema/cache.ts) to OpenVDB: one .vdb per frame, a float grid per channel of every
// cell field (named by the channel's first word: temperature, smoke, burn, ...), for checking a
// frame in Houdini or Blender.
//
//   npm run vdb -- <cache dir> [--out=<dir>] [--frames=first-last] [--dense]
//
// Cell velocity (stride 3) becomes one vec3 grid, "vel". Smoke is also written as "density", the
// grid Blender's and Houdini's volume shaders read by default. Liquid particles (a "positions"
// field, as the water film caches) become grids on the cell grid: "density" (liquid fraction),
// "surface" (a level set of its 1/2 contour, 3 cells each side) and "vel" (the solver's grid
// velocity inside the liquid). Integer channels (labelled u32) and unlabelled ones are skipped.
//
// --dense also writes each exported field's floats as <frame>.<field>.f32 (for test/cinema/vdb-check.cpp).
import { mkdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { PARTICLES_PER_CELL } from "@stonelab/physics/liquid/scene";
import { cellVelocity, encodeBricks } from "../src/cinema/cache.js";
import { levelSet, particleDensity } from "../src/cinema/particles.js";
import { SimCacheReader } from "../src/cinema/cache-node.js";
import { encodeVdb, gridName, type VdbGrid } from "../src/cinema/vdb.js";

const argv = process.argv.slice(2).filter((a) => a !== "--");
const dir = argv.find((a) => !a.startsWith("--"));
if (!dir) throw new Error("usage: npm run vdb -- <cache dir> [--out=<dir>] [--frames=first-last]");
const opt = (k: string) => argv.find((a) => a.startsWith(`--${k}=`))?.split("=")[1];
const out = opt("out") ?? join(dir, "vdb");
const reader = new SimCacheReader(dir);
const { dims, dx, origin, fields } = reader.manifest;
if (dx === undefined) throw new Error(`${dir}: made before caches recorded their cell size; re-simulate (--cache)`);
const [first, last] = (opt("frames") ?? "0-999999999").split("-").map(Number) as [number, number];

// which channels become grids, and their (unique) names
const exported: { field: string; channel: number; name: string; vector?: boolean }[] = [];
for (const [field, info] of Object.entries(fields)) {
  if (info.layout !== "cell") continue;
  // cell velocity: one vec3 grid, "vel" (what Houdini and Blender read for motion blur)
  if (field === "velocity" && info.stride === 3) { exported.push({ field, channel: 0, name: "vel", vector: true }); continue; }
  info.channels.forEach((label, channel) => {
    if (label && !/u32/.test(label)) exported.push({ field, channel, name: gridName(label) });
  });
}
// names two channels share become field + whole label ("fuel_rho_b_kg_m_3", "fuel_rho_b_laid")
const label = (e: { field: string; channel: number }) => fields[e.field]!.channels[e.channel]!.toLowerCase().replace(/[^a-z0-9_]+/g, "_").replace(/_+$/, "");
const shared = new Set(exported.filter((e) => exported.filter((x) => x.name === e.name).length > 1).map((e) => e.name));
for (const e of exported) if (shared.has(e.name)) e.name = `${e.field}_${label(e)}`;
// (a copy, not a VDB instance: every reader takes a plain grid)
const smoke = exported.find((e) => e.name === "smoke");
if (smoke && !exported.some((e) => e.name === "density")) exported.push({ ...smoke, name: "density" });
console.log(`grids: ${exported.map((e) => `${e.name} (${e.field}[${e.vector ? "0-2" : e.channel}])`).join(", ")}`);

mkdirSync(out, { recursive: true });
for (const f of reader.manifest.frames) {
  if (f.index < first || f.index > last) continue;
  const frame = await reader.frame(f.index);
  const bricks = Object.fromEntries([...new Set(exported.map((e) => e.field))].map((k) => [k, encodeBricks(frame.data[k]!, dims, fields[k]!.stride)]));
  const grids: VdbGrid[] = exported.map((e) => ({
    name: e.name, bricks: bricks[e.field]!, stride: fields[e.field]!.stride, channels: e.vector ? [0, 1, 2] : [e.channel], dims, dx, origin,
    gridClass: e.name === "smoke" || e.name === "density" ? "fog volume" : "unknown",
  }));
  const liquid = fields.positions?.layout === "particles" ? liquidGrids(frame.data, frame.state) : [];
  grids.push(...liquid.map((l) => l.grid));
  const file = join(out, f.file.replace(/\.slc\.zst$/, ".vdb"));
  const bytes = encodeVdb(grids);
  writeFileSync(file, bytes);
  if (argv.includes("--dense")) {
    for (const k of Object.keys(bricks)) writeFileSync(file.replace(/\.vdb$/, `.${k}.f32`), frame.data[k]!);
    for (const l of liquid) writeFileSync(file.replace(/\.vdb$/, `.${l.grid.name}.f32`), l.values);
  }
  console.log(`${file}  ${(bytes.byteLength / 1e6).toFixed(1)} MB  sim ${frame.simTime.toFixed(2)} s`);
}

/** The liquid's grids from its particles (see the top). Live count: the narrow band's on the GPU
 * (nbCounts[0]), else the solver's numParticles. */
function liquidGrids(data: Record<string, Float32Array>, state: unknown): { grid: VdbGrid; values: Float32Array }[] {
  const counts = data.nbCounts ? new Uint32Array(data.nbCounts.buffer, data.nbCounts.byteOffset, 1)[0]! : undefined;
  const live = counts ?? (state as { numParticles?: number }).numParticles ?? fields.positions!.count!;
  const density = particleDensity({ positions: data.positions!, live, dims, dx, origin, perCell: PARTICLES_PER_CELL, interior: data.virtualCells });
  const grid = (name: string, values: Float32Array, stride: number, gridClass: VdbGrid["gridClass"], background: number, activeBelow?: number, at = { dims, origin }) => ({
    values,
    grid: {
      name, stride, channels: stride === 3 ? [0, 1, 2] : [0], dims: at.dims, dx, origin: at.origin, gridClass, activeBelow,
      bricks: encodeBricks(values, at.dims, stride, new Uint32Array(new Float32Array(stride).fill(background).buffer)),
    } as VdbGrid,
  });
  // The surface on a grid padded by its band outside the tank (air there), so it closes at the
  // walls and floor and stays a distance on both sides of them.
  const P = 3, [nx, ny, nz] = dims, padded = { dims: [nx + 2 * P, ny + 2 * P, nz + 2 * P] as const, origin: [origin[0] - P * dx, origin[1] - P * dx, origin[2] - P * dx] as const };
  const pd = new Float32Array(padded.dims[0] * padded.dims[1] * padded.dims[2]);
  for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) pd.set(density.subarray(nx * (j + ny * k), nx * (j + ny * k) + nx), P + padded.dims[0] * (j + P + padded.dims[1] * (k + P)));
  const out = [grid("density", density, 1, "fog volume", 0), grid("surface", levelSet(pd, padded.dims, dx, 0.5, P), 1, "level set", P * dx, P * dx, padded)];
  // (the water's face velocities: [new | pre-force]; the new ones come first)
  if (data.velocity && fields.velocity?.layout === "faces") {
    const vel = cellVelocity(data.velocity, dims);
    for (let c = 0; c < density.length; c++) if (density[c]! <= 0) vel.fill(0, 3 * c, 3 * c + 3);
    out.push(grid("vel", vel, 3, "unknown", 0));
  }
  return out;
}
