// GPU time per solver stage and per render pass (timestamp queries, one pass per stage):
//   npm run profile -- [--res=96] [--scene=campfire] [--warmup=3] [--dense] [--size=1280x800] [--scale=0.75]
import { HdrPost } from "@stonelab/render/post/post";
import { groupByLabel, TimestampProfiler } from "webgpu-compute-kit";
import { applyScene, cameraFor, createFire, FireDirector } from "../src/setup.js";
import { SCENES, type Scene, type SceneKey } from "../src/scenes.js";
import { nodeDevice, parseArgs } from "./common.js";

const args = parseArgs();
const res = Number(args.res ?? 96);
const [W, H] = (typeof args.size === "string" ? args.size : "1280x800").split("x").map(Number) as [number, number];
const scale = Number(args.scale ?? 0.75);
const detail = args.detail !== undefined ? Number(args.detail) : undefined;
const device = await nodeDevice();
const { solver, renderer } = await createFire(device, res, (SCENES[(typeof args.scene === "string" ? args.scene : "campfire") as SceneKey] as Scene).domain, { ...(args.tol ? { pressureTolerance: Number(args.tol) } : {}), ...(args.dense !== undefined ? { sparse: false } : {}) });
const director = new FireDirector();
director.load(solver, applyScene(renderer, (typeof args.scene === "string" ? args.scene : "campfire") as SceneKey));
if (detail !== undefined) renderer.look.detail = detail;
const camera = cameraFor(solver.grid.size);
const w = Math.round(W * scale), h = Math.round(H * scale);
const post = new HdrPost(device, "rgba8unorm");
post.resize(w, h);
const out = device.createTexture({ size: [W, H], format: "rgba8unorm", usage: GPUTextureUsage.RENDER_ATTACHMENT });
for (let i = 0; i < Number(args.warmup ?? 3) * 60; i++) {
  const enc = device.createCommandEncoder();
  director.update(solver, 1 / 60);
  solver.step(enc, 1 / 60);
  const stats = i % 30 === 0 && solver.encodeStats(enc);
  device.queue.submit([enc.finish()]);
  if (stats) await solver.readStats();
}
console.log(`pressure: ${solver.lastIterations} iterations to converge, ${solver.pressure.maxIterations} encoded; ${solver.sparse ? `${(100 * solver.activeFraction).toFixed(1)}% of blocks active` : "dense"}`);
if (args.slack !== undefined) solver.pressure.maxIterations = Math.ceil(solver.lastIterations) + Number(args.slack);
await device.queue.onSubmittedWorkDone();
const frames = 20;
const all = [];
for (let f = 0; f < frames; f++) {
  const prof = new TimestampProfiler(device, 64);
  const enc = device.createCommandEncoder();
  solver.step(enc, 1 / 60, prof);
  prof.resolve(enc);
  device.queue.submit([enc.finish()]);
  all.push(...(await prof.readResults()));
  prof.destroy();
}
// render: whole render as one timed span (compute prep + march + post)
const t0 = performance.now();
for (let f = 0; f < frames; f++) {
  const enc = device.createCommandEncoder();
  renderer.encode(enc, post.hdrView, w, h, camera.viewProj(W / H), camera.eye, solver.time);
  post.encode(enc, out.createView(), { exposure: 1, bloom: 0.05, autoExposure: true, temporal: 0.75 });
  device.queue.submit([enc.finish()]);
  await device.queue.onSubmittedWorkDone();
}
const renderMs = (performance.now() - t0) / frames;
// the render's passes, each timed
const rall = [];
for (let f = 0; f < frames; f++) {
  const prof = new TimestampProfiler(device, 64);
  const enc = device.createCommandEncoder();
  renderer.encode(enc, post.hdrView, w, h, camera.viewProj(W / H), camera.eye, solver.time, prof);
  prof.resolve(enc);
  device.queue.submit([enc.finish()]);
  rall.push(...(await prof.readResults()));
  prof.destroy();
}
const rows = groupByLabel(all);
const total = rows.reduce((s, r) => s + r.totalMicroseconds, 0) / frames;
console.log(`${solver.grid.dims.join("x")} (${(solver.grid.cells / 1e6).toFixed(2)}M cells), GPU time per step:`);
for (const r of rows) console.log(`  ${r.label.padEnd(12)} ${(r.totalMicroseconds / frames / 1000).toFixed(3)} ms  ${((100 * r.totalMicroseconds) / frames / total).toFixed(0)}%`);
console.log(`  ${"total".padEnd(12)} ${(total / 1000).toFixed(3)} ms`);
console.log(`render ${w}x${h} (wall, incl. sync): ${renderMs.toFixed(2)} ms; GPU time per pass:`);
const rrows = groupByLabel(rall);
for (const r of rrows) console.log(`  ${r.label.padEnd(24)} ${(r.totalMicroseconds / frames / 1000).toFixed(3)} ms`);
process.exit(0);
