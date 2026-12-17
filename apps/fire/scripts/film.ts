// Renders a fire film to MP4 in Node (Dawn): a scene, a shot list in @stonelab/render/cinema's
// timeline format (the cinema script format: shots, camera keys in degrees, keyframed params), stepped exactly
// to every frame's time and drawn at a size no GPU holds live.
//
//   npm run film -- films/campfire.json [--out=campfire.mp4] [--size=1920x1080] [--supersample=2]
//                   [--render=pathtrace --spp=64]
//                   [--fps=30] [--res=<cells across>] [--crf=18] [--webm] [--webm-crf=24] [--max-mbps=N] [--gpu=auto] [--frames=N]
//
// Film file: { scene, res?, preroll?, look?, params?, view?, timeline: { fade?, defaults?, shots } }.
// Camera targets are world metres (the domain runs from 0 to its size on each axis). A film without
// camera keys films from the app's opening view; `view` adjusts it: { orbit: degrees per film
// second, zoom: distance multiple, lift: metres added to the target's height }.
// Timeline params read here, each keyframable per shot:
//   simSpeed  simulated seconds per film second (default 1; 0.25 is quarter-speed slow motion)
//   exposure, bloom, temporal, vignette, grain   HdrPost settings (temporal: drop it on fast moves)
//
// Caches: --cache=<dir> writes a render cache (@stonelab/render/cinema render-cache.ts): just what the
// path tracer reads, fp16, in the bricks where something is visible, written in the background while
// the sim runs on. --full-cache=<dir> writes a sim cache (cache.ts): every field the renderers read,
// lossless, for march replays and OpenVDB export (npm run vdb). --from-cache=<dir> renders from either
// without simulating (a render cache only path-traced), so the look, camera and post can change and
// the shot re-render. A cache replays only for the scene, res, params and preroll it was made with,
// and frame times that match (a changed simSpeed needs a new cache).
import { readFileSync, writeFileSync } from "node:fs";
import { encodePng } from "@stonelab/render/fire/png";
import { basename } from "node:path";
import { HdrPost } from "@stonelab/render/post/post";
import { FireRenderer } from "@stonelab/render/fire/renderer";
import { FirePathTracer, FEATURE_CHANNELS, featureImage, type PathTraceSettings } from "@stonelab/render/pathtrace/fire";
import { FireDenoiser, type DenoiseFrame, type DenoiseWeights } from "@stonelab/render/pathtrace/denoise";
import { DENOISE_WEIGHTS } from "@stonelab/render/pathtrace/denoise-weights";
import { cellVelocity, fieldInfo, homeOrbit, orbitOf, readFields, renderFilm, Timeline, writeFields, type HomeView, type TimelineSpec } from "@stonelab/render/cinema";
import { BrickGas, RenderCapture, RenderRestore } from "@stonelab/render/cinema";
import { cacheKind, FfmpegSink, RenderCacheReader, RenderCacheWriter, SimCacheReader, SimCacheWriter, TextureReader } from "@stonelab/render/cinema/node";
import type { Field } from "@stonelab/physics/stack/sim";
import { applyScene, cameraFor, createFire, FireDirector } from "../src/setup.js";
import { dustEmitter, isSceneKey, SCENES, type Scene } from "../src/scenes.js";
import { DEBRIS_VERSION, gatherImpacts, impactDust } from "@stonelab/render/geometry";
import { nodeDevice, parseArgs } from "./common.js";

interface FilmFile {
  scene: string;
  /** Cells across the domain's width (the app's ?res=). */
  res?: number;
  /** Simulated seconds before the first frame. */
  preroll?: number;
  look?: Record<string, number | string>;
  params?: Record<string, number>;
  view?: HomeView;
  /** "pathtrace": render frames with the path tracer (pathtrace/fire.ts) instead of the march. */
  render?: "march" | "pathtrace";
  /** Path tracer settings (PathTraceSettings) and samples per pixel. */
  pathtrace?: Partial<PathTraceSettings> & { samples?: number };
  timeline: TimelineSpec;
}

const args = parseArgs();
const path = process.argv.slice(2).find((a) => !a.startsWith("--"));
if (!path) throw new Error("usage: npm run film -- <film.json> [--out=...] [--size=WxH]");
const film = JSON.parse(readFileSync(path, "utf8")) as FilmFile;
if (!isSceneKey(film.scene)) throw new Error(`unknown scene ${film.scene}`);
const num = (key: string, fallback: number) => (typeof args[key] === "string" ? Number(args[key]) : fallback);
const [width, height] = (typeof args.size === "string" ? args.size : "1920x1080").split("x").map(Number) as [number, number];
const supersample = num("supersample", 2);
const fps = num("fps", 30);
const res = num("res", film.res ?? 96);
const out = typeof args.out === "string" ? args.out : basename(path).replace(/\.json$/, "") + ".mp4";
const [W, H] = [width * supersample, height * supersample];
const aspect = width / height;

// A blast's debris is flown again on every replay, but the dust its knocks raised is in the cached gas: a cache
// replays only for the blast it was made with and the debris code that flew it (DEBRIS_VERSION), else the dust
// would rise where no brick lands. (Films without a blast keep their old meta, so their caches still replay.)
const blast = film.pathtrace?.building?.blast;
const cacheMeta = { app: "fire", scene: film.scene, res, preroll: film.preroll ?? 0, params: film.params ?? {}, ...(blast ? { blast, debris: DEBRIS_VERSION } : {}) };
const fromDir = typeof args["from-cache"] === "string" ? args["from-cache"] : null;
const fromRender = !!fromDir && cacheKind(fromDir) === "render";
const cacheIn = fromDir && !fromRender ? new SimCacheReader(fromDir) : null;
const renderIn = fromDir && fromRender ? new RenderCacheReader(fromDir) : null;
// (checked before the GPU is touched, so a stale cache fails in seconds)
const inMeta = (cacheIn?.manifest.meta ?? renderIn?.manifest.meta) as Record<string, unknown> | undefined;
if (fromDir && JSON.stringify(inMeta) !== JSON.stringify(cacheMeta)) {
  const keys = [...new Set([...Object.keys(inMeta ?? {}), ...Object.keys(cacheMeta)])];
  const differ = keys.filter((k) => JSON.stringify(inMeta?.[k]) !== JSON.stringify((cacheMeta as Record<string, unknown>)[k]));
  throw new Error(`${fromDir} was made for a different film (${differ.join(", ")} differ): re-simulate it (--cache). It has ${JSON.stringify(inMeta)}, this film needs ${JSON.stringify(cacheMeta)}`);
}

const timeline = new Timeline(film.timeline);
const device = await nodeDevice();
const { sim, solver, renderer } = await createFire(device, res, (SCENES[film.scene] as Scene).domain);
const errors = await FireRenderer.checkShaders(device, solver.grid);
if (errors.length) throw new Error(errors.join("\n"));
const scene = applyScene(renderer, film.scene);
Object.assign(renderer.look, film.look ?? {});
Object.assign(solver.params, film.params ?? {});
const pathTraced = (typeof args.render === "string" ? args.render : film.render) === "pathtrace";
const tracer = pathTraced ? new FirePathTracer(device, renderer) : null;
if (tracer) {
  const errs = await FirePathTracer.checkShader(device);
  if (errs.length) throw new Error(errs.join("\n"));
  const { samples: _s, ...settings } = film.pathtrace ?? {};
  Object.assign(tracer.settings, settings);
}
const samples = num("spp", film.pathtrace?.samples ?? 64);
// --features=4,16 (stills only): denoiser training pairs. Each still is also kept as <out>-f<N>-<spp>spp.npy
// (float16, height x width x FEATURE_CHANNELS: radiance, emission, albedo, opacity, normal, depth, velocity,
// spread), the --spp render as the reference and one fresh render per listed sample count as the noisy inputs
const featureSpp = typeof args.features === "string" ? args.features.split(",").map(Number) : [];
if (tracer && featureSpp.length) tracer.features = true;
const writeNpy = (file: string, h: number, w: number, data: Float32Array) => {
  const C = data.length / (h * w);
  let header = `{'descr': '<f2', 'fortran_order': False, 'shape': (${h}, ${w}, ${C}), }`;
  header = header.padEnd(Math.ceil((header.length + 11) / 64) * 64 - 11) + "\n";
  const pre = new Uint8Array(10 + header.length);
  pre.set([0x93, 0x4e, 0x55, 0x4d, 0x50, 0x59, 1, 0, header.length & 255, header.length >> 8]);
  pre.set(new TextEncoder().encode(header), 10);
  // (float16 by hand: Float16Array is not in this TypeScript's lib)
  const body = new Uint16Array(data.length), f32 = new Float32Array(1), u32 = new Uint32Array(f32.buffer);
  for (let i = 0; i < data.length; i++) {
    f32[0] = Math.min(Math.max(data[i]!, -65000), 65000);
    const x = u32[0]!, sign = (x >>> 16) & 0x8000, e = ((x >>> 23) & 255) - 112, m = x & 0x7fffff;
    body[i] = e <= 0 ? (e < -10 ? sign : sign | ((m | 0x800000) >>> (14 - e))) : sign | (e << 10) | (m >>> 13);
  }
  writeFileSync(file, Buffer.concat([pre, new Uint8Array(body.buffer)]));
};
const director = new FireDirector();
director.load(solver, scene);
const camera = cameraFor(solver.grid.size);
const home = { target: [...camera.target] as [number, number, number], yaw: camera.yaw, pitch: camera.pitch, distance: camera.distance };
const keyed = timeline.shots.some((s) => s.camera?.length);
const post = new HdrPost(device, "rgba8unorm");
post.resize(W, H);
const target = device.createTexture({ size: [W, H], format: "rgba8unorm", usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
const reader = new TextureReader(device, W, H);
// --stills=20,50,80 or 0-74: just those frames, as PNGs next to --out (look development from a cache)
// (ranges too: --stills=0-74 renders a span, for splitting a shot across GPUs)
const stills = typeof args.stills === "string"
  ? new Set(args.stills.split(",").flatMap((r) => { const [a, b] = r.split("-").map(Number); return b === undefined ? [a!] : Array.from({ length: b - a! + 1 }, (_, i) => a! + i); }))
  : null;
const sink = stills ? null : new FfmpegSink({ out, width, height, inputWidth: W, inputHeight: H, fps, crf: num("crf", 18), webm: !!args.webm, webmCrf: num("webm-crf", 24), maxMbps: args["max-mbps"] ? num("max-mbps", 0) : undefined });

// Everything FireRenderer reads from the simulation (renderer.ts, fuel-render.ts, sparks and spray
// draws); a replay missing one renders wrongly, so writeFields throws on any it lacks.
const b = solver.buffers, cells = solver.grid.cells;
const cacheFields: Record<string, Field> = {
  gas: sim.fields.gas!, reaction: sim.fields.reaction!, ground: sim.fields.ground!, sparks: sim.fields.sparks!, spray: sim.fields.spray!,
  flags: { buffer: b.flags, layout: "cell", stride: 1, channels: ["solver flags (u32 bits)"], count: cells },
  fuel: { buffer: b.fuel, layout: "cell", stride: 4, channels: ["rho_b kg/m^3", "T K", "water kg/m^3", "rho_b laid"], count: cells },
  fuelX: { buffer: b.fuelX, layout: "cell", stride: 4, channels: ["core T K", "kind", "hottest T K", "mixture diameter"], count: cells },
  core: { buffer: b.core, layout: "column", stride: 4, channels: ["core T K", "runoff", "pile height m", "fuel kind"] },
  floor: { buffer: b.floor, layout: "column", stride: 1, channels: ["terrain height m"] },
  surface: { buffer: sim.surface.buffer, layout: "column", stride: 4, channels: ["world surface map (raw)"] },
};
// plus the gas velocity at cell centres, for motion blur (not read back: no renderer draws with it)
const velocityInfo = { velocity: { layout: "cell" as const, stride: 3, channels: ["vx m/s", "vy m/s", "vz m/s"], count: cells } };
const cacheOut = typeof args["full-cache"] === "string" ? new SimCacheWriter(args["full-cache"], sim.domain, { ...fieldInfo(cacheFields), ...velocityInfo }, cacheMeta) : null;
const renderOut = typeof args.cache === "string" ? new RenderCacheWriter(args.cache, sim.domain, cacheMeta) : null;
const capture = renderOut ? new RenderCapture(device, solver.grid.dims, renderer.pathTraceInputs().vol, sim.fields.velocity!.buffer, renderOut["manifest"].thresholds) : null;
if (fromDir && (renderOut || cacheOut)) throw new Error("--from-cache replays a cache; --cache and --full-cache write one while simulating: not both");
if (renderIn && !tracer) throw new Error(`${fromDir} is a render cache: it replays path-traced (--render=pathtrace); march replays need a --full-cache`);
const restore = renderIn && tracer ? new RenderRestore(device, solver.grid.dims, renderer.pathTraceInputs().vol, tracer.velocityTexture()) : null;
if (restore) renderer.externalVolume = true;
interface CachedState { time: number; simTime: number; params: typeof solver.params; obstacle: typeof solver.obstacle }

const MAX_DT = 1 / 60;
let simTime = 0;
let lastFrameSim = 0;
const step = (seconds: number) => {
  if (fromDir) return;
  const n = Math.max(1, Math.ceil(seconds / MAX_DT - 1e-9));
  const dt = seconds / n;
  for (let i = 0; i < n; i++) {
    const enc = device.createCommandEncoder();
    director.update(solver, dt);
    sim.step(enc, dt);
    device.queue.submit([enc.finish()]);
    simTime += dt;
  }
};
console.log(`${scene.label} at ${res}: ${solver.grid.dims.join("x")} cells; ${timeline.duration.toFixed(1)} s film at ${fps} fps, ${width}x${height} (drawn at ${W}x${H}) -> ${out}`);

// --denoise: the trained denoiser (pathtrace/denoise.ts) on path-traced frames, from their features and
// both neighbours' (each frame is finished once the next is traced; consecutive frames only)
// (--denoise=<weights.ts> tries other trained weights)
const denoiseWeights = typeof args.denoise === "string" ? ((await import(args.denoise)) as { DENOISE_WEIGHTS: DenoiseWeights }).DENOISE_WEIGHTS : DENOISE_WEIGHTS;
const denoiser = tracer && args.denoise ? new FireDenoiser(device, denoiseWeights, W, H) : null;
if (denoiser && featureSpp.length) throw new Error("--denoise and --features: one or the other");
if (denoiser) tracer!.features = true;
const ring = denoiser ? [0, 1, 2].map(() => device.createBuffer({ size: W * H * FEATURE_CHANNELS.length * 4, usage: GPUBufferUsage.STORAGE, label: "denoise frame" })) : [];
type Traced = DenoiseFrame & { index: number; p: (name: string, d: number) => number };
let pending: Traced | null = null;
let older: Traced | null = null;
let traced = 0;
async function finishDenoised(f: Traced, prev: Traced | null, next: Traced | null): Promise<void> {
  const enc = device.createCommandEncoder();
  denoiser!.encode(enc, post.hdrView, f, prev && prev.index === f.index - 1 ? prev : null, next && next.index === f.index + 1 ? next : null, samples);
  device.queue.submit([enc.finish()]);
  await finish(f.index, f.p, f.simTime);
}

// Post (exposure, bloom, grain...) on post.hdrView, then the frame out: a still or the film's next frame.
// `fs`: the frame's simulated time. (With --denoise a frame is finished one frame late.)
async function finish(index: number, p: (name: string, d: number) => number, fs: number): Promise<void> {
  const enc = device.createCommandEncoder();
  post.encode(enc, target.createView(), {
    exposure: p("exposure", 1),
    autoExposure: p("autoExposure", 1) > 0.5,
    // the meter adapts at the simulation's pace, not the film's
    dt: Math.max(fs - lastFrameSim, 1 / fps),
    temporal: p("temporal", 0.5),
    bloom: p("bloom", 0.04),
    bloomRadius: 1,
    vignette: p("vignette", 0.25),
    grain: p("grain", 0.3),
  });
  device.queue.submit([enc.finish()]);
  lastFrameSim = fs;
  if (stills) {
    // (the exposure meter adapts over frames: settle it on this one before keeping it)
    for (let k = 0; k < 6; k++) {
      const e2 = device.createCommandEncoder();
      post.encode(e2, target.createView(), { exposure: p("exposure", 1), autoExposure: p("autoExposure", 1) > 0.5, dt: 1, temporal: 0, bloom: p("bloom", 0.04), bloomRadius: 1, vignette: p("vignette", 0.25), grain: p("grain", 0.3) });
      device.queue.submit([e2.finish()]);
    }
    const file = out.replace(/\.mp4$/, "") + `-f${index}.png`;
    writeFileSync(file, new Uint8Array(await (await encodePng(await reader.read(target), W, H)).arrayBuffer()));
    console.log(`wrote ${file}`);
    if (tracer && featureSpp.length) {
      const base = out.replace(/\.mp4$/, "") + `-f${index}`;
      writeNpy(`${base}-${samples}spp.npy`, H, W, featureImage(await tracer.readFeatures()));
      for (const [j, n] of featureSpp.entries()) {
        await tracer.render(post.hdrView, W, H, camera.viewProj(aspect), camera.eye, simTime, n, index + 100000 * (j + 1), p("simSpeed", 1) / fps);
        writeNpy(`${base}-${n}spp.npy`, H, W, featureImage(await tracer.readFeatures()));
      }
      // the camera, for reprojection between frames
      writeFileSync(`${base}.json`, JSON.stringify({ channels: FEATURE_CHANNELS, width: W, height: H, viewProj: Array.from(camera.viewProj(aspect)), eye: [...camera.eye], simTime, index, reference: samples, noisy: featureSpp }));
      console.log(`wrote ${base}-*spp.npy`);
    }
    return;
  }
  await sink!.add(await reader.read(target));
}

// A blast's debris (pathtrace/mesh.ts BuildingSet) flies through the gas: each frame's, from its render cache
// (replayed or being written), interpolated between this frame and the last; fed before the frame is drawn.
// A live run without a render cache flies it through still air.
let gasPrev: { t: number; g: BrickGas } | null = null;
const gasTmp = new Float64Array(4);
function flyDebris(simT: number, frame: { ids: Uint32Array; vol: Uint8Array; vel: Uint8Array }, ambient: number): void {
  if (!tracer?.building()?.debris) return;
  const g = new BrickGas(frame, solver.grid.dims, solver.grid.dx, tracer.settings.origin, ambient);
  const a = gasPrev;
  tracer.advanceDebris(simT, (t, x, y, z, o) => {
    g.sample(x, y, z, o);
    if (!a || simT - a.t <= 1e-9) return;
    const s = (t - a.t) / (simT - a.t);
    if (s >= 1) return;
    a.g.sample(x, y, z, gasTmp);
    for (let c = 0; c < 4; c++) o[c] = gasTmp[c]! + (o[c]! - gasTmp[c]!) * Math.max(0, s);
  });
  gasPrev = { t: simT, g };
}

// Masonry's hard knocks (debris.ts impacts) raise dust in the live gas, a frame after they land (a replay has it
// in its cache already; there they are only drained).
const dustLog = { frames: 0, hits: 0, puffs: 0 };
function feedDust(): void {
  const bs = tracer?.building();
  if (!bs) return;
  const hits = bs.takeImpacts();
  if (fromDir || !hits.length) return;
  const o = tracer!.settings.origin;
  const puffs = gatherImpacts(hits);
  dustLog.hits += hits.length; dustLog.puffs += puffs.length;
  if (++dustLog.frames % 30 === 0) { console.log(`masonry knocks: ${dustLog.hits} raising ${dustLog.puffs} dust puffs over the last 30 frames`); dustLog.hits = dustLog.puffs = 0; }
  for (const h of puffs) {
    const d = impactDust([h.at[0] - o[0], h.at[1] - o[1], h.at[2] - o[2]], h.dv, h.mass, 0);
    director.add(dustEmitter(d, [0, 0]), d.life);
  }
}

const maxFrames = num("frames", Infinity);
const stop = new AbortController();
await renderFilm({
  timeline,
  fps,
  preroll: film.preroll ?? 0,
  signal: stop.signal,
  advance: async (seconds) => {
    step(seconds);
    await device.queue.onSubmittedWorkDone();
  },
  frame: async ({ index, t, simTime: filmSim, camera: c }) => {
    if (stills && !stills.has(index)) {
      // (the debris still flies through the frames left out)
      if (renderIn && tracer?.building()?.debris) {
        const cached = await renderIn.frame(index);
        tracer.settings.origin = [...(film.pathtrace?.origin ?? [0, 0, 0])] as [number, number, number];
        flyDebris(cached.simTime, cached, (cached.state as CachedState).params.ambient);
      } else if (!fromDir && tracer?.building()?.debris) {
        // a live run: fly it through still air here too, so its knocks raise dust when they happen, not all at
        // the next frame drawn (as in the film; training pairs are live --stills runs)
        tracer.building()!.advance(simTime);
        feedDust();
      }
      if (index + 1 >= Math.min(maxFrames, Math.max(...stills) + 1)) stop.abort();
      return;
    }
    if (cacheIn) {
      const cached = await cacheIn.frame(index);
      if (Math.abs(cached.simTime - filmSim) > 1e-6) throw new Error(`cached frame ${index} is at sim ${cached.simTime} s, this film needs ${filmSim} s: re-simulate (--cache)`);
      writeFields(device, cacheFields, cached.data);
      tracer?.setVelocity((cached.data.velocity as Float32Array | undefined) ?? null);
      // a moving window's frame carries its own placement (cache v2); otherwise the film's own (default: world origin)
      const placed = (cached as { origin?: [number, number, number] }).origin;
      if (tracer) tracer.settings.origin = [...(placed ?? film.pathtrace?.origin ?? [0, 0, 0])] as [number, number, number];
      const st = cached.state as CachedState;
      Object.assign(solver.params, structuredClone(st.params));
      solver.obstacle = st.obstacle;
      solver.time = st.time;
      simTime = st.simTime;
    } else if (renderIn) {
      const cached = await renderIn.frame(index);
      if (Math.abs(cached.simTime - filmSim) > 1e-6) throw new Error(`cached frame ${index} is at sim ${cached.simTime} s, this film needs ${filmSim} s: re-simulate (--cache)`);
      const st = cached.state as CachedState;
      Object.assign(solver.params, structuredClone(st.params));
      solver.obstacle = st.obstacle;
      solver.time = st.time;
      simTime = st.simTime;
      restore!.write(cached, solver.params.ambient);
      tracer!.settings.origin = [...(film.pathtrace?.origin ?? [0, 0, 0])] as [number, number, number];
      flyDebris(cached.simTime, cached, solver.params.ambient);
    }
    if (renderOut) {
      const state: CachedState = { time: solver.time, simTime, params: solver.params, obstacle: solver.obstacle };
      const enc = device.createCommandEncoder();
      renderer.encodePack(enc);
      device.queue.submit([enc.finish()]);
      const kept = await capture!.capture(solver.params.ambient);
      flyDebris(simTime, kept, solver.params.ambient);
      await renderOut.add({ index, t, simTime: filmSim, state: structuredClone(state), ...kept });
    }
    if (cacheOut) {
      const state: CachedState = { time: solver.time, simTime, params: solver.params, obstacle: solver.obstacle };
      const { faces, ...data } = await readFields(device, { ...cacheFields, faces: sim.fields.velocity! });
      await cacheOut.add({ index, t, simTime: filmSim, state, data: { ...data, velocity: cellVelocity(faces!, solver.grid.dims) } });
    }
    // (training pairs from a live sim: the gas velocity for motion blur, as a cache replay would have it)
    if (tracer && featureSpp.length && !fromDir) {
      const { faces } = await readFields(device, { faces: sim.fields.velocity! });
      tracer.setVelocity(cellVelocity(faces!, solver.grid.dims));
    }
    feedDust();
    Object.assign(camera, keyed ? orbitOf(c) : homeOrbit(home, t, film.view));
    const p = (name: string, d: number) => timeline.param(name, t, d);
    // (lens: aperture and focus are keyframable per shot)
    if (tracer) {
      tracer.settings.aperture = p("aperture", film.pathtrace?.aperture ?? 0);
      tracer.settings.focus = p("focus", film.pathtrace?.focus ?? 4);
      // (the shutter spans a share of the simulated time to the next frame: slow motion blurs less)
      const t0 = performance.now();
      await tracer.render(post.hdrView, W, H, camera.viewProj(aspect), camera.eye, simTime, samples, index, p("simSpeed", 1) / fps);
      await device.queue.onSubmittedWorkDone();
      if (stills) console.log(`frame ${index}: path traced ${samples} spp at ${W}x${H} in ${((performance.now() - t0) / 1000).toFixed(1)} s`);
    }
    if (!tracer) {
      const enc = device.createCommandEncoder();
      renderer.encode(enc, post.hdrView, W, H, camera.viewProj(aspect), camera.eye, simTime);
      device.queue.submit([enc.finish()]);
    }
    if (denoiser) {
      // keep this frame's features; the previous frame now has both its neighbours: denoise and finish it
      // (by turn, not by index: stills skip frames, and 76 and 100 would share a slot)
      const slot = ring[traced++ % 3]!;
      const enc = device.createCommandEncoder();
      tracer!.encodeFeatures(enc, slot);
      device.queue.submit([enc.finish()]);
      const here: DenoiseFrame & { index: number; p: typeof p } = { features: slot, viewProj: Array.from(camera.viewProj(aspect)), eye: [...camera.eye], simTime, index, p };
      if (pending) await finishDenoised(pending, older, here);
      older = pending;
      pending = here;
    } else await finish(index, p, simTime);
    if (index + 1 >= maxFrames || (stills && index >= Math.max(...stills))) stop.abort();
  },
  onProgress: ({ frame, frames, elapsed }) => {
    if (frame === 0) console.log(`preroll ${simTime.toFixed(1)} s  ${elapsed.toFixed(0)} s elapsed`);
    else if (frame === 1 || frame % fps === 0 || frame === frames) console.log(`frame ${frame}/${frames}  sim ${simTime.toFixed(2)} s  ${elapsed.toFixed(0)} s elapsed, ~${((elapsed / frame) * (frames - frame)).toFixed(0)} s left`);
  },
});
if (pending) await finishDenoised(pending, older, null);
await cacheOut?.close();
if (sink) for (const file of await sink.finish()) console.log(`wrote ${file}`);
if (renderOut) {
  await renderOut.close();
  console.log(`render cache ${renderOut.dir}: ${(renderOut.bytes / 1e9).toFixed(2)} GB`);
}
reader.destroy();
process.exit(0);
