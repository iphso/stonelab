// Renders a water film to MP4 in Node (Dawn): a scene, a shot list in @stonelab/render/cinema's
// timeline format (the fire app's films/ use the same one), stepped exactly to every frame's time
// and drawn at a size no GPU holds live.
//
//   npm run film -- films/dambreak.json [--out=dambreak.mp4] [--size=1920x1080] [--supersample=2]
//                   [--fps=30] [--detail=<x scene res>] [--crf=18] [--webm] [--webm-crf=24] [--max-mbps=N] [--gpu=auto] [--frames=N]
//
// Film file: { scene, detail?, narrowBand?, preroll?, look?, spray?, view?, timeline: { fade?, defaults?, shots } }.
//   detail   multiple of the scene's own grid resolution (the app's Detail menu; default 1.5)
//   narrowBand  the narrow band's width in cells (0: full FLIP, a particle in every liquid cell;
//            default: the solver's, 3 on grids of 1M cells or more). --narrow-band=N overrides it.
//   look     a looks.ts key (studio, sunset, ...; default: the scene's own)
//   spray    { mode?: "neural" | "sprites", droplets?, size?, sunBoost? }
// Camera targets are world metres (the tank runs from 0 to its size on each axis). A film without
// camera keys films from the scene's home view; `view` adjusts it: { orbit: degrees per film
// second, zoom: distance multiple, lift: metres added to the target's height }. Timeline params read here, each keyframable per shot:
//   simSpeed  simulated seconds per film second (default 1; 0.25 is quarter-speed slow motion)
//
// Sim caches (@stonelab/render/cinema cache.ts): --cache=<dir> also writes every frame's fields
// there; --from-cache=<dir> renders from such a cache without simulating, so the look, spray,
// camera and size can change and the shot re-render in seconds. --sim-only (with --cache) simulates
// and writes the cache without drawing or encoding anything: no renderer is built, so the GPU holds
// the solver alone (film-scale sims for the path tracer, P-4/V-3). A cache replays only for the scene
// and detail it was made with, and frame times that match (a changed simSpeed needs a new cache).
//
// Path tracing (pathtrace/liquid.ts): --render=pathtrace (or the film's "render": "pathtrace") with
// --spp=N (or pathtrace.samples) renders each frame with the path tracer, tone mapped by HdrPost.
// --denoise runs the trained denoiser (pathtrace/denoise.ts; trained on fire) on its features.
// --stills=20,50 or 0-30 renders just those frames, as PNGs next to --out. The film's "pathtrace"
// object sets LiquidPathTraceSettings; "post" sets exposure, bloom and vignette.
import { readdirSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { basename, join } from "node:path";
import { fieldInfo, homeOrbit, orbitOf, readFields, renderFilm, Timeline, writeFields, type HomeView, type TimelineSpec } from "@stonelab/render/cinema";
import { FfmpegSink, SimCacheReader, SimCacheWriter, TextureReader } from "@stonelab/render/cinema/node";
import type { Field } from "@stonelab/physics/stack/sim";
import { LiquidRenderer } from "@stonelab/render/liquid/renderer";
import { isLookKey, LOOKS, type LookKey } from "@stonelab/render/liquid/looks";
import { createSimulation, defaultCamera, domainOf } from "@stonelab/physics/liquid/setup";
import { SCENES, type SceneKey } from "@stonelab/physics/liquid/scene";
import { nodeDevice, parseArgs, png } from "./common.js";
import { HdrPost } from "@stonelab/render/post/post";
import { LiquidPathTracer, type LiquidPathTraceSettings } from "@stonelab/render/pathtrace/liquid";
import { FEATURE_CHANNELS } from "@stonelab/render/pathtrace/fire";
import { containerPlacements, type ContainerProp } from "@stonelab/render/pathtrace/mesh";
import { FireDenoiser, type DenoiseFrame, type DenoiseWeights } from "@stonelab/render/pathtrace/denoise";
import { DENOISE_WEIGHTS } from "@stonelab/render/pathtrace/denoise-weights";

interface FilmFile {
  scene: string;
  detail?: number;
  narrowBand?: number;
  /** Simulated seconds before the first frame. */
  preroll?: number;
  look?: string;
  view?: HomeView;
  spray?: { mode?: "neural" | "sprites"; droplets?: number; size?: number; sunBoost?: number };
  timeline: TimelineSpec;
  /** "pathtrace": render frames with the path tracer (pathtrace/liquid.ts) instead of the raymarch. */
  render?: "march" | "pathtrace";
  /** Path tracer settings and samples per pixel; `containers`: shipping containers in the set
   * (pathtrace/mesh.ts ContainerProp, world metres: the tank runs from 0 to its size). */
  pathtrace?: Partial<LiquidPathTraceSettings> & { samples?: number; containers?: ContainerProp[] };
  /** HdrPost on path-traced frames (default exposure: the look's; bloom 0.02; vignette 0.15). */
  post?: { exposure?: number; bloom?: number; vignette?: number; grain?: number };
}

const args = parseArgs();
const path = process.argv.slice(2).find((a) => !a.startsWith("--"));
if (!path) throw new Error("usage: npm run film -- <film.json> [--out=...] [--size=WxH]");
const film = JSON.parse(readFileSync(path, "utf8")) as FilmFile;
if (!(film.scene in SCENES)) throw new Error(`unknown scene ${film.scene} (one of ${Object.keys(SCENES).join(", ")})`);
const sceneKey = film.scene as SceneKey;
const num = (key: string, fallback: number) => (typeof args[key] === "string" ? Number(args[key]) : fallback);
const [width, height] = (typeof args.size === "string" ? args.size : "1920x1080").split("x").map(Number) as [number, number];
const supersample = num("supersample", 2);
const fps = num("fps", 30);
const detail = num("detail", film.detail ?? 1.5);
const out = typeof args.out === "string" ? args.out : basename(path).replace(/\.json$/, "") + ".mp4";
const [W, H] = [width * supersample, height * supersample];
const aspect = width / height;

const timeline = new Timeline(film.timeline);
const device = await nodeDevice();
const res = Math.round(SCENES[sceneKey].build().cellsPerMeter * detail);
const simOnly = !!args["sim-only"];
if (simOnly && typeof args.cache !== "string") throw new Error("--sim-only writes a sim cache: give --cache=<dir>");
const narrowBand = typeof args["narrow-band"] === "string" ? Number(args["narrow-band"]) : film.narrowBand;
// Offline solver (no spare particle room for drops: SolverSettings.offline) for sim-only runs, or
// --offline; a replay builds it as its cache was made (the buffers' sizes must match).
const cacheIn = typeof args["from-cache"] === "string" ? new SimCacheReader(args["from-cache"]) : null;
const offline = cacheIn ? (cacheIn.manifest.meta as { offline?: boolean }).offline === true : simOnly || !!args.offline;
const { solver, scene } = createSimulation(device, sceneKey, { res, narrowBand, offline });
await solver.syncParticleCount();
const lookKey: LookKey = isLookKey(film.look ?? "") ? (film.look as LookKey) : isLookKey(scene.look) ? scene.look : "studio";
const renderer = simOnly ? null : new LiquidRenderer(device, "rgba8unorm", solver, scene.glass, { look: LOOKS[lookKey] });
if (renderer) {
  renderer.sprayMode = film.spray?.mode ?? "neural";
  if (renderer.spraySettings) {
    renderer.spraySettings.droplets = film.spray?.droplets ?? 0.5;
    renderer.spraySettings.size = film.spray?.size ?? 0.5;
    renderer.spraySettings.sunBoost = film.spray?.sunBoost ?? 1;
  }
  await renderer.ready;
}
const camera = defaultCamera(domainOf(solver), scene.view, scene.sea?.roam === true);
const home = { target: [...camera.target] as [number, number, number], yaw: camera.yaw, pitch: camera.pitch, distance: camera.distance };
const target = simOnly ? null : device.createTexture({ size: [W, H], format: "rgba8unorm", usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
const reader = simOnly ? null : new TextureReader(device, W, H);
const stills = typeof args.stills === "string"
  ? new Set(args.stills.split(",").flatMap((r) => { const [a, b] = r.split("-").map(Number); return b === undefined ? [a!] : Array.from({ length: b - a! + 1 }, (_, i) => a! + i); }))
  : null;
const pathTraced = !simOnly && (typeof args.render === "string" ? args.render : film.render) === "pathtrace";
const tracer = pathTraced && renderer ? new LiquidPathTracer(device, renderer) : null;
if (tracer && renderer) {
  const errs = await LiquidPathTracer.checkShader(device, renderer);
  if (errs.length) throw new Error(errs.join("\n"));
  const { samples: _s, containers, ...settings } = film.pathtrace ?? {};
  Object.assign(tracer.settings, settings);
  if (containers?.length) tracer.setMeshes(containerPlacements(containers, new Map(), (m) => console.log(m)));
}
const samples = num("spp", film.pathtrace?.samples ?? 64);
const post = tracer ? new HdrPost(device, "rgba8unorm") : null;
post?.resize(W, H);
// --denoise: the trained denoiser on path-traced frames, from their features and both neighbours'
// (each frame is finished once the next is traced; consecutive frames only). --denoise=<weights.ts> tries others.
const denoiseWeights = typeof args.denoise === "string" ? ((await import(args.denoise)) as { DENOISE_WEIGHTS: DenoiseWeights }).DENOISE_WEIGHTS : DENOISE_WEIGHTS;
const denoiser = tracer && args.denoise ? new FireDenoiser(device, denoiseWeights, W, H) : null;
if (denoiser) tracer!.features = true;
const ring = denoiser ? [0, 1, 2].map(() => device.createBuffer({ size: W * H * FEATURE_CHANNELS.length * 4, usage: GPUBufferUsage.STORAGE, label: "denoise frame" })) : [];
const sink = stills || simOnly ? null : new FfmpegSink({ out, width, height, inputWidth: W, inputHeight: H, fps, crf: num("crf", 18), webm: !!args.webm, webmCrf: num("webm-crf", 24), maxMbps: args["max-mbps"] ? num("max-mbps", 0) : undefined });
console.log(
  `${SCENES[sceneKey].label} at ${res} cells/m: ${solver.grid.nx}x${solver.grid.ny}x${solver.grid.nz}, ${solver.numParticles.toLocaleString()} particles (${solver.nb ? `narrow band ${solver.nb.band}` : "full FLIP"}), ` +
    (simOnly ? `${timeline.duration.toFixed(1)} s film at ${fps} fps, simulated to ${args.cache} only` : `look ${lookKey}; ${timeline.duration.toFixed(1)} s film at ${fps} fps, ${width}x${height} (drawn at ${W}x${H}) -> ${out}`),
);

// Everything LiquidRenderer reads from the solver (renderer.ts, anisotropy.ts, the spray draws); the
// particle tiles and the sea's departure it rebuilds itself. writeFields throws on a field missing.
const g = solver.grid;
const cacheFields: Record<string, Field> = {
  positions: { buffer: solver.positions, layout: "particles", stride: 4, channels: ["position m", ""], count: solver.capacity },
  // (not drawn: for motion blur and surfacing offline)
  velocities: { buffer: solver.velocities, layout: "particles", stride: 4, channels: ["velocity m/s", ""], count: solver.capacity },
  velocity: { buffer: solver.gridVel, layout: "faces", stride: 1, channels: ["m/s (new | pre-force)"] },
  params: { buffer: solver.paramsBuffer, layout: "faces", stride: 1, channels: ["step uniforms (raw)"] },
  // the narrow band compacts particles on the GPU: the live count and the indirect dispatches the
  // splat sizes itself by (nb.args) are GPU-side, so they come along
  ...(solver.nb ? {
    virtualCells: { buffer: solver.nb.virtualCells, layout: "cell", stride: 1, channels: ["narrow band interior (u32)"], count: g.numCells } as Field,
    nbArgs: { buffer: solver.nb.args, layout: "faces", stride: 1, channels: ["indirect dispatch args (u32, raw)"] } as Field,
    nbCounts: { buffer: solver.nb.counts, layout: "faces", stride: 1, channels: ["narrow band counts (u32, raw)"] } as Field,
  } : {}),
  ...(solver.whitewater ? {
    whitewater: { buffer: solver.whitewater.positions, layout: "particles", stride: 4, channels: ["position m", "life s"], count: solver.whitewater.capacity } as Field,
    whitewaterVelocity: { buffer: solver.whitewater.velocities, layout: "particles", stride: 4, channels: ["velocity m/s", "kind"], count: solver.whitewater.capacity } as Field,
    sprayList: { buffer: solver.whitewater.sprayList, layout: "particles", stride: 1, channels: ["ring slot (u32)"], count: solver.whitewater.capacity } as Field,
    sprayDraw: { buffer: solver.whitewater.sprayDraw, layout: "particles", stride: 4, channels: ["indirect draw args (u32)"], count: 1 } as Field,
  } : {}),
};
// (narrowBand only when set: caches made before it existed keep replaying)
const cacheMeta = { app: "water", scene: sceneKey, res, preroll: film.preroll ?? 0, ...(narrowBand !== undefined ? { narrowBand } : {}), ...(offline ? { offline } : {}) };
const cacheOut = typeof args.cache === "string" ? new SimCacheWriter(args.cache, { origin: [0, 0, 0], dx: g.dx, dims: [g.nx, g.ny, g.nz] }, fieldInfo(cacheFields), cacheMeta) : null;
if (cacheIn && JSON.stringify(cacheIn.manifest.meta) !== JSON.stringify(cacheMeta))
  throw new Error(`${cacheIn.dir} was made for ${JSON.stringify(cacheIn.manifest.meta)}, this film needs ${JSON.stringify(cacheMeta)}`);
interface CachedState { simTime: number; numParticles: number; seaOrigin: [number, number]; whitewaterActive: boolean }

const keyed = timeline.shots.some((s) => s.camera?.length);

// A finished frame (in target) out: the film's next frame, or a still.
async function out1(index: number): Promise<void> {
  const pixels = await reader!.read(target!);
  if (stills) {
    const file = out.replace(/\.mp4$/, "") + `-f${index}.png`;
    writeFileSync(file, png(pixels, W, H));
    console.log(`wrote ${file}`);
  } else await sink!.add(pixels);
}
// HdrPost on post.hdrView (a path-traced or denoised frame), then out.
const look = LOOKS[lookKey];
async function finish(index: number): Promise<void> {
  const enc = device.createCommandEncoder();
  post!.encode(enc, target!.createView(), {
    exposure: film.post?.exposure ?? look.exposure,
    autoExposure: false,
    bloom: film.post?.bloom ?? 0.02,
    bloomRadius: 1,
    temporal: 0,
    vignette: film.post?.vignette ?? 0.15,
    grain: film.post?.grain ?? 0,
  });
  device.queue.submit([enc.finish()]);
  await out1(index);
}
type Traced = DenoiseFrame & { index: number };
let pending: Traced | null = null;
let older: Traced | null = null;
let traced = 0;
async function finishDenoised(f: Traced, prev: Traced | null, next: Traced | null): Promise<void> {
  const enc = device.createCommandEncoder();
  denoiser!.encode(enc, post!.hdrView, f, prev && prev.index === f.index - 1 ? prev : null, next && next.index === f.index + 1 ? next : null, samples);
  device.queue.submit([enc.finish()]);
  await finish(f.index);
}
let steps = 0;
let cacheBytes = 0;
const maxFrames = num("frames", Infinity);
const stop = new AbortController();
await renderFilm({
  timeline,
  fps,
  preroll: film.preroll ?? 0,
  signal: stop.signal,
  advance: async (seconds) => {
    if (!cacheIn) steps += await solver.advanceFrameExact(seconds);
  },
  frame: async ({ index, t, simTime: filmSim, camera: c }) => {
    if (cacheIn) {
      const cached = await cacheIn.frame(index);
      if (Math.abs(cached.simTime - filmSim) > 1e-6) throw new Error(`cached frame ${index} is at sim ${cached.simTime} s, this film needs ${filmSim} s: re-simulate (--cache)`);
      writeFields(device, cacheFields, cached.data);
      const st = cached.state as CachedState;
      Object.assign(solver, { simTime: st.simTime, numParticles: st.numParticles, seaOrigin: st.seaOrigin, whitewaterActive: st.whitewaterActive });
    } else if (cacheOut) {
      const state: CachedState = { simTime: solver.simTime, numParticles: solver.numParticles, seaOrigin: [...solver.seaOrigin], whitewaterActive: solver.whitewaterActive };
      const data = await readFields(device, cacheFields);
      cacheBytes += Object.values(data).reduce((n, a) => n + a.byteLength, 0);
      // (handed to the writer threads: the sim goes on while they encode and write it)
      await cacheOut.add({ index, t, simTime: filmSim, state, data });
    }
    if (!renderer || !reader || !target) {
      if (index + 1 >= maxFrames) stop.abort();
      return;
    }
    if (stills && !stills.has(index)) {
      if (index >= Math.max(...stills)) stop.abort();
      return;
    }
    Object.assign(camera, keyed ? orbitOf(c) : homeOrbit(home, t, film.view));
    if (tracer) {
      const p = (name: string, d: number) => timeline.param(name, t, d);
      tracer.settings.aperture = p("aperture", film.pathtrace?.aperture ?? 0);
      tracer.settings.focus = p("focus", film.pathtrace?.focus ?? tracer.settings.focus);
      const t0 = performance.now();
      // (the shutter spans a share of the simulated time to the next frame: slow motion blurs less)
      await tracer.render(post!.hdrView, W, H, camera.viewProj(aspect), camera.eye, samples, index, p("simSpeed", 1) / fps);
      await device.queue.onSubmittedWorkDone();
      const secs = (performance.now() - t0) / 1000;
      if (stills) console.log(`frame ${index}: path traced ${samples} spp at ${W}x${H} in ${secs.toFixed(1)} s`);
      if (denoiser) {
        const slot = ring[traced++ % 3]!;
        const enc = device.createCommandEncoder();
        tracer.encodeFeatures(enc, slot);
        device.queue.submit([enc.finish()]);
        const here: Traced = { features: slot, viewProj: Array.from(camera.viewProj(aspect)), eye: [...camera.eye], simTime: filmSim, index };
        if (pending) await finishDenoised(pending, older, here);
        older = pending;
        pending = here;
      } else await finish(index);
    } else {
      renderer.render({ getCurrentTexture: () => target }, camera, aspect);
      await out1(index);
    }
    if (index + 1 >= maxFrames || (stills && index >= Math.max(...stills))) stop.abort();
  },
  onProgress: ({ frame, frames, elapsed }) => {
    if (frame === 0) console.log(`preroll ${solver.simTime.toFixed(1)} s  ${elapsed.toFixed(0)} s elapsed`);
    else if (frame === 1 || frame % fps === 0 || frame === frames)
      console.log(
        `frame ${frame}/${frames}  t = ${solver.simTime.toFixed(2)} s  ${steps} steps  ${elapsed.toFixed(0)} s elapsed, ~${((elapsed / frame) * (frames - frame)).toFixed(0)} s left` +
          (cacheOut ? `  cache ${(cacheBytes / 1e9).toFixed(2)} GB raw (${(cacheBytes / 1e6 / frame).toFixed(0)} MB/frame)` : ""),
      );
  },
});
if (pending) await finishDenoised(pending, older, null);
await cacheOut?.close();
if (sink) for (const file of await sink.finish()) console.log(`wrote ${file}`);
if (cacheOut) {
  const onDisk = readdirSync(args.cache as string).reduce((n, f) => n + statSync(join(args.cache as string, f)).size, 0);
  console.log(`cache ${args.cache}: ${(onDisk / 1e9).toFixed(2)} GB on disk (${(cacheBytes / 1e9).toFixed(2)} GB raw)`);
}
reader?.destroy();
renderer?.destroy();
solver.destroy();
device.destroy();
process.exit(0);
