// Sim caches on disk (Node): a directory holding cache.json (the manifest) and one zstd-compressed
// frame file per film frame (cache.ts has the frame format). The manifest is rewritten after every
// frame, so an interrupted run leaves a cache that is good up to its last frame.
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { readFile, writeFile } from "node:fs/promises";
import { extname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { Worker } from "node:worker_threads";
import * as zlib from "node:zlib";
import type { Domain } from "@stonelab/physics/stack/sim";
import { CACHE_VERSION, BRICK, decodeFrame, type CacheFrame, type Dims, type FieldInfo } from "./cache.js";
import { DEFAULT_RENDER_THRESHOLDS, RENDER_CACHE_VERSION, decodeRenderFrame, encodeRenderFrame, type RenderCacheThresholds, type RenderFrame } from "./render-cache.js";

export interface CacheManifest {
  version: number;
  brick: number;
  dims: Dims;
  /** The grid's corner (world metres) and cell size: where the cells sit, for exports (vdb.ts). */
  origin: readonly [number, number, number];
  dx: number;
  fields: Record<string, FieldInfo>;
  /** What made the cache (app, scene, resolution, film settings): a replay checks it matches. */
  meta: unknown;
  /** `ms`: the writer thread's time to encode, compress and write the frame. */
  frames: { index: number; t: number; simTime: number; file: string; bytes: number; ms?: number }[];
}

// shortcut: zstd is in node:zlib from Node 22.15 but not in @types/node 20; drop the cast when the types move up
const { zstdDecompressSync, zstdCompress, zstdDecompress } = zlib as unknown as {
  zstdDecompressSync?(b: Uint8Array): Buffer;
  zstdCompress(b: Uint8Array, cb: (e: Error | null, r: Buffer) => void): void;
  zstdDecompress(b: Uint8Array, cb: (e: Error | null, r: Buffer) => void): void;
};
// (the callback forms run on libuv's thread pool: compression overlaps the GPU's next frames)
const zstdAsync = (f: typeof zstdCompress, b: Uint8Array) => new Promise<Buffer>((ok, fail) => f(b, (e, r) => (e ? fail(e) : ok(r))));
// (checked when a cache is opened, not at import: every Node script imports this entry)
const needZstd = () => { if (!zstdDecompressSync) throw new Error("sim caches need Node 22.15 or later (zstd in node:zlib)"); };

const frameFile = (index: number) => `frame-${String(index).padStart(6, "0")}.slc.zst`;

// A writer thread: brick-encodes, compresses and writes each frame it is sent, in order. It loads
// cache.ts itself (as .ts under vite-node and vitest, which Node strips types from; .js once built).
const WRITER = `
const { parentPort, workerData } = require("node:worker_threads");
const { writeFileSync } = require("node:fs");
const { zstdCompressSync } = require("node:zlib");
const cache = import(workerData.cache);
parentPort.on("message", async ({ frame, fields, dims, path }) => {
  try {
    const t0 = performance.now();
    const bytes = zstdCompressSync((await cache).encodeFrame(frame, fields, dims));
    writeFileSync(path, bytes);
    parentPort.postMessage({ bytes: bytes.byteLength, ms: performance.now() - t0 });
  } catch (e) {
    parentPort.postMessage({ error: String(e && e.stack || e) });
  }
});`;
const cacheModule = new URL(`./cache${extname(fileURLToPath(import.meta.url))}`, import.meta.url).href;

type Reply = { bytes?: number; ms?: number; error?: string };

export class SimCacheWriter {
  private readonly manifest: CacheManifest;
  private readonly writers: { worker: Worker; queue: ((r: Reply) => void)[] }[];
  /** Frames handed to the writer threads and not yet on disk, oldest first. */
  private readonly pending: Promise<void>[] = [];
  private readonly ahead: number;
  private sent = 0;
  private error: Error | null = null;

  /**
   * Frames are encoded and written on `threads` writer threads, so the sim never waits on disk while
   * they keep up (one frame of a dense 10 M-cell fire takes one thread about 2 s). `ahead`: frames
   * that may be queued before add waits; each holds a whole frame in memory.
   */
  constructor(
    readonly dir: string,
    domain: Domain,
    fields: Record<string, FieldInfo>,
    meta: unknown,
    { threads = 4, ahead = threads + 1, append = false }: { threads?: number; ahead?: number; append?: boolean } = {},
  ) {
    needZstd();
    mkdirSync(dir, { recursive: true });
    const { origin, dx, dims } = domain;
    this.manifest = { version: CACHE_VERSION, brick: BRICK, dims, origin: [origin[0], origin[1], origin[2]], dx, fields, meta, frames: [] };
    // append: carry on a cache already there (a run resumed from its saved state), keeping its frames;
    // the new frames must be the same fields on the same grid, for the same film
    if (append && existsSync(join(dir, "cache.json"))) {
      const old = JSON.parse(readFileSync(join(dir, "cache.json"), "utf8")) as CacheManifest;
      const same = (a: unknown, b: unknown) => JSON.stringify(a) === JSON.stringify(b);
      if (old.version !== CACHE_VERSION || !same(old.dims, dims) || old.dx !== dx || !same(old.fields, fields) || !same(old.meta, meta))
        throw new Error(`${dir}: can't append, the cache there was made for another run (version, grid, fields or meta differ)`);
      this.manifest.frames = old.frames;
    }
    this.ahead = ahead;
    this.flush();
    this.writers = Array.from({ length: threads }, () => {
      // (the type-stripping notice would print once per thread)
      const worker = new Worker(WRITER, { eval: true, workerData: { cache: cacheModule }, execArgv: [...process.execArgv, "--disable-warning=ExperimentalWarning"] });
      const w = { worker, queue: [] as ((r: Reply) => void)[] };
      worker.on("message", (r: Reply) => w.queue.shift()?.(r));
      worker.on("error", (e) => {
        this.error ??= new Error(`sim cache writer thread failed: ${e.stack ?? e}`);
        for (const settle of w.queue.splice(0)) settle({ error: String(e.stack ?? e) });
      });
      return w;
    });
  }

  /** Hands one frame to a writer thread, so the sim goes on while it is encoded and written; waits
   * only when `ahead` frames are already queued. The frame's arrays are moved to the thread (their
   * buffers are detached here): pass arrays nothing else holds. Throws a write that failed. */
  async add(frame: CacheFrame): Promise<void> {
    while (this.pending.length >= this.ahead) await this.pending.shift();
    if (this.error) throw this.error;
    const file = frameFile(frame.index);
    const entry = { index: frame.index, t: frame.t, simTime: frame.simTime, file };
    const w = this.writers[this.sent++ % this.writers.length]!;
    this.pending.push(new Promise<void>((resolve) => {
      w.queue.push(({ bytes, ms, error }) => {
        if (error !== undefined) this.error ??= new Error(`sim cache frame ${frame.index}: ${error}`);
        else {
          const frames = this.manifest.frames;
          frames.push({ ...entry, bytes: bytes!, ms: Math.round(ms!) });
          frames.sort((x, y) => x.index - y.index);
          this.flush();
        }
        resolve();
      });
    }));
    // the state as JSON, as it was when this frame was taken (the solver goes on changing it)
    const state = JSON.parse(JSON.stringify(frame.state ?? null));
    const buffers = new Set(Object.values(frame.data).map((a) => a.buffer as ArrayBuffer));
    w.worker.postMessage({ frame: { ...frame, state }, fields: this.manifest.fields, dims: this.manifest.dims, path: join(this.dir, file) }, [...buffers]);
  }

  /** Waits for every queued frame to reach disk and stops the writer threads. Throws a write that failed. */
  async close(): Promise<void> {
    await Promise.all(this.pending.splice(0));
    await Promise.all(this.writers.map((w) => w.worker.terminate()));
    if (this.error) throw this.error;
  }

  private flush(): void {
    writeFileSync(join(this.dir, "cache.json"), JSON.stringify(this.manifest, null, 1));
  }
}

export class SimCacheReader {
  readonly manifest: CacheManifest;
  private readonly ahead = new Map<number, Promise<CacheFrame>>();

  constructor(readonly dir: string) {
    needZstd();
    this.manifest = JSON.parse(readFileSync(join(dir, "cache.json"), "utf8")) as CacheManifest;
    if (cacheKind(dir) !== "sim") throw new Error(`${dir} is a render cache: read it with RenderCacheReader`);
    if (this.manifest.version !== CACHE_VERSION) throw new Error(`${dir}: sim cache version ${this.manifest.version}, this reader reads ${CACHE_VERSION}`);
  }

  /** Frame `index` (film frame number), reading the one to be asked for next (`next`, by default
   * the following frame; none if undefined) in the background meanwhile. */
  async frame(index: number, next: number | undefined = index + 1): Promise<CacheFrame> {
    const p = this.ahead.get(index) ?? this.load(index);
    this.ahead.delete(index);
    if (next !== undefined && this.has(next) && !this.ahead.has(next)) this.ahead.set(next, this.load(next));
    return p;
  }

  has(index: number): boolean {
    return this.manifest.frames.some((f) => f.index === index);
  }

  private async load(index: number): Promise<CacheFrame> {
    const entry = this.manifest.frames.find((f) => f.index === index);
    if (!entry) throw new Error(`${this.dir}: no cached frame ${index} (the cache holds ${this.manifest.frames.length})`);
    return decodeFrame(zstdDecompressSync!(await readFile(join(this.dir, entry.file))));
  }
}

/** "render" for a render cache (render-cache.ts), "sim" for a sim cache. */
export function cacheKind(dir: string): "sim" | "render" {
  const m = JSON.parse(readFileSync(join(dir, "cache.json"), "utf8")) as { kind?: string };
  return m.kind === "render" ? "render" : "sim";
}

export interface RenderCacheManifest {
  kind: "render";
  version: number;
  brick: number;
  dims: Dims;
  origin: readonly [number, number, number];
  dx: number;
  thresholds: RenderCacheThresholds;
  meta: unknown;
  frames: { index: number; t: number; simTime: number; file: string; bytes: number; bricks: number }[];
}

/** Writes render cache frames. `add` returns once the frame is queued: compressing and writing run in
 * the background, at most `pending` frames at a time (each holds its kept bricks in memory). Call
 * `close` before exiting. */
export class RenderCacheWriter {
  private readonly manifest: RenderCacheManifest;
  private readonly queue: Promise<void>[] = [];

  constructor(readonly dir: string, domain: Domain, meta: unknown, thresholds: RenderCacheThresholds = DEFAULT_RENDER_THRESHOLDS, private readonly pending = 3) {
    needZstd();
    mkdirSync(dir, { recursive: true });
    const { origin, dx, dims } = domain;
    this.manifest = { kind: "render", version: RENDER_CACHE_VERSION, brick: BRICK, dims, origin: [origin[0], origin[1], origin[2]], dx, thresholds, meta, frames: [] };
    this.flush();
  }

  async add(frame: RenderFrame): Promise<void> {
    while (this.queue.length >= this.pending) await this.queue.shift();
    const raw = encodeRenderFrame(frame, this.manifest.dims);
    const file = frameFile(frame.index);
    this.queue.push((async () => {
      const bytes = await zstdAsync(zstdCompress, raw);
      await writeFile(join(this.dir, file), bytes);
      this.manifest.frames.push({ index: frame.index, t: frame.t, simTime: frame.simTime, file, bytes: bytes.byteLength, bricks: frame.ids.length });
      this.manifest.frames.sort((a, b) => a.index - b.index);
      this.flush();
    })());
  }

  async close(): Promise<void> {
    while (this.queue.length) await this.queue.shift();
  }

  /** Bytes on disk so far. */
  get bytes(): number {
    return this.manifest.frames.reduce((s, f) => s + f.bytes, 0);
  }

  private flush(): void {
    writeFileSync(join(this.dir, "cache.json"), JSON.stringify(this.manifest, null, 1));
  }
}

/** Reads render cache frames, decompressing the next one in the background. */
export class RenderCacheReader {
  readonly manifest: RenderCacheManifest;
  private readonly ahead = new Map<number, Promise<RenderFrame>>();

  constructor(readonly dir: string) {
    needZstd();
    this.manifest = JSON.parse(readFileSync(join(dir, "cache.json"), "utf8")) as RenderCacheManifest;
    if (this.manifest.kind !== "render") throw new Error(`${dir} is a sim cache: read it with SimCacheReader`);
    if (this.manifest.version !== RENDER_CACHE_VERSION) throw new Error(`${dir}: render cache version ${this.manifest.version}, this reader reads ${RENDER_CACHE_VERSION}`);
  }

  has(index: number): boolean {
    return this.manifest.frames.some((f) => f.index === index);
  }

  async frame(index: number): Promise<RenderFrame> {
    const p = this.ahead.get(index) ?? this.load(index);
    this.ahead.delete(index);
    if (this.has(index + 1) && !this.ahead.has(index + 1)) this.ahead.set(index + 1, this.load(index + 1));
    return p;
  }

  private async load(index: number): Promise<RenderFrame> {
    const entry = this.manifest.frames.find((f) => f.index === index);
    if (!entry) throw new Error(`${this.dir}: no cached frame ${index} (the cache holds ${this.manifest.frames.length})`);
    return decodeRenderFrame(await zstdAsync(zstdDecompress, await readFile(join(this.dir, entry.file))));
  }
}

/**
 * A solver's saved state on disk (a film's --save-state, --resume-state): a directory holding state.json
 * (the caller's header: any JSON) and each buffer zstd-compressed in pieces of at most STATE_PIECE bytes
 * (buf-<i>-<k>.zst), so a film-scale state (several GB) never needs one buffer the size of all of it.
 */
const STATE_PIECE = 256 << 20;
export async function writeStateDir(dir: string, header: unknown, buffers: Uint8Array[]): Promise<number> {
  needZstd();
  mkdirSync(dir, { recursive: true });
  const sizes: { bytes: number; pieces: number }[] = [];
  let written = 0;
  for (const [i, b] of buffers.entries()) {
    const pieces = Math.max(1, Math.ceil(b.byteLength / STATE_PIECE));
    for (let k = 0; k < pieces; k++) {
      const z = await zstdAsync(zstdCompress, b.subarray(k * STATE_PIECE, Math.min(b.byteLength, (k + 1) * STATE_PIECE)));
      await writeFile(join(dir, `buf-${i}-${k}.zst`), z);
      written += z.byteLength;
    }
    sizes.push({ bytes: b.byteLength, pieces });
  }
  writeFileSync(join(dir, "state.json"), JSON.stringify({ header, buffers: sizes }));
  return written;
}
export async function readStateDir(dir: string): Promise<{ header: unknown; buffers: Uint8Array[] }> {
  needZstd();
  const m = JSON.parse(readFileSync(join(dir, "state.json"), "utf8")) as { header: unknown; buffers: { bytes: number; pieces: number }[] };
  const buffers: Uint8Array[] = [];
  for (const [i, s] of m.buffers.entries()) {
    const out = new Uint8Array(s.bytes);
    let at = 0;
    for (let k = 0; k < s.pieces; k++) {
      const piece = await zstdAsync(zstdDecompress, await readFile(join(dir, `buf-${i}-${k}.zst`)));
      out.set(piece, at);
      at += piece.byteLength;
    }
    if (at !== s.bytes) throw new Error(`${dir}: buffer ${i} is ${at} bytes, state.json says ${s.bytes}`);
    buffers.push(out);
  }
  return { header: m.header, buffers };
}
