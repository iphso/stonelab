# webgpu-compute-kit

Graph-agnostic WebGPU compute plumbing, extracted from
kuma-bart (the WebGPU ML-inference runtime in the Kuma repo), where it was built for
one specific problem: keeping a static op graph running at 60fps without triggering GC
pauses or stalling on GPU-completion latency. None of that plumbing is actually specific
to ML inference — this package is the graph-agnostic half, so a different real-time
WebGPU-compute project doesn't have to rediscover it.

## What's here

- **`defineKernel` / `verifyKernel`** — kernels declared as data (named bindings, explicit
  layouts, checked at bind time) and verified against a CPU reference in one call. See
  [Writing kernels](#writing-kernels) below; prefer these for new code.
- **`requestComputeDevice`** — adapter/device request, opportunistic `timestamp-query`
  feature enablement, a low-VRAM heuristic for defaulting constrained devices into a
  lighter-weight posture, and an opt-in buffer-leak tracker (`?wgpumem` / `localStorage`).
- **`BufferPool` / `createBufferPoolState` / `acquireGenerationSlot` /
  `releaseGenerationSlot`** — a fixed-depth ring-buffer pool keyed by an opaque
  caller-chosen string, plus the generation-counter mechanism that overlaps
  `GPUQueue.onSubmittedWorkDone()`'s real (measured ~30ms in at least one major browser)
  latency with submission of the next unit of work, instead of paying it on every single
  call. This is the fix for sustained per-frame `GPUBuffer` allocation pressure that
  otherwise shows up as real V8 GC pauses correlated with dropped frames.
- **`PipelineCache`** — compiles and caches `GPUComputePipeline`s by a caller-chosen key,
  builds bind groups from an ordered buffer list, and dispatches — either directly
  (`dispatch`, for a grid with real meaning to the shader) or from a flat element count
  (`dispatchLinear`, computing the workgroup grid and spreading across 2D when a single
  dimension's 65535-workgroup limit would be exceeded).
- **`TimestampProfiler` / `groupByLabel`** — GPU-side timestamp-query profiling: wraps each
  unit of work in its own timestamped pass (a hard WebGPU constraint —
  `timestampWrites` can only attach at pass boundaries), resolves the query set, and
  reports per-label durations plus a totals-by-label aggregation.

- **`uniformStruct`** — declare a uniform struct once as `[name, type]` pairs; get WGSL-correct
  offsets (vec3 alignment, 16-byte struct padding), a packer that rejects missing fields
  (instead of silently writing 0/NaN), and the matching WGSL `struct` text.
- **`PipelineCache.bind` / `run` / `runLinear` / `getPipelineChecked`** — bind groups built once
  for fixed-topology solvers (no per-dispatch `createBindGroup`), sub-range bindings, and a
  startup compile that throws WGSL errors with line/column instead of yielding a silently
  invalid pipeline.
- **`GpuReduction`** — sum/max/min of any per-element WGSL expression (dot products, max
  speed) in exactly two dispatches, result left in a storage buffer so dependent kernels (an
  iterative solver's alpha/beta) consume it with no CPU readback.
- **`GridPoissonSolver`** — GPU-resident preconditioned CG for variable-coefficient Poisson problems
  on a cell-centred grid (a fluid pressure solve). The preconditioner is a geometric multigrid
  V-cycle (or Jacobi).
  - Takes per-face coefficients, per-cell unknown flags, the right-hand side and a warm-start
    solution.
  - Handles sealed/singular systems (mean removal plus warm-start re-centring).
  - Freezes itself on the GPU once converged, and counts the iterations that did work
    (`POISSON_SCALAR.ITERATIONS`). Read that back to size the next solve: converged
    iterations are no-ops but still cost full GPU time.
  - `poissonReference` is its plain-TS mirror, unit-tested for symmetry and convergence
    (13–18 iterations from 1:1 to 1000:1 coefficient contrast, vs ~150 for Jacobi).
  - **Performance.** The solve is launch-bound: about 2.5 µs per dispatch, whatever the
    grid size. Two changes cut solve time 35–38% on Tide-sized grids, with identical
    residuals:
    - The coarse levels (≤ `tailCells` = 1024 cells) run as **one single-workgroup
      kernel** (`poisson-tail.ts`), with barriers where the dispatch boundaries were.
    - Two **fused V-cycle steps** (`FUSED`): the two pre-smooths, and prolong + smooth.
    - The **CG loop fused** (`CG_FUSED`, fusion "cg"): the dot products come from
      per-workgroup partials written by A·d and the last smooth, and the direction update
      folds into A·d. An iteration is 4 dispatches + the V-cycle instead of 7 + the V-cycle.
      5–6% faster at up to ~1M cells; above that the default leaves it off.
  - **Periodic axes** (option `periodic: [x, y, z]`): neighbour indices wrap along those axes.
    `beta` keeps its n + 1 faces per line, and face n is face 0: its own slot is never read. A
    periodic axis is coarsened only while it stays even. All-Neumann plus periodic is singular,
    so pass `singular: true`. Every V-cycle path supports it: per-level, block, tail, fused CG
    and Jacobi. `sparse` rejects it. Built for periodic pipe flow, the pressure solve of a
    z-periodic tube. With no periodic axis the solver is bit-identical to before (the
    determinism goldens pass).
  - **Sparse level 0** (option `sparse`): each solve lists the 16×2×2-cell tiles holding an
    unknown (an order-preserving compaction), and every level-0 kernel loops over that list as
    2048 persistent workgroups. There's no indirect dispatch and no CPU readback, and results
    match the dense solve to rounding. For a free surface filling a fraction of the box:
    Tide's dam break solves 10% faster at 48 cells/m, 21% at 80 and 40% at 96. Tile shape
    matters: 4×4×4 tiles read half-used 32-byte sectors and gave about half the gain. The
    tile machinery is its own export (`tiles.ts`: `TileList`, `tileWgsl`,
    `forEachListedTileWgsl`) for other passes over the same region (Tide's extrapolation).
  - **Tried and rejected** (measured, and recorded in the code):
    - GPU-side early exit through indirect dispatch was 60–70% *slower*: Dawn validates
      every indirect dispatch with a hidden extra pass.
    - Fusing residual + restrict was 13–15% slower (an eighth as many threads).
    - Tails beyond ~1024 cells are too much for one workgroup.
  - **Converged spare iterations skip** (Tide keeps a few spare iterations encoded as a
    margin). Once the r·z finish flags convergence, every CG-loop and V-cycle kernel returns
    at once. It reads the flag through the scalars buffer bound as a uniform at binding 15,
    or through its own `scalars` binding. A spare iteration costs only its launches: 2.8M
    cells 0.37 → 0.19 ms, a 128k-cell dense grid 101 → 44 µs. Results are bit-identical.
  - **Smoother weight 6/7** (`omega`). Fewer iterations than 2/3 on Tide's real
    free-surface solves: 20–50% fewer.
- **`Buckets`** (`buckets.ts`): items grouped by an integer key on the GPU. It is a
  counting sort of item indices; the items themselves never move.
  - Kernels run as one workgroup per bucket (`bucketListWgsl`, `dispatchBuckets`) can
    stage what their bucket's items touch in workgroup memory, which turns a scatter into a
    gather.
  - Counts are aggregated per workgroup in a small shared-memory table first. Neighbouring
    items mostly share a key, so per-item global atomics would serialize.
  - Tide buckets particles by grid tile: P2G 2.2–2.9× faster, render splat ~2×.
- **Running kernels offline, in Node** (`bench/node-gpu.mjs`, export
  `webgpu-compute-kit/node-gpu`): Dawn through the `webgpu` package (0.3.10, the newest
  whose native module loads on Ubuntu 22.04). No browser and no render loop.
  - `npm run test:gpu`: the solver's WGSL against the CPU reference (V-cycle equality,
    convergence, iteration count), on a real GPU.
  - `npm run bench:poisson`: time per solve, dispatches per solve, and the true residual
    (float64, on the CPU) by iteration count, on synthetic Tide-sized problems. It compares
    against `bench/poisson-baseline.json`.
    - `--compare=<option>:<a>,<b>` A/B tests any solver option (`tailCells`, `fusion`, ...).
    - Every variant runs in interleaved rounds in one process. Separate processes on the
      same GPU disagreed by up to 2x; in one process, repeat runs agree within about 2%.
  - `PoissonBenchCase` / `benchmarkPoisson` are the reusable pieces. Tide's
    `npm run bench:pressure` feeds them real captured pressure problems.
  - On a multi-GPU Linux box, `DRI_PRIME=pci-<domain>_<bus>_<dev>_<fn>` moves Dawn to the
    card at that PCI address.
    - `selectNvidiaGpu("auto" | index)` sets it from nvidia-smi's bus id before
      `installNodeWebGpu`. `"auto"` takes the least busy GPU with 8 GB free, by nvidia-smi.
    - Don't use `MESA_VK_DEVICE_SELECT=<vendor>:<device>` for identical cards: it names the
      first match in Vulkan's order, and that order changed across a reboot.
    - `nvidiaGpuOf(pid)` and `describeNvidiaGpu` report where a run actually landed, and
      how busy other work kept that GPU.
    - `npm run bench:poisson` and `test:gpu` use `"auto"`; pass `--gpu=0|1` to pin one.
- **WGSL helpers** — `atomicAddF32` (exact float atomic add via compare-exchange), `HASH_WGSL`
  (stateless per-invocation random numbers).
- **Determinism primitives** (see [Bit-identical results across GPUs](#bit-identical-results-across-gpus)):
  `GpuDigest` / `digestHost` (a 64-bit digest of any buffer, identical on the GPU and the
  CPU), `toFixed` / `atomicAddFixed` / `GpuFixedSum` (fixed-point i32 accumulation, the same
  in any order), `Buckets` `sorted` (a deterministic within-bucket order), and `quant.ts`
  (integer-only int8 inference kernels: `qlinear`, `qconv2d`, `qlut`, with the CPU side of
  quantization).
- **`readBuffers(..., "u32" | "i32" | "f32")`**, `uploadTyped`, extra-usage flags on storage
  buffers; staging buffers are freed even when a read fails.
- **`requestComputeDevice({ optionalFeatures, enableAllSupportedFeatures, requiredLimits, raiseLimits, onLost, onUncapturedError })`**.
  `raiseLimits` requests the adapter's maximum for named limits without rejecting adapters
  that only expose the WebGPU default. This lets a compute client share one device with a
  renderer whose scene buffers grow to the adapter's supported size. `enableAllSupportedFeatures`
  mirrors three.js WebGPU's device request when a compute client creates the renderer's device.
- **`PassSequence`** + `TimestampProfiler.timestampWrites` — write a solver step once; get one
  shared pass normally and per-section GPU timings (compute and render passes) when profiling.
  `new PassSequence(encoder, profiler, { total: "step" })` instead keeps the unprofiled pass
  layout and times the whole sequence with one timestamp pair.
- **Benchmarking**:
  - `measureGpu(device, { sample, samples, warmupMs, derived })` returns per-label GPU-time
    statistics (`SampleStats`: median, p10, p90, ...). `measureGpuSamples` returns the raw
    samples, for pooling interleaved rounds.
    - It warms up for 0.5 s, then submits every sample back to back and reads the results
      afterwards. Waiting for each result lets the GPU idle and drop its clocks; measured
      that way, one unchanged workload varied by up to 60% between runs.
    - `derived` sums several labels per sample (for example a render total).
  - `measureGpuPaired(device, { variants: [sampleA, sampleB], ... })` submits sample i of
    every variant back to back, alternating which goes first. `pairedRatio(base, current)`
    then gives the median per-pair ratio with a bootstrap confidence interval.
    - This is the comparison that survives a GPU shared with other jobs: their load scales
      both members of a pair, and it changes over seconds.
    - On fully loaded cards an A/A run resolves to ±0.3% at 400 pairs, where comparing
      separate medians was off by up to 15%.
    - Tide's `npm run bench:ab` is built on it.
  - `summarize`, `compareToBaseline` and `formatComparison` (the WebGPU-free
    `webgpu-compute-kit/bench-stats` entry). A change counts only when it beats a relative
    tolerance, an absolute floor, and the baseline's own p10–p90 spread.
  - `webgpu-compute-kit/bench-runner` (Node, optional peer dependency `puppeteer-core`):
    - `launchGpuBrowser` starts the system Chrome on the hardware adapter. On Linux that
      takes a real, off-screen window, because headless Chrome only has SwiftShader. It
      refuses SwiftShader unless asked.
    - `runBenchPage` waits for the page's `window.__benchResult`.
  - Tide's `npm run bench` is the reference consumer.
- **Rendering basics** — `configureCanvas` (DPR-aware resize), `OrbitCamera` (with `ray()` for
  picking, `pan`, pitch limits, `reset`) + `attachOrbitControls` (orbit, pan, smooth zoom, pinch,
  capped inertia, and `claimPointer` so an app can take a drag for in-scene interaction), WebGPU-convention `perspective`/`lookAt`/`multiply`/`invert`,
  `unitCubeVertices`.
- **`loadZipPack` / `float32FromBytes`** — the fetch → unzip → manifest → format-check sequence
  behind `.iph` and `.heatpack`, and the aligned f32 copy fflate entries need.

Known WebGPU pitfalls encoded here (each hit for real in one of the consuming projects): WGSL
reserved words (`active`, `patch`, `template`); NDC z is [0,1]; 65535 workgroups per dimension; vec3
alignment; `writeBuffer` applies at the next submit, so per-step uniforms need per-step
submits; `-3.40282347e+38` is rejected by Chrome's WGSL parser (use the bit pattern);
`onSubmittedWorkDone` before `mapAsync` just adds latency; headless Chrome on Linux silently
gives WebGPU to SwiftShader; an idle GPU drops its clocks, so benchmarks must keep it busy; one buffer can't be bound writable and read-only in the same dispatch, even at disjoint sub-ranges; the default
`maxStorageBuffersPerShaderStage` is 8.

Consumers: kuma-bart (ML inference), Ember (heat), Tide (ST-FLIP liquids). Not yet migrated:
physicsDemo and horde-testbed, which each still carry their own device/buffer/dispatch code.

## Writing kernels

`defineKernel` takes a kernel as data: every binding by name with its WGSL type and access,
plus the entry point's body. It generates the binding declarations and the entry point, and
builds an explicit bind group layout from the same list.

```ts
import { defineKernel, expectKernel, uniformStruct } from "webgpu-compute-kit";

const PARAMS = uniformStruct([["n", "u32"], ["a", "f32"]] as const);

const axpy = defineKernel(device, {
  label: "axpy",
  workgroupSize: 64,
  bindings: {
    params: { uniform: PARAMS },                         // binding 0, struct generated
    x: { storage: "array<f32>" },                        // binding 1, read-only
    y: { storage: "array<f32>", access: "read_write" },  // binding 2
  },
  // In scope: index (the linear element index), gid, lid, wid, nwg, li.
  body: `if (index >= params.n) { return; }
y[index] = params.a * x[index] + y[index];`,
});

const bound = axpy.bind({ params: axpy.createUniform("params", { n, a: 2 }), x: xBuf, y: yBuf });
bound.runLinear(pass, n);   // spreads over a 2D grid past 65535 workgroups; `index` folds it back
```

What it catches, synchronously and naming the kernel and binding, that would otherwise be an
asynchronous validation error and a dispatch that silently does nothing:

- a missing or unknown binding name, a buffer without STORAGE/UNIFORM usage, a uniform smaller
  than its struct, a misaligned offset;
- one buffer bound writable and read-only in the same dispatch (even at disjoint ranges);
- WGSL reserved words (`active`, `filter`, `target`, ...) as binding names or declared in the
  body or preamble, and `@binding`s written by hand.

The layout is the spec, so a binding the body doesn't read is still valid, and kernels with
the same bindings share one bind group (`otherKernel.reuse(bound)`). Pipelines are cached by
their full WGSL, so a cached pipeline never belongs to different code. `await kernel.check()`
turns compile errors into a thrown message that names the body or preamble line and quotes it.
Without it, they are logged to the console.

`verifyKernel` runs a kernel once and compares every `read_write` output with a CPU reference:

```ts
const report = await verifyKernel(device, {
  kernel: axpy,
  inputs: { params: { n, a: 2 }, x, y },   // typed arrays; a number = that many zeros
  dispatch: { count: n },                   // or { workgroups: [x, y, z] }
  reference: ({ params, x, y }) => {        // mutate the outputs as the kernel should
    for (let i = 0; i < params.n; i++) y[i] = Math.fround(params.a * x[i] + y[i]);
  },
  tolerance: { ulps: 4 },                   // default; add `abs` for sums and cancellation
});
console.log(report.summary());
// verifyKernel "axpy": FAIL
//   y (f32 x 1000): 1000 of 1000 differ beyond ulps 4 -- max abs 1.92e+0, ...
//     [0] gpu 2.6829419136047363 expected 1
```

Integers (`u32`, `i32`, atomics) compare exactly, unless `integer` allows a difference (for
fixed-point sums whose quantized terms round differently in f32 and f64). Floats pass within
any of `ulps`, `rel` or `abs`, and NaN/Inf from the GPU where the reference is finite is
counted separately. Pick `abs` when the result is a difference of much larger terms: ULPs of
a small output can be many ULPs of the inputs. Compile errors, validation, internal and
out-of-memory errors end up in the report, not the console. Each output's report keeps the
compared arrays (`gpu`, `expected`), e.g. to compare two kernels with each other.
`expectKernel` is the same call, throwing the summary on failure (for tests). It runs headless
in Node through `webgpu-compute-kit/node-gpu`. See `test/gpu/kernel.test.ts` for examples,
including atomics, vec4 outputs and a dispatch past 65535 workgroups.

For test inputs, `randomFloat32(length, seed, min, max)`, `randomUint32(length, seed, bound)`
and `seededRandom(seed)` are reproducible, and a uniform struct's `zeroValues()` is a base to
spread a big params struct's few relevant fields onto.

`verifyKernel` checks one dispatch. For a pipeline of several kernels (a reduction's two
passes, bucketing then a per-bucket kernel), build the intermediate inputs on the CPU and
verify each kernel alone, or run the pipeline and compare its result with `compareArrays`.

### Modules: shared WGSL that needs bindings

Code reused across kernels often reads bindings of its own: a params struct plus the helpers
that use it, or a bucket list. A `kernelModule` declares both; a kernel lists it in `uses`, and
its bindings join the kernel's by name (the module's first). A binding declared in two places
is one binding if the declarations agree, and an error naming both places if not. A module
reached twice (directly and through another module) is included once, and compile errors
inside one are reported as `module "<label>" line N`.

```ts
const prelude = kernelModule({
  label: "sim prelude",
  bindings: { params: { uniform: SIM_PARAMS } },
  wgsl: "fn cellIndex(c: vec3i) -> u32 { ... params.dims ... }",
});
const tiles = kernelModule({ label: "tiles", uses: [prelude, bucketListModule(numTiles)], wgsl: "..." });

const p2g = defineKernel(device, { label: "p2g", workgroupSize: 256, uses: [tiles], bindings: { accum: ... }, body: "..." });
p2g.bind({ params, accum, ...buckets.listResources });   // module bindings are typed into bind
```

`bucketListModule(numBuckets)` is `bucketListWgsl` as a module, bound with
`Buckets.listResources`. `kernelWgsl(spec)` returns a spec's generated WGSL without a device.

## Bit-identical results across GPUs

Loom shares GPU-generated chunks between peers on different GPUs and merges them as a
CRDT, which only works if every peer computes the same bytes. Float shader math does not
promise that: two equivalent P2G kernels in Tide differed by up to 4 units at 2^-20 on one
machine, from float-op fusion alone, and vendors differ in more than fusion. Integer math
does promise it: integer `+`, `*`, shifts and `dot` are exact, and integer addition is
associative and commutative, so neither the shader compiler nor the order atomics land in
can change a result. What the kit offers, from the smallest promise to the largest:

- **`GpuDigest`** (`digest.ts`): a 64-bit digest of a storage buffer's u32 words, two
  dispatches, no atomics. Each word's term is a position-keyed `pcgHash` mix, the combine is
  64-bit addition, so no workgroup schedule can change the bits, and `digestHost` computes the
  same digest on the CPU (verified exactly, with 1 to 256 workgroups). Use it to compare a
  result across machines with 16 hex characters, or on the GPU to skip a readback.
- **Fixed point** (`fixed.ts`): `toFixed(v) = i32(round(clamp(v) * scale))` with round half
  to even and a power-of-two scale (exact in f32, so identical everywhere given the same
  f32), `fromFixed`, `atomicAddFixed` (native i32 `atomicAdd`, several times cheaper than
  `atomicAddF32`'s compare-exchange loop under contention), and `GpuFixedSum`, a two-pass
  sum of quantized terms. `atomicAddF32` stays exact per add but its result depends on the
  order the adds happened in, which changes run to run: use it when you need the float's full
  range and don't need reproducibility; prefer fixed point whenever the magnitude is bounded
  (Tide's P2G: 2^20, |sum| < 2048, 1e-6 resolution) and the sum must be the same twice.
  Sums wrap modulo 2^32 (identically everywhere, but wrong): `fixedCapacity` gives the term
  budget, and the clamp keeps one wild term from wrapping a sum.
- **`Buckets` `sorted: true`**: the count pass hands out ranks with atomics, so a bucket's
  items come in a different order each run. The option adds one dispatch that sorts each
  bucket's index list (bitonic, in workgroup memory, up to 2048 items; a slower n² ranking
  beyond). On 2.8M items it costs 0.19 ms at 1000 items per bucket on top of 0.045 ms of
  bucketing, so it's for kernels that must consume a bucket in a fixed order, not for every
  frame. A stable counting sort in the count pass itself was not cheap: it needs either a
  buckets × workgroups offset table or one workgroup scan per distinct key per workgroup.
- **Integer inference** (`quant.ts`): symmetric per-output-channel int8 weights, int8
  activations packed four per u32, i32 accumulation, gemmlowp-style requantization
  (multiplier + right shift, computed in emulated 64-bit integer arithmetic in WGSL), bias in
  accumulator units, activations as 256-entry int8 tables built once on the CPU. `qlinear`,
  `qconv2d` (NCHW packed, 3×3 and 1×1, zero padding, groups 1) and `qlut` are `defineKernel`
  specs verified against `qlinearHost`/`qconv2dHost` with tolerance zero, and bit-identical
  across workgroup sizes and dispatch shapes. The file header spells out every rounding so a
  second implementation can match it. The float work (`quantizeWeightsPerChannel`,
  `calibrateActivationScale`, `requantParams`, `quantizeBias`, `siluLut`) runs once and its
  outputs are model data to ship and hash, not something peers recompute (JS `Math.exp` is
  not specified to the last ulp).
  - Throughput, untiled direct kernels, RTX 5000 Ada (`npm run bench:quant`, paired A/B
    against an f32 twin of the same structure): 3×3 64→64 at 128×128, int8 0.146 ms vs f32
    0.173 ms (0.84×, 4.1 TMAC/s); 3×3 192→192 at 64×64, 0.325 vs 0.444 ms (0.73×); 1×1
    64→64 at 128×128, equal at 0.023 ms. Integer inference is not slower than float here;
    both are far from the card's peak, so tiling is the next lever for either.
- **The probe**: `npm run test:gpu` runs `test/gpu/determinism.test.ts`, which pushes seeded
  inputs through the digest, the fixed sum, `qlinear` and `qconv2d`, prints each result's
  digest, and compares against `bench/determinism-golden.json` when the adapter has an
  entry (every case must also match its CPU reference, which is the real ground truth).
  `DETERMINISM_UPDATE=1` records the adapter. `npm run determinism:chrome` runs the same
  cases in the system Chrome through the puppeteer runner, and `bench/determinism.html`
  can be opened on any device through the Vite dev server (a phone on the LAN) to add it.
  So far Dawn in Node and Chrome on the RTX 5000 Ada agree on every digest.

### Testing without a GPU

`webgpu-compute-kit/testing` is the mock `GPUDevice` the kit's own unit tests use:
`createMockDevice()` records dispatches (with the buffers bound at each), bind groups,
pipelines and `writeBuffer`s, and supports `defineKernel`. `installWebGpuConstants()` adds the
`GPUBufferUsage`/`GPUMapMode`/`GPUShaderStage` globals plain Node lacks.

## What's *not* here

Anything that requires knowing what the GPU work actually represents: a graph walk, an op
registry, shape inference, a model format. Each consuming project owns its own dispatch
loop and decides what `resourceKey`/label strings mean.

## Using it locally

No registry package yet — consume it as a local checkout:

```json
{
  "dependencies": {
    "webgpu-compute-kit": "file:../webgpu-compute-kit"
  }
}
```

## Development

```bash
npm install
npm run test        # typecheck + vitest (uses test/mock-gpu.ts — no real GPU needed)
npm run test:gpu    # the WGSL on a real GPU, in Node (Dawn)
npm run bench:poisson   # GridPoissonSolver timing + accuracy, in Node
npm run build        # vite build -> dist/index.js

# or, via Docker:
docker compose run --rm test
```

`test/mock-gpu.ts` is a minimal fake `GPUDevice` for exercising structural logic (pool
reuse, generation-slot gating, dispatch wiring, profiler bookkeeping) without a real GPU —
it doesn't compute anything, so it can't verify numeric correctness. That is `npm run
test:gpu`, on a real GPU.
