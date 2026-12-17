# wasm-compute-kit

CPU compute in WebAssembly, for the work WebGPU is the wrong tool for:

- direct sparse factorizations
- small and medium dense blocks
- branchy per-item loops that don't fill a GPU

This kit is the CPU sibling of [webgpu-compute-kit](../webgpu-compute-kit) and follows the same contract: **every kernel is checked against a plain-TS reference**. Here the check is *bitwise*, so turning a kernel on can never change a result. It only changes how long the result takes.

The kernels are Rust compiled to `wasm32` + `simd128`. On top of them sits a thin TS layer: a loader, a heap, and drivers like `FrontFactor`.

```
your solver (TS)          symbolic analysis, scheduling -- cheap, solver-specific
  wasm-compute-kit (TS)   loader, Heap/Scratch, Multifrontal, FrontFactor
your solver (Python)      numpy/scipy code, natively or under Pyodide
  wck (python/wck)        GridLU, GridSolver: the kernels via ctypes (native), else kernels.wasm (wasmtime, Pyodide)
    kernels (Rust)        grid analysis + multifrontal factor/solve, lu_front, extend_add, front_pack
                          -> wasm32 + simd128, and native x86_64 (SSE2): the same bits
```

## Python: one solver for native runs and the browser

`python/wck` puts the kernels under Python two ways: natively (the crate built as a shared
library, called through ctypes) and as the same `kernels.wasm` the TS side embeds, which
is checked in (`python/wck/_kernels_wasm.py`) and runs under Pyodide or, on CPython without
the native library, under `wasmtime` (`pip install wasmtime`; `WCK_BACKEND=wasm` forces it).
So `import wck` works from a fresh clone with no Rust toolchain. The arithmetic is the bitwise contract below on both
targets (f64x2 on wasm simd128 and on SSE2), so a Python program that does its sparse
solves through `wck` makes the same factorizations in a batch run and in a browser tab:

```python
import wck
lu = wck.GridLU(A, cell_i, cell_j, ni, nj, periodic_j=False)   # scipy CSC + the cell of each unknown
x = lu.factor(A).solve(b)                                      # raises wck.PivotError (no pivot in a front)
gs = wck.GridSolver(cell_i, cell_j, ni, nj)                    # repeated solves on one grid
x = gs.solve(A, b)
```

- **GridLU:** the whole solver behind one handle (`kernels/src/grid.rs`). It runs the nested-dissection analysis of StoneLab's `frontal.ts` (same tree, same entry order), then the resident multifrontal.
  - Separators are as wide as the pattern's reach (`lu.sep`): one cell for a five-point stencil (frontal.ts's tree), two for a stencil two cells wide, which one-cell lines would not separate (6-12x the flops on StoneLab's SST flow Jacobian).
  - Natively, factor and solve run on `WCK_THREADS` threads: independent subtrees side by side, then the large top fronts' trailing updates split by rows. The bits do not depend on the thread count, and match the single-threaded wasm.
- **GridSolver:** keeps analyses per pattern.
  - A pattern contained in a kept one reuses it, with the missing entries as explicit zeros. scipy drops the zeros a Newton step happens to produce, so a "fixed" Jacobian's pattern wanders from step to step.
  - A new pattern that is close to the last one is analysed as their union.
  - Kept analyses share a global memory budget (`wck.BUDGET_BYTES`, 192 MB). Past it an analysis leaves the cache, but a factorization a caller holds stays valid until released (`wck.release_all()` frees them all; a solve on a released one raises).
  - A front without a pivot falls back to scipy's SuperLU.
- **Not bitwise end to end:** numpy's own `exp`/`log` and scipy's BLAS differ between native and wasm builds, so a whole program agrees to round-off (about 1e-8 relative on StoneLab's coupled EHD + spray runs) rather than bit for bit. The solver itself matches bitwise: `python/tests/cases.py` prints the same hashes natively and under Pyodide.
- **First user:** StoneLab's `stonelab.gridsolve`. Every grid solve of the spray CFD and the corona goes through it, including when that Python runs in the browser under Pyodide.

Build: `scripts/build.sh` also builds the native library (Docker, bullseye glibc) into
`python/wck/libwck_kernels.so` (optional: faster, and threaded with `WCK_THREADS`) and embeds
the wasm as `python/wck/_kernels_wasm.py`.
Test: `python3 -m pytest python/tests`.

## Use

**A sparse direct solve, resident** (the main entry point): give it the assembly tree from your
symbolic analysis once per sparsity pattern, then factor and solve as often as the values change.
The tree, the contribution blocks in flight and the factors all stay in linear memory, and the
triangular solves run there too.

```ts
import { kernelsSupported, loadKernelsSync, Multifrontal } from "wasm-compute-kit";

const K = loadKernelsSync();                          // per thread
const mf = new Multifrontal(K, tree);                 // tree: FrontalTree (fronts in assembly postorder)
mf.factor(vals, tiny);                                // throws NoPivotError { front, column }
const x = mf.solve(b);                                // as often as you like
mf.dispose();                                         // or let GC do it (FinalizationRegistry)
```

**Parallel factorization** (e.g. StoneLab's `parfrontal.ts`):
- Each worker builds the same tree without `vars` and runs its task's postorder range with
  `factorRange(a, b, vals, tiny, ext, exports)`.
- The coordinator installs the returned ranges with `beginImport()` + `importFactors()`, then
  solves resident.

**One front at a time:** `FrontFactor.factor(m, k, entOff, vals, kids, ...)`. It's simpler to
plug in, but it copies every contribution block in and out.

**Loading.**
- The binary is embedded as base64 (`src/kernels.wasm.ts`), so it arrives with a plain import. There's nothing to fetch and no bundler plugin to configure, and it inlines into a single-file worker or artifact page.
- `loadKernelsSync()` is for workers and Node. Each worker in a pool instantiates its own copy before its first task.
- `loadKernels()` compiles off-thread, for a page's main thread.

**Memory.** One instance per thread, with its own linear memory. Memory is never shared: pages that aren't cross-origin isolated have no `SharedArrayBuffer`, so pools move data by transfer.

**The heap.**
- `Heap.f64` and `Heap.i32` are views of all of memory. Take them *after* the last call that may allocate, because a memory grow detaches older views.
- `Scratch` is one growable block carved into regions per call. Factoring thousands of fronts allocates once.

## Kernels

| export | what | used by |
|---|---|---|
| `wck_mf_*` | resident multifrontal: tree upload, `factor_range` (assembly + LU + packing per front, contribution blocks kept in memory), `put/take_contrib` (pool tasks), `solve` (forward/back over the tree) | `Multifrontal` |
| `wck_lu_front` | partial-pivot LU of a front's own `k` of `m` columns, pivots among own rows, blocked (NB = 32), register-blocked 4-row / 2-row rank updates | `FrontFactor.factor`, `FrontFactor.luFront` |
| `wck_scatter_add` | `F[off[t]] += v[t]` in order | front assembly |
| `wck_extend_add` | child contribution block into a parent front | front assembly |
| `wck_front_pack` | U \| L21 packed + Schur complement out of a factored front | `FrontFactor.factor` |

`reference.ts` holds the plain-TS reference for each one. The references double as the fallback where WebAssembly SIMD is missing.

## The bitwise contract (how to write a kernel)

These rules are what make "turn it on and nothing changes" true:

1. **Lanes stay independent.** SIMD only computes, per element, the same scalar op the reference does. There's no horizontal reduction and no reassociation.
2. **No FMA.** relaxed-simd is never enabled, and wasm has no other fused op. `a - f*b` rounds the product, then the difference, exactly like JS.
3. **Same sequence per element.** Loop nests can be turned inside out for register blocking: `rank_update_*` keeps 8–16 output columns in registers across all `t`. The operations applied to any one element must still come in the reference's order.
4. **Same skips.** The reference skips a zero multiplier (`if (f === 0) continue`), so the kernel does too. Skipping decides the sign of a zero result: `-0 - (+0) = -0` but `-0 - (-0) = +0`.
5. **Same comparisons.** Write `!(amax > tiny)`, not `amax <= tiny`, so a NaN pivot fails the same way.
6. **Errors are return codes, never panics.** `panic = abort` traps the instance.
7. **Bump `wck_abi` when an export changes.** The loader refuses a stale binary.

Check every kernel two ways: a Rust unit test against a scalar loop (`cargo test`, run natively), and a vitest comparing it bitwise with the TS reference on random cases (zeros, negative zeros, NaN pivots).

## Build

```
npm run build:wasm     # docker compose run build-wasm (rust:1.86, wasm32 + simd128), then embed -> src/kernels.wasm.ts
npm test               # tsc + vitest: bitwise parity against reference.ts
docker compose run --rm test-native   # cargo test (scalar paths, same arithmetic)
```

No host Rust is needed. `src/kernels.wasm.ts` is checked in, so consumers don't need Docker either.

## Numbers

In the tables below, "per-front" means `FrontFactor` and "resident" means `Multifrontal`.

| a coupled spray + corona case A, end to end, Node, serial | time |
|---|---|
| TS | 49.6 s |
| wasm per-front | 19.5 s |
| wasm resident | 14.7 s |

All three give identical outputs. Resident is faster because the per-front copies and the TS
solves are gone, and the spray stage's own solves get faster too.

### Before the resident engine

A coupled EHD + spray run in StoneLab (`@stonelab/physics` ehd + spray). The front LU is 78% of a run on the TS kernel.

| | TS kernel | wasm kernel |
|---|---|---|
| corona Newton Jacobian, n = 36,345, one factorization (Node, serial) | 530 ms | 108 ms, bitwise equal |
| case A, end to end, Node serial | 50.9 s | 19.5 s, identical outputs |
| case A, Chrome, 6-worker pool | 33.8 s | 21.8 s, identical outputs |
| a larger case B, Chrome, 6-worker pool | 60.4 s | 36.9 s, identical outputs |

`lu_front` runs at about 14 GFlop/s on the larger fronts (one core, f64x2, no FMA). What's left of the factorization is mostly moving data: zeroing fronts and copying contribution blocks in and out of linear memory.

| a coupled spray + corona case C, StoneLab Python, end to end | SuperLU | wck |
|---|---|---|
| native CPython | 41 s | 27.8 s (SSE2) |
| Node + Pyodide | 79 s | 53 s |

## Collision: `wasm-compute-kit/collide`

A second, separate module (`collide/`, ~300 kB, its own wasm) for game-style collision
detection. It covers the collision half of Rapier/parry: shapes, broad phase, contact
manifolds, scene queries and a character controller. It is built for a big shared world: an MMO
zone, with a server and its clients running the same binary.

```ts
import { CollisionWorld, STATIC, QUERY_ONLY } from "wasm-compute-kit/collide";

const w = new CollisionWorld(undefined, zoneCentre);             // f64 world; trees are f32 around zoneCentre
const rock = w.trimesh(verts, tris), crate = w.cuboid(0.5, 0.5, 0.5);  // shapes are shared by id
w.add(w.heightfield(nx, nz, dx, dz, heights), corner, { flags: STATIC });
w.add(rock, pose, { flags: STATIC, scale: 2.4 });                // one library mesh, any number of sizes
const h = w.add(crate, [x, y, z, qx, qy, qz, qw], { mem: 1, filter: ~0 });
w.setPoses(handles, poses, disps);                               // batched; disps stretch fat boxes
w.update();                                                      // pairs, manifolds, events
w.contacts(); w.events();                                        // flat arrays
w.castRays(rays, filter, "blocked");                             // 100k line-of-sight checks, one call
w.castRays(rays, { groups, skip, skipOffsets });                 // per-ray groups and skip lists
w.castRaysAll(rays, 8);                                          // every collider along each ray, by t
w.projectPoints(points);                                         // signed: inside closed meshes < 0
w.intersectAabbs(boxes);                                         // area of interest, CSR
w.moveCharacters(players, desired);                              // slide, climb limit, autostep, snap
```

**Pieces.**
- **Shapes:** ball, cuboid, capsule, convex hull (quickhull; can be rounded), height field
  (NaN cells are holes), triangle mesh (its own BVH). `convexData(s)` returns a hull's vertices, face planes and loops, and
  its exact mass properties (volume, centroid, inertia tensor).
- **Colliders:** a generational arena. A handle is one JS number, `gen * 2^32 + index`.
  Colliders have interaction groups and flags: `STATIC`, `SENSOR`, `DISABLED`, and `QUERY_ONLY`
  (pairs only with sensors, so characters among props cost nothing in the narrow phase).
- **Scaled instances:** each collider carries a scale of its shape (`add(..., { scale })`,
  `setScale`), so one library mesh or hull serves every placed copy. Boxes, sharp hulls, height
  fields and meshes take any per-axis scale; balls and rounded hulls uniform ones; capsules
  x = z. Bounds, rays, overlaps, manifolds, casts, projection, characters and `massProps` all
  see the scaled shape, and scale 1 is the unscaled path bit for bit. A stand-in for Loom's
  rocky biome (464 rocks over 24 library meshes, 830k triangles placed) holds 3.9 MB instead
  of 73 MB as baked copies.
- **Broad phase:** two 4-wide BVHs, one static and one moving. Each node tests 4 child boxes with
  one simd128 compare. Bounds are f32 relative to the world origin, rounded outward. A fat box
  re-enters the tree only after leaving its margin. Refit is one reverse pass. New colliders
  wait in a short list that queries scan; once more than 32 wait, `update` inserts them into
  the tree (down the child that grows least), and it rebuilds (binned SAH) for a batch over 1/8
  of the tree or when the SAH cost degrades. `rebuild()` forces it, e.g. after streaming in a
  region before the next update. Pairs persist, and a pair's manifold is reused while neither
  pose changes.
  A fat box always holds the tight box grown by the contact prediction, so every pair within
  prediction is in the pair list. `pairs()` hands the list out (sensor pairs too) for a host
  with its own narrow phase, such as an SDF solver.
- **Speculative contacts** (`speculative(true)`, off by default): a collider's `disp` in
  `setPoses` widens its pairs' contact distance by |disp|, so a solver gets contacts before
  bodies that are closing that fast touch.
- **Narrow phase:** GJK/EPA in the relative frame (poses 1000 km out keep full precision). Box-box
  uses SAT and clipping; everything else gets the GJK normal, then the support features are
  clipped. At most 4 points, with stable feature ids. Composites are handled per triangle.
- **Queries:** closest ray, line-of-sight early-out, every hit along a ray (`castRaysAll`: one
  per collider, the N nearest, sorted by t: penetration, or walking past thin features), box
  and exact-shape overlap, shape cast (conservative advancement; resting contacts that separate
  are ignored per triangle), and point projection. Ray batches take per-ray interaction groups
  (rays of every size class in one call) and skip lists, for every ray or per ray (CSR).
  Batches are traced in Morton order of their origins.
- **Convex hull rays:** past 40 faces through a BVH over the hull's face polygons (0.35 us at
  1000 faces, against 3.5 us for the plane test); below that, the plane test, which is cheaper there.
- **Signed distance:** `projectPoints` is negative inside a convex collider, below a height
  field, and behind a triangle mesh by its angle-weighted pseudo-normals (face, edge or vertex
  fan, at the collider's scale): exact inside / outside for closed meshes. Vertices are welded
  by position, so UV seams don't open a mesh. `solid` makes an inside point its own projection.
- **Determinism:** no FMA and no platform libm, and work runs in a fixed order. `selftest(1)`
  hashes every output bit of a mixed scene. The native cargo test and the wasm vitest both check
  it against `SELFTEST_1`.

**Numbers.** `npm run bench:collide` (RAPIER_DIR for the comparison). The zone is 2 km, with
100k static props, 10k capsule players, and a floor. Both engines ran in one Node 20 process, on a
machine at load ~20 from other jobs, so absolute times are inflated for both.

| per tick | collide | rapier3d-simd-compat 0.21 |
|---|---|---|
| frame update: 10k moved, 12.7k pairs, manifolds | 21 ms | 73 ms |
| 100k rays, closest hit + normal | 80 ms | 517 ms |
| 100k rays, line of sight | 57 ms | 350 ms (no any-hit query) |
| 10k 10 m box queries | 24 ms (14 ms batched) | 46 ms |
| 10k character moves (slide, step, snap) | 34 ms | 308 ms |
| build: 100k props + 10k players | 372 ms | 1113 ms |

Hit counts agree to 1 in 100k: f32 vs f64 at a grazing hit.

`npx vite-node bench/collide-gaps.ts` measures what Loom's integration asked for (one Node
process, relative numbers):

| | before | now |
|---|---|---|
| 464 rocks, 24 library meshes, 830k tris: wasm memory | 117 MB (baked copies) | 4.5 MB (shared + scale); 77 MB baked |
| convex hull ray, 124 / 508 / 1020 faces | 0.63 / 2.0 / 3.5 us | 0.26 / 0.32 / 0.35 us |
| 2000 rays, 4 size classes: one call vs one per class | 1.53 ms | 1.16 ms (10k rays, 8 classes: 7.3 vs 6.4 ms) |

GJK ray casting on the support function (conservative advancement, hill-climbing support)
was the other candidate for hulls: 4.4 us at 124 faces, 11 us at 1020, slower than both.

**Build.** Run `npm run build:collide` (Docker, then embed into `src/collide/collide.wasm.ts`).
Native tests: `docker compose run --rm collide-test`. Native timing:
`docker compose run --rm collide-run zone`.

**Not yet.**
- No internal-edge (ghost contact) correction on meshes and height fields.
- Contacts against terrain aren't reduced across triangles.
- Shape casts are translation only.
- No compound shapes.
- Characters moved in one batch see each other only through fat boxes, until the next refit.
- Rays against triangle meshes and height fields are surface hits (`solid` doesn't apply);
  inside / outside comes from `projectPoints`.

## Whole-body IK: `wasm-compute-kit/ik`

Differential IK for game skeletons in its own crate (`ik/`, ~150 kB wasm, embedded as
`src/ik/ik.wasm.ts`): the method of [frax.ik](https://github.com/StanfordASL/frax) (one small QP
per step, ElastiQP's always-feasible problem class) rebuilt without JAX, for three.js rigs.

- **Joints**: hinge, hinge + twist (elbow/forearm), ball (twist range + elliptic swing cone off
  bind), free root (hips: 3 rotations + 3 translations). Limits are measured off the bind pose.
- **Tasks** (weighted least squares): point, orientation, pose, aim at a point / along a direction,
  and `rel` (a point of one bone meets a point of another, optionally with a relative rotation):
  two hands on one weapon. A posture term eases the IK offset back to the animation.
- **Constraints** (elastic inequalities, L1-relaxed only when they conflict): joint limits, sphere
  pairs for self-contact, planes (floor, wall) against masked spheres. Rows are screened in only
  near their bound.
- **Step**: P = sum w^2 J'J + posture, Marquardt damping that adapts (x8 on a rejected step, /3 on an
  accepted one), the QP solved through its box dual (projected Newton on the predicted active set),
  a two-entry filter for acceptance (exact-penalty merit, or less cost for a hair of violation).
- **Frames**: the offset persists, so one step per frame tracks moving targets.

```ts
import { IkBody, IkSkeleton, loadIk } from "wasm-compute-kit/ik";
const skel = new IkSkeleton(await loadIk(), parents, bindQuats, joints, spheres, pairs);
const body = new IkBody(skel);
// each frame, after the mixer:
body.locals.set(animatedLocals);            // 7 per bone: px py pz qx qy qz qw
body.pose(rHand, gripPos, gripQuat);        // targets in base's space (keep it near the character)
body.rel(rHand, secondGripInRHand, lHand, palmInLHand);
body.aimAt(head, [0, 0, 1], lookTarget);
body.plane([0, 1, 0], groundY, FEET);
const out = body.solve(1);                  // 7 per joint, for skel.jointBones[j]
```

Build/test: `scripts/build-ik.sh` (Docker, no network); `scripts/ik-cargo.sh test --release`
(native tests: finite-difference Jacobians, KKT, reach, knee/limit, unreachable targets,
self-contact, two-handed hold, tracking); `npx vitest run test/ik.test.ts`; benches
`scripts/ik-cargo.sh run --release --example bench` and `npx vite-node bench/ik.ts`.

Numbers (fixture humanoid: 53 bones, 20 joints, 57 dof; lead hand pose + two-handed `rel` + head
aim, full body adds both feet + floor; 9 spheres / 12 pairs; moving targets, 1 step per frame):

| scene               | native   | wasm (TS API, Node 20) | lead hand worst error |
|---------------------|----------|------------------------|-----------------------|
| upper body, 1 step  | 26 us    | 33 us                  | 0.1 mm                |
| full body, 1 step   | 28 us    | 35 us                  | 0.1 mm                |
| full body, 2 steps  | 55 us    | 69 us                  | 0.1 mm                |

Native stage split (full body): dense Cholesky 12 us, assembly 8 us, QP 5 us, merit 2 us, FK 0.4 us.
Next levers: factor only the dofs some task touches (an upper-body solve doesn't need the legs in
P), and tree-sparse (leaves-first) factorization when no `rel` couples two branches.

## Next

- **Per-particle kernels** (charging, drift, wall tests). Bitwise parity with JS `Math.exp`/`pow` isn't possible because JS math functions are implementation-defined. These kernels need a tolerance contract and their own reference.
