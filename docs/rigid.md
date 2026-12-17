# Rigid bodies, contact, destruction

The physics behind Loom's solid world: bodies that fall, stack, slide and get
knocked loose; a character walking on rocks that move; rounds that shove grass and chip stone; and
toward a generic destruction system. Loom keeps the colliders and the gameplay queries
(`src/physics`); the solvers live here, beside fire, liquid and heat, so one stack schedules them.

## The pieces and where each runs

| piece | method | runs on | why there |
|---|---|---|---|
| dynamics | AVBD (Giles, Diaz, Yuksel 2025) | reference: TS (here); big piles: WGSL, one dispatch per colour; the player's island: WASM | AVBD is the first rigid solver built for GPU parallelism without giving up stacking or mass ratios; gameplay needs the player's island the same frame, no readback |
| contact, analytic pairs | collide's manifolds: sphere, box, capsule, convex hull against each other and against static boxes, planes, height fields, meshes; at most 4 points, stable feature ids (the warm-start keys) | WASM (wasm-compute-kit `collide`, branch `collide`) | real face contact: a 20-stack stands at 10 iterations, where sample spheres let it collapse |
| contact, fields | sample spheres against signed distance, both ways per pair (any pair with a field shape; any body against a static that is only a field) | GPU (embarrassingly parallel); WASM for the island | Loom's solids are distance programs already (rocks, oak wood); fragments are fields too |
| broad phase | collide's two 4-wide BVHs, speculative (each collider's box grows by \|v h\| + margin); fields enter as their bounding sphere, as sensors; pairs sorted (lower id, higher id) | WASM (collide) | 7x sweep and prune at 2000 bodies; the GPU port still needs Buckets / LBVH in webgpu-compute-kit |
| colouring | greedy, id order (reference); Jones-Plassmann / incremental (GPU) | webgpu-compute-kit | deterministic order is the contract between ports |
| fracture | field ∩ Voronoi cell per fragment, bond graph, stress solve | WASM (the bond graph's solve is a sparse SPD system: wasm-compute-kit's LU) | |
| materials | density, E, nu, tensile strength, K_IC per lithology and wood | here (one table) | |

## Contract (what the ports reproduce)

1. Collide at the step's start poses: candidate pairs from the broad phase in (lower id, higher id)
   order (never the broad phase's own order), then the static world body by body in id-insertion
   order. Contacts with a normal from b toward a, two Frisvad tangents, anchors in each body's frame,
   the rows' starting values. Keys: `a|b|<sample>` for samples, `a|b|c<feature>` for manifolds
   (`a|s<static>|...` against the static world). Warm start by key: lambda x alpha gamma, k x gamma;
   a contact that stuck keeps its friction anchors (static friction without drift) while they are
   still within margin / 2 of the contact (a rolling body sticks too, but its contact moves over it).
   The normal row acts on the cores: each surface point moved in by its rounding (a sphere's or
   capsule's radius, a sample's radius) with the radii subtracted from the gap -- a rolling ball's
   surface point climbs r (1 - cos(w h)) per step, its centre does not (on surface points a ball
   rolling at 2 m/s sank 2.7 mm a step, through the ground in a second).
2. Colour dynamic bodies greedily in id order over shared contacts.
3. Inertial target y = x + h v + h^2 g; initial guess with the gravity share the body felt last step.
4. `iterations` x (bodies by colour, then id: one 6x6 LDL^T solve each; then every contact's dual
   update). Friction is the Coulomb disc, not a box. A sliding pair stiffens the step by k x the clamp's
   scale; the normal row keeps k when apart (proximal term).
5. v, w from the step's displacement.

Defaults: 10 iterations, alpha 0.99, gamma 0.99, beta 1e6 per kg of effective mass per metre, a new
contact's k = its effective mass / h^2. (k0 = 1 kg-scaled, beta 1e5 let a 10-stack's bottom
contact sink past half a box in 10 iterations, where sample-vs-SDF flips its normal and the boxes
pass through each other.)

Collision module (wasm-compute-kit `collide`): `RigidWorld` builds a `CollisionWorld` in its
constructor with `loadCollideSync()` (233 kB, embedded; a host that would rather not compile on its
main thread awaits `loadRigid()` first). Bodies mirror into it on `add`/`remove` (and bodies pushed
to `bodies` directly are picked up at the next step); `statics` with a `shape` (`groundPlane`,
`staticPlane`, `staticBox`, `staticHeightfield`, or any StaticField given a `shape`) become STATIC
colliders; their `sdf` still serves field bodies. A plane is a 20 km box. Numbers (2026-10-23,
in-process old vs new, machine at load ~30):

| | sample spheres + SAP (480c387) | collide |
|---|---|---|
| 10-stack, 10 iterations: asleep at / deepest / top drift (x, y) | 0.60 s / 0.09 mm / (-1.2, -0.4) mm | 0.60 s / 0.28 mm / (0.0, -2.1) mm |
| 10-stack, 20 iterations | 0.55 s / 0.03 mm / (1.2, -0.2) mm | 0.55 s / 0.04 mm / (0.0, -0.3) mm |
| 20-stack, 10 iterations | collapses (top 0.99 m down) | asleep at 1.02 s / 0.49 mm |
| 20-stack, 20 iterations | never sleeps / 0.39 mm | asleep at 0.62 s / 0.23 mm |
| slide at mu 0.1 on 20 degrees (s / expected) | 1.0083 | 1.0083 (field incline and analytic plane) |
| broad phase, 2000 boxes in 40 x 10 x 40 m moving 1 m/s | SAP 9-12 ms | 1.3-1.6 ms (sensor spheres; 3.5-4.4 ms with box manifolds) |
| 500 boxes dropped in a grid: ms per step | 413-632 | 59-126 |

### Convex-hull bodies (hull.ts)

`hullProps(points, {samples?, maxVertices?})` hulls any point cloud (mesh vertices, scan points)
with collide's quickhull and measures it exactly (volume, centroid, inertia tensor by tetrahedra),
on its principal axes; `hullPropsFromField(dist, min, max, {res?, ...})` hulls a field's zero set.
Both return plain numbers (`HullProps`, worker-friendly) in fieldProps' frame convention
(source = R b + com); `shapeFromHull(P, s)` assembles at any scale (`kind: "hull"`). A hull has an
exact sdf (closest point on the polytope outside, the largest plane distance inside) and samples on
its vertices, edges and faces. At most `maxVertices` (64) are kept: the support vertices along a
Fibonacci sphere of directions, re-hulled.

Contacts: a hull against an analytic shape or analytic static takes collide's manifold **plus**
its own samples (both ways) farther than 15% of its radius from the manifold's points (keys
`|x`). A manifold is the support feature along one normal: a rock landing on a corner gets that
corner and not the next one its spin swings down within the step, and a rock tipping over another's
ridge meets a face the patch was clipped to. Against fields (terrain, placed rocks, field bodies)
it is the sample path both ways. Contacts are made within margin + (|v| + |w| r) h per body
(spin counts: a tumbling rock's corners outrun its centre). `RigidWorld.hullContacts` switches
("manifold+samples" default, "manifold", "samples") for experiments.

Pile of 48 rock hulls dropped from up to 5 m (2026-10-23, true overlap from collide's EPA on a
mirror of the poses, two seeds):

| hull pair contacts | ms / step | deepest overlap | 95th percentile of steps |
|---|---|---|---|
| manifold only | 1.4-1.5 | 92-180 mm | 44-124 mm |
| samples only (as fields) | 4.6-4.7 | 155-186 mm (edges pass through: vertex samples cannot see edge-edge) | 155-166 mm |
| manifold + off-patch samples | 4.4-6.7 | 31-58 mm | 7-24 mm, 0.7 mm at rest |
| (the same rocks as field bodies, samples) | 6-9 | not comparable (no hull to measure against) | ground: 1.4-5.9 mm deepest |

A hull is convex where the rock is not. Rock-like fields hulled at res 32 with 64 vertices (the
hull over the field = air the hull calls rock; the field outside the hull = rock it drops):

| rock (radius) | hull over the field, max / mean | field outside the hull, max / mean |
|---|---|---|
| noisy ellipsoid (1.26 m) | 37 / 1.4 mm | 71 / 17 mm |
| crag with a dent (1.16 m) | 242 / 0.4 mm (the dent is bridged) | 10 / 3.6 mm |
| three lumps, smooth union (0.98 m) | 153 / 8.5 mm | 40 / 8.9 mm |

128 vertices halves the dropped part (38, 9, 21 mm max); concavities need a compound of hulls
(collide has none yet).

## Status

- [x] TS reference: sphere, box, capsule; static fields; tests (rest, 10-stack, 1000:1 mass ratio,
      stick at mu 0.6 on 20 degrees, slide at g (sin - mu cos) within 2%).
- [x] Host API: forces, impulses, island sleeping (the 10-stack at 10 iterations now settles and
      sleeps); field shapes from any distance function (`fieldProps` measures -- a worker can -- and
      `shapeFromProps` places at any scale).
- [x] Broad phase and analytic contact on wasm-compute-kit's collide (branch `rigid-collide`):
      manifolds for sphere / box / capsule pairs and static boxes, planes, height fields, meshes;
      the normal row on cores (rolling balls stay up); tests (stacks on manifolds, capsule on box,
      analytic slope within 2%, height field, pair sets vs brute force, bitwise determinism).
- [x] Convex-hull bodies (hull.ts): from points or a field's zero set, exact mass properties, any
      scale; manifolds + off-patch samples between analytic shapes, samples against fields; tests
      (tumbling hull sleeps, box-hull 10-stack, rock-hull stack, pile of 50, on a terrain field and
      under a field rock, determinism).
- [ ] Compound hulls (convex decomposition of a concave rock; a compound shape in collide).
- [ ] Open in the reference: edge-edge contact between samples (Macklin et al. 2020, edge-SDF local
      optimisation); contact reduction; a baked narrow-band grid for costly fields; field shapes as
      collide hulls in the broad phase (tighter than the bounding sphere); trimesh helper with an sdf.
- [ ] WGSL port, parity against the reference; GPU broad phase in webgpu-compute-kit.
- [ ] WASM island solver in wasm-compute-kit (bitwise vs the TS reference's arithmetic).
- [x] Loom: loose rocks static until struck, then bodies shaped
      by their own program; stood on, carried, loaded, pushed; rounds with momentum, stone hard to
      them down to their calibre; a rider is carried and thrown off.
- [ ] Loom: rounds into the GPU grass at person size; a grip limit for riders; an owner per rock for
      multiplayer.
- [ ] Destruction: fragments as parent field ∩ Voronoi cell; bonds; stress from impacts; the
      material table.
