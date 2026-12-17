// collide vs Rapier (0.21, SIMD build) on an MMO-shaped zone: many static props, thousands of
// moving players, a frame of line-of-sight / hitscan rays and area queries.
//   npx vite-node bench/collide.ts                       (collide only)
//   RAPIER_DIR=/path/with/node_modules npx vite-node bench/collide.ts
// Both run in this Node process, single thread. Rapier is driven the way a JS game would:
// kinematic bodies moved by setNextKinematicTranslation, then world.step(); one reused Ray.
import { createRequire } from "node:module";
import { CollisionWorld, QUERY_ONLY, STATIC } from "../src/collide";

const N_STATIC = +(process.env.N_STATIC ?? 100_000);
const N_MOVING = +(process.env.N_MOVING ?? 10_000);
const N_RAYS = +(process.env.N_RAYS ?? 100_000);
const N_AABB = +(process.env.N_AABB ?? 10_000);
const SIZE = +(process.env.SIZE ?? 2000);
const FRAMES = +(process.env.FRAMES ?? 60);

function rng(seed: number) {
  let s = seed >>> 0;
  return () => { s = (Math.imul(s, 1664525) + 1013904223) >>> 0; return s / 2 ** 32; };
}
const median = (a: number[]) => { const b = [...a].sort((x, y) => x - y); return b[b.length >> 1]!; };
const ms = (x: number) => x.toFixed(2).padStart(8) + " ms";

// the scene, shared by both engines
const r = rng(7);
const props: { p: number[]; h: number[]; ball: boolean }[] = [];
for (let i = 0; i < N_STATIC; i++) {
  const ball = i % 4 === 0;
  props.push({ p: [r() * SIZE, r() * 3, r() * SIZE], h: ball ? [0.3 + r()] : [0.2 + r() * 2, 0.2 + r() * 2, 0.2 + r() * 2], ball });
}
const players: number[][] = [];
for (let i = 0; i < N_MOVING; i++) players.push([r() * SIZE, 1, r() * SIZE]);
// per-frame random walks (precomputed so both engines get the same motion)
const walk: Float64Array[] = [];
{
  const p = players.map((x) => [...x]);
  for (let f = 0; f < FRAMES + 5; f++) {
    const a = new Float64Array(3 * N_MOVING);
    for (let i = 0; i < N_MOVING; i++) {
      p[i]![0]! += (r() - 0.5) * 0.2; p[i]![2]! += (r() - 0.5) * 0.2;
      a[3 * i] = p[i]![0]!; a[3 * i + 1] = p[i]![1]!; a[3 * i + 2] = p[i]![2]!;
    }
    walk.push(a);
  }
}
const rays = new Float64Array(7 * N_RAYS);
for (let k = 0; k < N_RAYS; k++) {
  const o = players[k % N_MOVING]!;
  const a = r() * Math.PI * 2, e = (r() - 0.5) * 0.3;
  rays.set([o[0]!, 1.6, o[2]!, Math.cos(a) * Math.cos(e), Math.sin(e), Math.sin(a) * Math.cos(e), 100], 7 * k);
}
const boxes = new Float64Array(6 * N_AABB);
for (let k = 0; k < N_AABB; k++) {
  const o = players[k % N_MOVING]!;
  boxes.set([o[0]! - 5, -1, o[2]! - 5, o[0]! + 5, 4, o[2]! + 5], 6 * k);
}

console.log(`zone ${SIZE} m: ${N_STATIC} static props, ${N_MOVING} moving players, ${N_RAYS} rays (100 m), ${N_AABB} 10 m box queries\n`);

// ------------------------------------------------------------------------------------------------
{
  let t0 = performance.now();
  const w = new CollisionWorld(undefined, [SIZE / 2, 0, SIZE / 2]);
  const ballS = new Map<number, number>();
  for (const s of props) {
    let sid: number;
    if (s.ball) { sid = ballS.get(s.h[0]!) ?? w.ball(s.h[0]!); ballS.set(s.h[0]!, sid); }
    else sid = w.cuboid(s.h[0]!, s.h[1]!, s.h[2]!);
    w.add(sid, s.p, { flags: STATIC });
  }
  w.add(w.cuboid(SIZE, 0.5, SIZE), [SIZE / 2, -0.5, SIZE / 2], { flags: STATIC });
  const cap = w.capsule(0.6, 0.35);
  const hs = players.map((p) => w.add(cap, p));
  w.update();
  const build = performance.now() - t0;

  const poses = new Float64Array(7 * N_MOVING);
  for (let i = 0; i < N_MOVING; i++) poses[7 * i + 6] = 1;
  const upd: number[] = [];
  for (let f = 0; f < FRAMES; f++) {
    const a = walk[f]!;
    for (let i = 0; i < N_MOVING; i++) { poses[7 * i] = a[3 * i]!; poses[7 * i + 1] = a[3 * i + 1]!; poses[7 * i + 2] = a[3 * i + 2]!; }
    t0 = performance.now();
    w.setPoses(hs, poses);
    w.update();
    upd.push(performance.now() - t0);
  }
  const st = w.stats();
  const out = new Float64Array(6 * N_RAYS);
  const ray: number[] = [], los: number[] = [], aab: number[] = [];
  let hits = 0, blocked = 0, found = 0;
  for (let rep = 0; rep < 5; rep++) {
    t0 = performance.now();
    w.castRays(rays, undefined, "solid", out);
    ray.push(performance.now() - t0);
    hits = 0; for (let k = 0; k < N_RAYS; k++) if (out[6 * k + 4]! >= 0) hits++;
    t0 = performance.now();
    w.castRays(rays, undefined, "blocked", out);
    los.push(performance.now() - t0);
    blocked = 0; for (let k = 0; k < N_RAYS; k++) if (out[6 * k]! === 0) blocked++;
    t0 = performance.now();
    found = 0;
    for (let k = 0; k < N_AABB; k++) found += w.intersectAabb(boxes.subarray(6 * k, 6 * k + 3), boxes.subarray(6 * k + 3, 6 * k + 6)).length;
    aab.push(performance.now() - t0);
  }
  const bat: number[] = [];
  let bfound = 0;
  for (let rep = 0; rep < 5; rep++) {
    t0 = performance.now();
    bfound = w.intersectAabbs(boxes).items.length;
    bat.push(performance.now() - t0);
  }
  console.log("collide (wasm, f64 poses)");
  console.log(`  build            ${ms(build)}`);
  console.log(`  frame update     ${ms(median(upd))}   (setPoses + broad/narrow; ${st.pairs} pairs, ${st.moved} moved, ${st.narrowRun} narrow run, ${st.contacts} contacts)`);
  console.log(`  rays closest     ${ms(median(ray))}   (${hits} hits)`);
  console.log(`  rays blocked     ${ms(median(los))}   (${blocked} blocked)`);
  console.log(`  aabb queries     ${ms(median(aab))}   (${found} found; one call each)`);
  console.log(`  aabb batched     ${ms(median(bat))}   (${bfound} found; one call, CSR)`);
  // characters: the same players as QUERY_ONLY colliders walked by the controller
  for (const h of hs) w.setFlags(h, QUERY_ONLY);
  w.update();
  const desired = new Float64Array(3 * N_MOVING);
  const cc: number[] = [], ccu: number[] = [];
  let grounded = 0;
  for (let f = 0; f < 20; f++) {
    for (let i = 0; i < N_MOVING; i++) { const a = (i * 2.399 + f * 0.05); desired[3 * i] = Math.cos(a) * 0.1; desired[3 * i + 1] = -0.05; desired[3 * i + 2] = Math.sin(a) * 0.1; }
    t0 = performance.now();
    const res = w.moveCharacters(hs, desired);
    cc.push(performance.now() - t0);
    t0 = performance.now();
    w.update();
    ccu.push(performance.now() - t0);
    grounded = 0; for (let i = 0; i < N_MOVING; i++) grounded += res[8 * i + 3]!;
  }
  console.log(`  characters move  ${ms(median(cc))}   (${N_MOVING} capsules, slide + step + snap; ${grounded} grounded)`);
  console.log(`  update after     ${ms(median(ccu))}   (QUERY_ONLY: ${w.stats().pairs} pairs, ${w.stats().contacts} contacts)`);
  w.dispose();
}

// ------------------------------------------------------------------------------------------------
if (process.env.RAPIER_DIR) {
  const req = createRequire(process.env.RAPIER_DIR + "/");
  const R = req("@dimforge/rapier3d-simd-compat");
  await R.init();
  let t0 = performance.now();
  const world = new R.World({ x: 0, y: 0, z: 0 });
  const ALL = R.ActiveCollisionTypes.ALL;
  for (const s of props) {
    const d = (s.ball ? R.ColliderDesc.ball(s.h[0]!) : R.ColliderDesc.cuboid(s.h[0]!, s.h[1]!, s.h[2]!)).setTranslation(s.p[0]!, s.p[1]!, s.p[2]!);
    world.createCollider(d);
  }
  world.createCollider(R.ColliderDesc.cuboid(SIZE, 0.5, SIZE).setTranslation(SIZE / 2, -0.5, SIZE / 2));
  const bodies = players.map((p) => {
    const b = world.createRigidBody(R.RigidBodyDesc.kinematicPositionBased().setTranslation(p[0]!, p[1]!, p[2]!));
    world.createCollider(R.ColliderDesc.capsule(0.6, 0.35).setActiveCollisionTypes(ALL), b);
    return b;
  });
  world.step();
  const build = performance.now() - t0;
  const upd: number[] = [];
  const v = { x: 0, y: 0, z: 0 };
  for (let f = 0; f < FRAMES; f++) {
    const a = walk[f]!;
    t0 = performance.now();
    for (let i = 0; i < N_MOVING; i++) { v.x = a[3 * i]!; v.y = a[3 * i + 1]!; v.z = a[3 * i + 2]!; bodies[i]!.setNextKinematicTranslation(v); }
    world.step();
    upd.push(performance.now() - t0);
  }
  let pairs = 0, contacts = 0;
  world.narrowPhase.contactPairsWith?.(bodies[0]!.collider(0), () => pairs++);
  world.forEachCollider?.(() => {});
  const ray = new R.Ray({ x: 0, y: 0, z: 0 }, { x: 1, y: 0, z: 0 });
  const rr: number[] = [], lr: number[] = [], ar: number[] = [];
  let hits = 0, blocked = 0, found = 0;
  for (let rep = 0; rep < 5; rep++) {
    t0 = performance.now();
    hits = 0;
    for (let k = 0; k < N_RAYS; k++) {
      ray.origin.x = rays[7 * k]!; ray.origin.y = rays[7 * k + 1]!; ray.origin.z = rays[7 * k + 2]!;
      ray.dir.x = rays[7 * k + 3]!; ray.dir.y = rays[7 * k + 4]!; ray.dir.z = rays[7 * k + 5]!;
      const h = world.castRayAndGetNormal(ray, 100, true);
      if (h) hits++;
    }
    rr.push(performance.now() - t0);
    t0 = performance.now();
    blocked = 0;
    for (let k = 0; k < N_RAYS; k++) {
      ray.origin.x = rays[7 * k]!; ray.origin.y = rays[7 * k + 1]!; ray.origin.z = rays[7 * k + 2]!;
      ray.dir.x = rays[7 * k + 3]!; ray.dir.y = rays[7 * k + 4]!; ray.dir.z = rays[7 * k + 5]!;
      if (world.castRay(ray, 100, true)) blocked++;
    }
    lr.push(performance.now() - t0);
    t0 = performance.now();
    found = 0;
    const c = { x: 0, y: 0, z: 0 }, he = { x: 5, y: 2.5, z: 5 };
    for (let k = 0; k < N_AABB; k++) {
      c.x = boxes[6 * k]! + 5; c.y = 1.5; c.z = boxes[6 * k + 2]! + 5;
      world.collidersWithAabbIntersectingAabb(c, he, () => { found++; return true; });
    }
    ar.push(performance.now() - t0);
  }
  void contacts;
  // characters: Rapier's KinematicCharacterController, one call per character
  const ctl = world.createCharacterController(0.01);
  ctl.enableAutostep(0.3, 0.2, false);
  ctl.enableSnapToGround(0.3);
  ctl.setMaxSlopeClimbAngle(Math.PI / 4);
  const cols = bodies.map((b: any) => b.collider(0));
  const cr: number[] = [];
  let rg = 0;
  const dv = { x: 0, y: 0, z: 0 };
  for (let f = 0; f < 20; f++) {
    t0 = performance.now();
    rg = 0;
    for (let i = 0; i < N_MOVING; i++) {
      const a = (i * 2.399 + f * 0.05);
      dv.x = Math.cos(a) * 0.1; dv.y = -0.05; dv.z = Math.sin(a) * 0.1;
      ctl.computeColliderMovement(cols[i], dv);
      const m = ctl.computedMovement();
      const p = bodies[i].translation();
      bodies[i].setNextKinematicTranslation({ x: p.x + m.x, y: p.y + m.y, z: p.z + m.z });
      if (ctl.computedGrounded()) rg++;
    }
    world.step();
    cr.push(performance.now() - t0);
  }
  console.log("\nrapier3d-simd-compat 0.21 (wasm, f32)");
  console.log(`  build            ${ms(build)}`);
  console.log(`  frame update     ${ms(median(upd))}   (setNextKinematicTranslation x ${N_MOVING} + step)`);
  console.log(`  rays closest     ${ms(median(rr))}   (${hits} hits; castRayAndGetNormal per ray)`);
  console.log(`  rays any         ${ms(median(lr))}   (${blocked} hit; castRay per ray -- Rapier has no early-out any-hit)`);
  console.log(`  aabb queries     ${ms(median(ar))}   (${found} found)`);
  console.log(`  characters move  ${ms(median(cr))}   (computeColliderMovement x ${N_MOVING} + step; ${rg} grounded)`);
}
