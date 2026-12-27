import { describe, expect, it } from "vitest";
import { TRAWLER, Vessel } from "@stonelab/physics/rigid/vessel";
import { shipMeshes, setRigidMotion } from "../../src/geometry/ship.js";
import { MeshScene, ShipSet, prepareMesh } from "../../src/pathtrace/mesh.js";
import type { Mesh } from "../../src/geometry/mesh.js";

const vessel = new Vessel(TRAWLER);
const ship = shipMeshes(vessel, 90);

/** Each triangle's face normal against its vertices' normals (the winding agrees with the shading). */
function windingAgrees(m: Mesh): number {
  let ok = 0;
  const P = m.positions, N = m.normals, I = m.indices;
  for (let t = 0; t < I.length; t += 3) {
    const [a, b, c] = [I[t]!, I[t + 1]!, I[t + 2]!];
    const e1 = [0, 1, 2].map((k) => P[3 * b + k]! - P[3 * a + k]!), e2 = [0, 1, 2].map((k) => P[3 * c + k]! - P[3 * a + k]!);
    const n = [e1[1]! * e2[2]! - e1[2]! * e2[1]!, e1[2]! * e2[0]! - e1[0]! * e2[2]!, e1[0]! * e2[1]! - e1[1]! * e2[0]!];
    const s = [a, b, c].reduce((acc, v) => acc + n[0]! * N[3 * v]! + n[1]! * N[3 * v + 1]! + n[2]! * N[3 * v + 2]!, 0);
    if (s > 0) ok++;
  }
  return ok / (I.length / 3);
}

describe("ship meshes", () => {
  it("are wound to face the way they shade", () => {
    for (const part of ["topsides", "bottom", "deck", "house"] as const) expect(windingAgrees(ship[part])).toBeGreaterThan(0.98);
  });

  it("follow the hull's lines: the topsides and bottom meet at the boot top, on the half-breadth", () => {
    const P = ship.bottom.positions;
    let worst = 0;
    for (let i = 0; i < P.length; i += 3) {
      const [x, y, z] = [P[i]!, P[i + 1]!, P[i + 2]!];
      if (Math.abs(x) > 19 || Math.abs(z) < 0.01) continue;
      // (float32 positions: a keel vertex reads a hair under the keel, where the breadth is 0)
      worst = Math.max(worst, Math.abs(Math.abs(z) - vessel.halfBreadth(x, Math.max(y, vessel.keelAt(x) + 1e-6))));
    }
    expect(worst).toBeLessThan(0.02);
    let topLo = Infinity, botHi = -Infinity;
    for (let i = 1; i < ship.topsides.positions.length; i += 3) topLo = Math.min(topLo, ship.topsides.positions[i]!);
    for (let i = 1; i < P.length; i += 3) botHi = Math.max(botHi, P[i]!);
    expect(topLo).toBeCloseTo(botHi, 5);
  });

  it("carry the rigid motion: a point's velocity is v + w x (p - cg)", () => {
    const m = shipMeshes(vessel, 30).house;
    const q = [0, Math.sin(0.3), 0, Math.cos(0.3)], v = [1, 0.5, -2], w = [0.1, -0.2, 0.05];
    setRigidMotion(m, vessel.cg, q, v, w);
    const M = m.motion!;
    const p = [m.positions[0]!, m.positions[1]!, m.positions[2]!];
    // the hull-frame velocity from the motion, turned to the world, against the world formula
    const vo = [M[0]! + M[4]! * p[2]! - M[5]! * p[1]!, M[1]! + M[5]! * p[0]! - M[3]! * p[2]!, M[2]! + M[3]! * p[1]! - M[4]! * p[0]!];
    const R = (u: number[]) => {
      const [x, y, z, s] = q as [number, number, number, number];
      const tx = 2 * (y * u[2]! - z * u[1]!), ty = 2 * (z * u[0]! - x * u[2]!), tz = 2 * (x * u[1]! - y * u[0]!);
      return [u[0]! + s * tx + (y * tz - z * ty), u[1]! + s * ty + (z * tx - x * tz), u[2]! + s * tz + (x * ty - y * tx)];
    };
    const r = R([p[0]! - vessel.cg[0], p[1]! - vessel.cg[1], p[2]! - vessel.cg[2]]);
    const want = [v[0]! + w[1]! * r[2]! - w[2]! * r[1]!, v[1]! + w[2]! * r[0]! - w[0]! * r[2]!, v[2]! + w[0]! * r[1]! - w[1]! * r[0]!];
    const got = R(vo);
    for (let k = 0; k < 3; k++) expect(got[k]!).toBeCloseTo(want[k]!, 4);
  });
});

describe("placement by quaternion", () => {
  it("a turn about y by quaternion packs as the same turn by yaw", () => {
    const b = prepareMesh(ship.gear, false);
    const a = (35 * Math.PI) / 180;
    const byYaw = MeshScene.assemble([{ built: b, at: [3, 1, -2], yaw: 35, params: [] }]);
    const byQuat = MeshScene.assemble([{ built: b, at: [3, 1, -2], yaw: 0, rot: [0, Math.sin(a / 2), 0, Math.cos(a / 2)], params: [] }]);
    for (let k = 0; k < byYaw.inst.length; k++) expect(byQuat.inst[k]!).toBeCloseTo(byYaw.inst[k]!, 4);
  });

  it("puts the ship's centre of gravity at the body's position", () => {
    const set = new ShipSet(shipMeshes(vessel, 30));
    const q = [0.1, 0.2, -0.05, Math.sqrt(1 - 0.01 - 0.04 - 0.0025)];
    const placed = set.place([50, 12, 20], q);
    const s = MeshScene.assemble(placed);
    // the first instance's world -> object rows take (50, 12, 20) to the cg
    const o = 12; // header: 3 vec4
    const rows = [0, 1, 2].map((r) => s.inst.slice(o + 4 * r, o + 4 * r + 4));
    const obj = rows.map((r) => r[0]! * 50 + r[1]! * 12 + r[2]! * 20 + r[3]!);
    for (let k = 0; k < 3; k++) expect(obj[k]!).toBeCloseTo(vessel.cg[k]!, 3);
    // topsides, bottom, deck, house, gear and the working deck's nets
    expect(placed.length).toBe(6);
  });
  it("puts its lamps where its meshes put them", () => {
    const set = new ShipSet(shipMeshes(vessel, 30));
    const q = [0.1, 0.2, -0.05, Math.sqrt(1 - 0.01 - 0.04 - 0.0025)];
    const lamps = set.lampsAt([50, 12, 20], q);
    expect(lamps.length).toBe(set.ship.lamps.length);
    expect(lamps.length).toBeGreaterThanOrEqual(6);
    // each lamp through the instance's world -> object rows lands back on its hull-frame position
    const s = MeshScene.assemble(set.place([50, 12, 20], q));
    const rows = [0, 1, 2].map((r) => s.inst.slice(12 + 4 * r, 12 + 4 * r + 4));
    lamps.forEach((l, i) => {
      const obj = rows.map((r) => r[0]! * l.at[0] + r[1]! * l.at[1] + r[2]! * l.at[2] + r[3]!);
      for (let k = 0; k < 3; k++) expect(obj[k]!).toBeCloseTo(set.ship.lamps[i]!.at[k]!, 3);
    });
  });
});
