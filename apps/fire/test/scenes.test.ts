import { describe, expect, it } from "vitest";
import { SCENES, type Scene } from "../src/scenes.js";
import { DEFAULT_PARAMS, MAX_EMITTERS } from "@stonelab/physics/fire/solver";

const size: [number, number, number] = [2, 3, 2];

describe("scenes", () => {
  for (const [key, scene] of Object.entries(SCENES) as [string, Scene][]) {
    it(`${key}: emitters fit the box and the solver`, () => {
      const box = scene.domain ?? size;
      const emitters = [...scene.emitters(box), ...(scene.bursts ? [scene.bursts.make(box)].flat().map((b) => b.emitter) : [])];
      const fuel = scene.fuel?.(box) ?? {};
      const beds = fuel.beds ?? [];
      const objects = scene.objects?.(box) ?? [];
      const burnable = objects.filter((o) => o.mode !== "solid").length;
      expect(emitters.length + beds.length + (fuel.deposits?.length ?? 0) + burnable, "something burns").toBeGreaterThan(0);
      for (const o of objects) {
        o.position.forEach((p, i) => {
          expect(p - o.size / 2, `${o.name} inside the box`).toBeGreaterThanOrEqual(-1e-6);
          expect(p + o.size / 2).toBeLessThanOrEqual(box[i]! + 1e-6);
        });
        expect(o.mesh.indices.length % 3).toBe(0);
      }
      for (const d of fuel.deposits ?? []) {
        d.center.forEach((c, i) => {
          expect(c).toBeGreaterThanOrEqual(0);
          expect(c).toBeLessThan(box[i]!);
        });
        if (d.shape === "stick") expect((d.radius ?? 0) * (d.halfLength ?? 0), "stick size").toBeGreaterThan(0);
        else expect(d.load ?? 1).toBeGreaterThan(0);
      }
      for (const b of beds) {
        // (the world has no edges -- a bed can reach past the starting window -- but where it is
        // lit has to be inside it)
        const at = b.ignite?.center ?? b.center;
        if (b.ignite || !b.halfExtents) {
          expect(at[0]).toBeGreaterThan(0);
          expect(at[0]).toBeLessThan(box[0]);
          expect(at[1]).toBeGreaterThan(0);
          expect(at[1]).toBeLessThan(box[2]);
        }
        expect(b.load ?? 1).toBeGreaterThan(0);
        if (b.ignite) expect(b.ignite.temperature).toBeGreaterThan(DEFAULT_PARAMS.pyrolysisTemperature);
      }
      expect(emitters.length).toBeLessThanOrEqual(MAX_EMITTERS);
      for (const e of emitters) {
        e.position.forEach((p, i) => {
          expect(p).toBeGreaterThan(0);
          expect(p).toBeLessThan(box[i]!);
        });
        if (e.fuel > 0) expect(e.temperature).toBeGreaterThan(DEFAULT_PARAMS.ignition); // (a smoke-only lobe, e.g. a dust ring, may be cool)
      }
      for (const k of Object.keys(scene.params ?? {})) expect(k in DEFAULT_PARAMS, k).toBe(true);
    });
  }
});
