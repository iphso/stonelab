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
        // (an unrotated object's own extent on each axis: a slab is `size` across but thin; else its bounding cube)
        const flat = o.rotation.every((r) => r === 0);
        const ext = [0, 1, 2].map((i) => {
          let lo = Infinity, hi = -Infinity;
          for (let k = i; k < o.mesh.positions.length; k += 3) { lo = Math.min(lo, o.mesh.positions[k]!); hi = Math.max(hi, o.mesh.positions[k]!); }
          return hi - lo;
        });
        // (the mesh may be in its own units: `size` is its largest extent in metres)
        const half = (i: number) => (flat ? (o.size * ext[i]!) / Math.max(...ext) : o.size) / 2;
        o.position.forEach((p, i) => {
          expect(p - half(i), `${o.name} inside the box`).toBeGreaterThanOrEqual(-1e-6);
          expect(p + half(i), `${o.name} inside the box`).toBeLessThanOrEqual(box[i]! + 1e-6);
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
      // (a burst's lobes start at their delays and age out after their lives, so the solver holds only those
      // live at once, on top of the scene's own)
      const own = scene.emitters(box).length;
      const lobes = scene.bursts ? [scene.bursts.make(box)].flat() : [];
      const live = (t: number) => lobes.filter((b) => (b.delay ?? 0) <= t && t < (b.delay ?? 0) + b.life).length;
      const peak = Math.max(0, ...lobes.map((b) => live(b.delay ?? 0)));
      expect(own + peak, "emitters live at once").toBeLessThanOrEqual(MAX_EMITTERS);
      // (when each burst lobe starts; the scene's own emitters burn from the start)
      const starts = [...scene.emitters(box).map(() => 0), ...lobes.map((b) => b.delay ?? 0)];
      const ends = [...scene.emitters(box).map(() => Infinity), ...lobes.map((b) => (b.delay ?? 0) + b.life)];
      for (const [k, e] of emitters.entries()) {
        e.position.forEach((p, i) => {
          expect(p).toBeGreaterThan(0);
          expect(p).toBeLessThan(box[i]!);
        });
        // (fuel is lit: by its own heat, or as an unlit mix by a hot lobe still live once it is there. A smoke-only lobe, e.g. a dust ring, may be cool)
        if (e.fuel > 0) expect(emitters.some((h, j) => h.temperature > DEFAULT_PARAMS.ignition && (j === k || ends[j]! > starts[k]!)), `fuel emitter ${k} is lit`).toBe(true);
      }
      for (const k of Object.keys(scene.params ?? {})) expect(k in DEFAULT_PARAMS, k).toBe(true);
    });
  }
});
