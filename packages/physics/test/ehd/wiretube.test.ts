/** Wire-in-tube cell against the Python reference, field by field (fixtures from make_fixtures.py). */
import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { solveCorona, solveStats } from "../../src/ehd/corona";
import { flowAroundEmitters, PipeFlow } from "../../src/ehd/flow";
import { wireTubeSection } from "../../src/ehd/section";

const fx = (name: string) => {
  const meta = JSON.parse(readFileSync(new URL(`fixtures/wiretube_${name}.json`, import.meta.url), "utf8"));
  const raw = readFileSync(new URL(`fixtures/wiretube_${name}.bin`, import.meta.url));
  const all = new Float64Array(raw.buffer, raw.byteOffset, raw.byteLength / 8), n = meta.nr * meta.nz;
  const f = (k: number) => all.subarray(k * n, (k + 1) * n);
  return { meta, phi: f(0), rho: f(1), ur: f(2), uz: f(3), Er: f(4), Ez: f(5) };
};
const relMax = (a: Float64Array, b: Float64Array) => {
  let num = 0, den = 0;
  for (let i = 0; i < a.length; i++) { num = Math.max(num, Math.abs(a[i] - b[i])); den = Math.max(den, Math.abs(b[i])); }
  return den > 0 ? num / den : num;
};

describe("wire-in-tube cell vs stonelab.ehd", () => {
  for (const name of ["neg30", "pos40"]) {
    it(name, async () => {
      const ref = fx(name), c = ref.meta.case;
      const { g, es } = wireTubeSection({ R: c.R, wireRadius: c.wire_radius, period: c.period, nPeriods: 1, voltage: c.V,
        mobility: ref.meta.mobility }).build();
      expect([g.nr, g.nz]).toEqual([ref.meta.nr, ref.meta.nz]);
      const flow = new PipeFlow(c.U, c.R);
      const gv = flowAroundEmitters(es, flow);
      expect(relMax(gv.ur, ref.ur)).toBeLessThan(1e-9);
      expect(relMax(gv.uz, ref.uz)).toBeLessThan(1e-9);
      const t0 = performance.now();
      const sol = await solveCorona(es, ref.meta.mobility, ref.meta.polarity, { gasVelocity: gv });
      const ms = performance.now() - t0;
      const dI = sol.currentWall / ref.meta.current_wall - 1;
      console.log(`${name}: I=${(sol.currentWall * 1e6).toFixed(4)} uA (py ${(ref.meta.current_wall * 1e6).toFixed(4)}, rel ${dI.toExponential(1)}) ` +
        `phi ${relMax(sol.phi, ref.phi).toExponential(1)} rho ${relMax(sol.rhoIon, ref.rho).toExponential(1)} ` +
        `${ms.toFixed(0)} ms (py ${(ref.meta.seconds * 1e3).toFixed(0)} ms) ${JSON.stringify(solveStats(es))}`);
      expect(sol.converged).toBe(true);
      expect(Math.abs(dI)).toBeLessThan(1e-6);
      expect(relMax(sol.phi, ref.phi)).toBeLessThan(1e-7);
      expect(relMax(sol.rhoIon, ref.rho)).toBeLessThan(1e-5);
      expect(relMax(sol.Er, ref.Er)).toBeLessThan(1e-6);
    }, 300_000);
  }
});
