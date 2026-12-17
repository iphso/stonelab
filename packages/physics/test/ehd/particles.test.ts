/** tests/test_ehd_particles.py on the port, plus the coupled march against the Python march's seed spread. */
import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { AxiElectrostatics, AxiGrid, gradedFaces } from "../../src/ehd/electrostatics";
import { PipeFlow, MU_AIR } from "../../src/ehd/flow";
import { cunningham, fieldChargeStep, pauthenierSaturation, Rng, trackPeriod, uniformInlet } from "../../src/ehd/particles";
import { marchSection, wireTubeSection } from "../../src/ehd/section";

const EPS0 = 8.8541878128e-12, E = 1.602176634e-19;

function emptyCell(R = 0.05, L = 0.5) {
  const g = new AxiGrid(gradedFaces(0, R, [], 1e-3, 2.5e-3), Float64Array.from({ length: 21 }, (_, k) => L * k / 20), true);
  return { g, es: new AxiElectrostatics(g, []), zero: new Float64Array(g.n) };
}

describe("charged droplets", () => {
  // The Python test (tests/test_ehd_particles.py) asserts q == approx(q_s t / (t + tau), rel=0.05), but
  // pytest.approx's default abs=1e-12 dwarfs these 1e-15 C charges, so it passes for any value: the
  // function actually returns 3.90 / 6.28 / 30.0 times that, because the diffusion-charging term is
  // explicit and unbounded over a step this long. What IS exact is the field part, so: the port must
  // reproduce the reference function, and the result must bound the exact field-charging value.
  it("charging step reproduces stonelab.ehd_particles.field_charge_step", async () => {
    const a = 5e-6, Ef = 3e5, n = 1e14, mu = 2e-4;
    const qs = pauthenierSaturation(a, Ef), tau = 4 * EPS0 / (n * E * mu);
    const py = [8.665094607097225e-16, 7.665929923158449e-15, 6.666765239219674e-14];
    [0.1 * tau, tau, 10 * tau].forEach((t, k) => {
      const q = fieldChargeStep(a, 0, Ef, n, mu, 1, t);
      expect(Math.abs(q / py[k] - 1)).toBeLessThan(1e-12);
      expect(q).toBeGreaterThanOrEqual(qs * t / (t + tau) * (1 - 1e-12));
    });
  });

  it("well-mixed: a uniform inlet stays uniform and turbulence alone deposits < 1%", async () => {
    const R = 0.05, { es, zero } = emptyCell(R, 0.5);
    const flow = new PipeFlow(2, R);
    const p = uniformInlet([5e-6], [1], 40000, flow, new Rng(0));
    const res = trackPeriod(es, { Er: zero, Ez: zero, rhoIon: zero }, p, flow, 2e-4, 1, 1, { settle: false });
    expect(res.stalled).toBe(0);
    expect(res.wallNumber[0]).toBeLessThan(0.01);
    const hist = (r: Float64Array) => { const h = new Float64Array(8); for (const x of r) h[Math.min(7, Math.floor(x / R * 8))]++; return h; };
    const hin = hist(p.r), hout = hist(res.exiting.r);
    // exit vs entrance per radial bin, within 4 sigma of the counting noise of both samples
    // (a fixed 6%, as in the Python test, fails ~1 seed in 10 in the centre bin of ~750 parcels)
    for (let b = 0; b < 8; b++) expect(Math.abs(hout[b] - hin[b])).toBeLessThan(4 * Math.sqrt(hin[b] + hout[b]));
  }, 120_000);

  it("Deutsch-Anderson limit for uniform drift with strong mixing", async () => {
    const R = 0.05, L = 2, U = 2, { es, zero } = emptyCell(R, L);
    const a = 5e-6, q0 = 4.1e-17, Ef = 2e5;
    const w = q0 * Ef * cunningham(a) / (6 * Math.PI * MU_AIR * a);
    const flow = new PipeFlow(U, R);
    const p = uniformInlet([a], [1], 20000, flow, new Rng(1), [q0]);
    const res = trackPeriod(es, { Er: new Float64Array(zero.length).fill(Ef), Ez: zero, rhoIon: zero }, p, flow, 2e-4, 1, 1, { settle: false });
    expect(w * R / flow.Dt(R / 2)).toBeLessThan(1);
    expect(Math.abs(res.wallNumber[0] - (1 - Math.exp(-2 * w * L / (R * U))))).toBeLessThan(0.03);
  }, 120_000);

  it("coupled march on a wire-in-tube section lands inside the Python march's seed spread", async () => {
    const ref = JSON.parse(readFileSync(new URL("fixtures/march_wiretube.json", import.meta.url), "utf8"));
    const S = ref.section;
    const t0 = performance.now();
    const r = await marchSection(wireTubeSection({ R: S.R, wireRadius: S.wire_radius, period: S.period, nPeriods: S.n_periods,
      voltage: S.voltage, mobility: S.mobility }), ref.polarity, ref.U, ref.radii, ref.conc, { nPerClass: 1000, couplingIters: 2, seed: 0 });
    const ms = performance.now() - t0;
    const runs = ref.runs as { collected: number[]; currents: number[]; no_mist: number; seconds: number }[];
    console.log(`TS march ${(ms / 1e3).toFixed(1)} s (py ${runs[0].seconds.toFixed(1)} s): collected ${Array.from(r.collectedFrac, x => x.toFixed(4))} ` +
      `currents ${r.currentPerPeriod.map(c => (c * 1e6).toFixed(3))} uA; py collected ${runs.map(x => x.collected.map(c => c.toFixed(3)).join("/")).join(" | ")}`);
    expect(r.currentNoMist).toBeCloseTo(runs[0].no_mist, 12);
    for (let c = 0; c < 3; c++) {
      const v = runs.map(x => x.collected[c]), mean = v.reduce((a, b) => a + b) / v.length;
      const sd = Math.sqrt(v.reduce((a, b) => a + (b - mean) ** 2, 0) / (v.length - 1));
      expect(Math.abs(r.collectedFrac[c] - mean)).toBeLessThan(4 * sd + 0.01);
    }
    const c0 = runs.map(x => x.currents[0]), m0 = c0.reduce((a, b) => a + b) / c0.length;
    expect(Math.abs(r.currentPerPeriod[0] / m0 - 1)).toBeLessThan(0.05);
  }, 600_000);
});
