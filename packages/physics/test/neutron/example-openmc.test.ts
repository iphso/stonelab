// The example blanket against OpenMC runs of the same model (validation/neutron_example/run.py; the committed
// fixture fixtures/example_openmc.json). The fixture checks always run; the transport checks need the example's
// neutpack ($STONELAB_DATA/blanket/example/neutpack/example_VITAMIN-J-175_hist64, made by the same pipeline) and skip without
// it. The GPU comparison (coupled n-gamma heating, TF-face fluence, spectra) is test/neutron/gpu/example-openmc.test.ts;
// the full table, scripts/neutron/example-openmc.ts -> validation/neutron_example/agreement.json.
import { existsSync, readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import {
  BlanketGeometry, DEFAULT_FILL, EXAMPLE_BLANKET, REGIONS, damageFromRates, damageRatesFromFlux, damageVolumes,
  parseDamageSidecar, parseNeutpack, plasmaRings, transportReference, type Neutpack,
} from "../../src/neutron/index.js";
import { dataPath } from "../data";

const fx = JSON.parse(readFileSync(new URL("./fixtures/example_openmc.json", import.meta.url), "utf8"));
const PACK = dataPath("blanket/example/neutpack/example_VITAMIN-J-175_hist64");
const SIDE = dataPath("blanket/example/damage_sidecar.json");
const idx = (r: string) => REGIONS.indexOf(r as (typeof REGIONS)[number]);
const eVtoMW = (fx.neutrons_per_s * 1.602176634e-19) / 1e6;

describe("example blanket OpenMC fixture", () => {
  it("was made from the current EXAMPLE_BLANKET (else rerun validation/neutron_example/run.sh)", () => {
    expect(fx.params).toEqual({ ...EXAMPLE_BLANKET });
    expect(fx.source_rings).toBe(plasmaRings(new BlanketGeometry()).R.length);
  });

  it("VV layer and tank-wall volumes match the OpenMC model's polygon offsets", () => {
    const v = damageVolumes(new BlanketGeometry());
    for (const k of ["fw", "vv_in", "vv_out", "tank"]) expect(Math.abs(v[k]! / fx.ce.damage[k].volume_cm3 - 1)).toBeLessThan(1e-6);
  });

  it("OpenMC's two runs agree with each other (TBR: neutron-only vs coupled n-gamma)", () => {
    const [a, sa] = fx.ce.TBR, [b, sb] = fx.coupled.TBR;
    expect(Math.abs(a - b) / Math.hypot(sa, sb)).toBeLessThan(4);
  });
});

describe.skipIf(!existsSync(`${PACK}/manifest.json`))("example blanket: CPU reference vs OpenMC", () => {
  const load = (): Neutpack => {
    const bin = readFileSync(`${PACK}/data.bin`);
    const p = parseNeutpack(JSON.parse(readFileSync(`${PACK}/manifest.json`, "utf8")), bin.buffer.slice(bin.byteOffset, bin.byteOffset + bin.byteLength));
    // local deposition, as OpenMC's heating-local
    return { ...p, cells: new Map([...p.cells].map(([k, c]) => [k, { ...c, photonFactor: 1 }])) };
  };
  const N = 20000;
  let t: ReturnType<typeof transportReference> | null = null;
  const run = () => (t ??= transportReference(load(), new BlanketGeometry(), N, { seed: 2024, batches: 20, photons: false }));

  // Not against fx.mg: OpenMC's multigroup-mode run on the raw library (no absorption-consistent weight out, no
  // deep-cell fill) lands 8% above its own CE run, so it is not a usable reference here (run.py step mg).
  it("TBR matches OpenMC CE", () => {
    const r = run();
    const m = r.batchTBR.reduce((a, b) => a + b, 0) / r.batchTBR.length;
    const se = Math.sqrt(r.batchTBR.reduce((a, b) => a + (b - m) ** 2, 0) / (r.batchTBR.length - 1) / r.batchTBR.length);
    const tb = r.tritium[idx("channel")]! + r.tritium[idx("blanket")]!;
    console.log(JSON.stringify({ tbr: tb, se, ce: fx.ce.TBR[0] }));
    expect(Math.abs(tb - fx.ce.TBR[0])).toBeLessThan(4 * Math.hypot(se, fx.ce.TBR[1]) + 0.005 * fx.ce.TBR[0]);
  }, 120_000);

  it("local heating per VV layer and the blanket matches OpenMC CE heating-local", () => {
    const r = run();
    const rel = Object.fromEntries(["fw", "vv_in", "channel", "be", "vv_out", "blanket"].map((k) => [k, (r.heatingEV[idx(k)]! * eVtoMW) / fx.ce.local_heating_MW[k][0] - 1]));
    console.log(JSON.stringify(rel));
    for (const v of Object.values(rel)) expect(Math.abs(v)).toBeLessThan(0.03);
  }, 120_000);

  it.skipIf(!existsSync(SIDE))("vessel dpa and He from the reference flux match OpenMC CE", () => {
    const r = run();
    const side = parseDamageSidecar(JSON.parse(readFileSync(SIDE, "utf8")));
    const rates = damageRatesFromFlux(r.flux, 175, side, DEFAULT_FILL);
    const d = damageFromRates(rates.dmgEV, rates.heAtoms, side, new BlanketGeometry(), fx.neutrons_per_s, DEFAULT_FILL);
    for (const k of ["fw", "vv_in", "vv_out"]) {
      const ce = fx.ce.damage[k];
      console.log(k, d.layers[k]!.dpaPerFpy / ce.dpa_per_FPY - 1, d.layers[k]!.heAppmPerFpy / ce.He_appm_per_FPY - 1);
      expect(Math.abs(d.layers[k]!.dpaPerFpy / ce.dpa_per_FPY - 1)).toBeLessThan(0.03);
      expect(Math.abs(d.layers[k]!.heAppmPerFpy / ce.He_appm_per_FPY - 1)).toBeLessThan(0.03);
    }
  }, 120_000);
});
