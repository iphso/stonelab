// Every library pack against its own OpenMC CE run (runs/mgxs/<pack>/gate1.json):
// TBR and local-deposition heating, 2M histories each.
//   npx vite-node scripts/neutron-variants.ts
import { existsSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { installNodeWebGpu, selectNvidiaGpu } from "webgpu-compute-kit/node-gpu";
import { requestComputeDevice } from "webgpu-compute-kit";
import { BlanketGeometry, GpuTransport, parseNeutpack, REGIONS } from "../src/neutron/index.js";

await selectNvidiaGpu("auto");
await installNodeWebGpu();
if (!process.env.STONELAB_DATA) throw new Error("set STONELAB_DATA to the data root holding blanket/ (neutpacks and OpenMC runs)");
const root = `${process.env.STONELAB_DATA}/blanket`;
const { device } = await requestComputeDevice();
const rows: Record<string, unknown>[] = [];
for (const PK of readdirSync(`${root}/neutpack`).filter((d) => d.startsWith("VITAMIN-J-175_hist64")).sort()) {
  const gp = `${root}/runs/mgxs/${PK}/gate1.json`;
  if (!existsSync(gp)) continue;
  const gate = JSON.parse(readFileSync(gp, "utf8"));
  const bin = readFileSync(`${root}/neutpack/${PK}/data.bin`);
  const pack = parseNeutpack(JSON.parse(readFileSync(`${root}/neutpack/${PK}/manifest.json`, "utf8")), bin.buffer.slice(bin.byteOffset, bin.byteOffset + bin.byteLength));
  for (const c of pack.cells.values()) c.photonFactor = 1; // CE gate heating is local deposition
  const design = gate.design ?? {};
  const geom = new BlanketGeometry(Object.fromEntries(Object.entries(design).filter(([k]) => k !== "fw_material" && k !== "li6_pct")));
  const tr = new GpuTransport(device, pack, geom);
  const t = await tr.run(2_000_000, 5, undefined, false);
  tr.destroy();
  const tbr = t.tritium[REGIONS.indexOf("channel")]! + t.tritium[REGIONS.indexOf("blanket")]!;
  const S = 525e6 / (17.59 * 1.602176634e-13), eVtoMW = S * 1.602176634e-19 / 1e6;
  const worst = ["fw", "vv_in", "channel", "be", "vv_out", "blanket"].map((r) => {
    const g = t.heatingEV[REGIONS.indexOf(r as (typeof REGIONS)[number])]! * eVtoMW, c = gate.ce.heating_MW[r] as number;
    return { r, rel: g / c - 1 };
  }).sort((a, b) => Math.abs(b.rel) - Math.abs(a.rel))[0]!;
  rows.push({ pack: PK.replace("VITAMIN-J-175_hist64", "") || "base", gpuTBR: +tbr.toFixed(4), ceTBR: +gate.ce.TBR.toFixed(4), rel: +((tbr / gate.ce.TBR - 1) * 100).toFixed(2), worstHeat: `${worst.r} ${(worst.rel * 100).toFixed(1)}%` });
}
console.table(rows);
writeFileSync(`${root}/runs/variant_check.json`, JSON.stringify(rows, null, 1));
