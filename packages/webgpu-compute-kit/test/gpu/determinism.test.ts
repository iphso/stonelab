import { readFileSync, writeFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { expect, it } from "vitest";
import { requestComputeDevice } from "../../src/device.js";
import { nvidiaGpuName } from "../../bench/node-gpu.mjs";
import { adapterName, formatDeterminism, runDeterminismCases, type Golden } from "../../bench/determinism-cases.js";

// The cross-machine determinism probe (bench/determinism-cases.ts). Every case must match
// its CPU reference; when bench/determinism-golden.json has an entry for this adapter it
// must match that too, and otherwise the digests are printed for comparing by hand.
// DETERMINISM_UPDATE=1 records this adapter's digests in the golden file.

const goldenPath = fileURLToPath(new URL("../../bench/determinism-golden.json", import.meta.url));

it("integer primitives give the recorded digests on this adapter", async () => {
  const { device, adapter } = await requestComputeDevice({ onUncapturedError: (e) => { throw new Error(e.message); } });
  const name = adapterName(adapter, "dawn-node", nvidiaGpuName());
  const cases = await runDeterminismCases(device);
  let golden: Golden | null = null;
  try {
    golden = JSON.parse(readFileSync(goldenPath, "utf8")) as Golden;
  } catch {
    golden = null;
  }
  const { lines, ok, known } = formatDeterminism(name, cases, golden);
  console.log(lines.join("\n"));
  if (process.env.DETERMINISM_UPDATE) {
    const next: Golden = golden ?? { expected: {}, adapters: {} };
    for (const c of cases) next.expected[c.name] = c.expected;
    next.adapters[name] = { date: new Date().toISOString().slice(0, 10), digests: Object.fromEntries(cases.map((c) => [c.name, c.gpu])) };
    writeFileSync(goldenPath, JSON.stringify(next, null, 2) + "\n");
    console.log(`recorded ${name} in ${goldenPath}`);
  }
  for (const c of cases) expect(c.gpu, c.name).toBe(c.expected);
  if (known) expect(ok, lines.join("\n")).toBe(true);
});
