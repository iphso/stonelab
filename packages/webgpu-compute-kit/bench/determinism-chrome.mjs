#!/usr/bin/env node
// node bench/determinism-chrome.mjs [--update]
//
// Runs the determinism probe (bench/determinism-cases.ts) in the system Chrome on the
// hardware adapter, through the kit's puppeteer runner, and compares with
// bench/determinism-golden.json. Chrome and Dawn-in-Node may compile WGSL differently, so
// this is a second adapter entry on the same machine. --update records the result.

import { readFileSync, writeFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { createServer } from "vite";
import { launchGpuBrowser, runBenchPage } from "./runner.mjs";

const root = fileURLToPath(new URL("..", import.meta.url));
const goldenPath = `${root}bench/determinism-golden.json`;
const update = process.argv.includes("--update");

const server = await createServer({ root, logLevel: "warn", server: { port: 0, host: "127.0.0.1" } });
await server.listen();
const base = `http://127.0.0.1:${server.httpServer.address().port}`;

let browser;
let exitCode = 0;
try {
  ({ browser } = await launchGpuBrowser({ probeUrl: `${base}/bench/determinism.html?probe` }));
  const result = await runBenchPage(browser, `${base}/bench/determinism.html`, { onLog: () => {} });
  // Load the formatter through Vite's SSR so the .ts module needs no build.
  const { formatDeterminism } = await server.ssrLoadModule("/bench/determinism-cases.ts");
  let golden = null;
  try {
    golden = JSON.parse(readFileSync(goldenPath, "utf8"));
  } catch {}
  const { lines, ok } = formatDeterminism(result.adapter, result.cases, golden);
  console.log(lines.join("\n"));
  if (!ok) exitCode = 1;
  if (update) {
    const next = golden ?? { expected: {}, adapters: {} };
    for (const c of result.cases) next.expected[c.name] = c.expected;
    next.adapters[result.adapter] = { date: new Date().toISOString().slice(0, 10), digests: Object.fromEntries(result.cases.map((c) => [c.name, c.gpu])) };
    writeFileSync(goldenPath, JSON.stringify(next, null, 2) + "\n");
    console.log(`recorded ${result.adapter} in ${goldenPath}`);
  }
} finally {
  await browser?.close();
  await server.close();
}
process.exit(exitCode);
