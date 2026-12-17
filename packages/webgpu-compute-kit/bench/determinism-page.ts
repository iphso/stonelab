// The determinism probe in a browser: open bench/determinism.html through the Vite dev
// server (bench/determinism-chrome.mjs does, in Chrome on the real GPU; a phone can open the
// same URL on the LAN). Publishes { adapter, cases } as window.__benchResult.

import { requestComputeDevice } from "../src/device.js";
import { adapterName, runDeterminismCases } from "./determinism-cases.js";

declare global {
  interface Window {
    __benchResult?: unknown;
    __benchFatal?: string;
  }
}

const out = document.getElementById("out")!;
try {
  const { device, adapter } = await requestComputeDevice({ onUncapturedError: (e) => { throw new Error(e.message); } });
  const name = adapterName(adapter, /iphone|ipad/i.test(navigator.userAgent) ? "ios" : /android/i.test(navigator.userAgent) ? "android" : "chrome");
  const cases = await runDeterminismCases(device);
  out.textContent = [`determinism probe on ${name}`, ...cases.map((c) => `  ${c.name.padEnd(40)} ${c.gpu}${c.gpu === c.expected ? "" : `  <- DIFFERS FROM CPU (${c.expected})`}`)].join("\n");
  window.__benchResult = { adapter: name, cases };
} catch (e) {
  out.textContent = `failed: ${(e as Error).message}`;
  window.__benchFatal = (e as Error).message;
}
