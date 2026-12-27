// Node-side benchmark runner: drives a real Chrome on the real GPU and collects a result
// the page publishes. Browser-agnostic plumbing only -- each project supplies its own
// benchmark page (built on the kit's `measureGpu`) and its own CLI.
//
// Needs `puppeteer-core` (an optional peer dependency; it uses the system Chrome and
// downloads nothing).
//
// Why a visible (but off-screen) window: on Linux, headless Chrome only offers WebGPU
// through SwiftShader, a CPU emulation that says nothing about GPU performance. A normal
// window on the desktop's display gets the hardware adapter. The window is placed off
// screen; the page must not depend on requestAnimationFrame (drive frames directly and
// pace on `device.queue.onSubmittedWorkDone()`).

import { existsSync } from "node:fs";

const CHROME_CANDIDATES = [
  "/usr/bin/google-chrome",
  "/usr/bin/google-chrome-stable",
  "/usr/bin/chromium",
  "/usr/bin/chromium-browser",
  "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
  "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe",
];

export function findChrome() {
  if (process.env.CHROME_PATH) return process.env.CHROME_PATH;
  const found = CHROME_CANDIDATES.find((p) => existsSync(p));
  if (!found) throw new Error("No Chrome found; set CHROME_PATH.");
  return found;
}

/** Adapter identity as the page sees it: { vendor, architecture, device, description, software }. */
export async function describeAdapter(page) {
  return page.evaluate(async () => {
    const adapter = await navigator.gpu?.requestAdapter({ powerPreference: "high-performance" });
    if (!adapter) return null;
    const { vendor, architecture, device, description } = adapter.info;
    return { vendor, architecture, device, description, software: /swiftshader/i.test(`${vendor} ${architecture} ${description}`) };
  });
}

/**
 * Launches Chrome with WebGPU on the hardware adapter.
 * @param {{ executablePath?: string, headless?: boolean, allowSoftware?: boolean, args?: string[], probeUrl?: string }} [options]
 *   `probeUrl` must be a secure-context page (e.g. the dev server) for the adapter check.
 * @returns {Promise<{ browser: import("puppeteer-core").Browser, adapter: object | null }>}
 */
export async function launchGpuBrowser(options = {}) {
  const { default: puppeteer } = await import("puppeteer-core");
  const headless = options.headless ?? (process.platform === "linux" && !process.env.DISPLAY && !process.env.WAYLAND_DISPLAY);
  const browser = await puppeteer.launch({
    executablePath: options.executablePath ?? findChrome(),
    headless,
    defaultViewport: null,
    // One waitForFunction is one protocol call, so the default (180 s) cut off long runs before
    // their own timeouts.
    protocolTimeout: 3_600_000,
    args: [
      "--enable-unsafe-webgpu",
      // ANGLE on Vulkan too: with WebGPU on Vulkan but Chrome's compositor on GL, sharing a canvas
      // between them fails on some drivers (NVIDIA 580, Chrome 144) and every page that draws loses
      // its device with a misleading VK_ERROR_OUT_OF_DEVICE_MEMORY.
      "--enable-features=Vulkan,DefaultANGLEVulkan,VulkanFromANGLE",
      "--ignore-gpu-blocklist",
      // Keep timers and rendering at full speed even though the window is never focused.
      "--disable-background-timer-throttling",
      "--disable-renderer-backgrounding",
      "--disable-backgrounding-occluded-windows",
      "--window-position=-4000,0",
      "--window-size=1280,800",
      ...(options.args ?? []),
    ],
  });
  let adapter = null;
  if (options.probeUrl) {
    const page = await browser.newPage();
    await page.goto(options.probeUrl);
    adapter = await describeAdapter(page);
    await page.close();
    if (!adapter) {
      await browser.close();
      throw new Error("Chrome started, but WebGPU has no adapter.");
    }
    if (adapter.software && !options.allowSoftware) {
      await browser.close();
      throw new Error(
        "WebGPU is running on SwiftShader (CPU emulation) -- timings would be meaningless. " +
          (headless ? "Headless Chrome on Linux has no hardware WebGPU; run with a DISPLAY." : "Check the GPU driver / Vulkan setup."),
      );
    }
  }
  return { browser, adapter };
}

/**
 * Opens `url` and waits for the page to set `window[resultGlobal]` (an object; `{ error }`
 * for a failure). Console lines are forwarded to `onLog`; uncaught page errors fail the run.
 * @returns {Promise<any>}
 */
export async function runBenchPage(browser, url, { resultGlobal = "__benchResult", timeoutMs = 600_000, onLog = (line) => console.log(line) } = {}) {
  const page = await browser.newPage();
  const errors = [];
  page.on("console", (msg) => onLog(`[page ${msg.type()}] ${msg.text()}`));
  page.on("pageerror", (err) => errors.push(err));
  try {
    await page.goto(url);
    await page.waitForFunction((name) => window[name] !== undefined || window.__benchFatal !== undefined, { timeout: timeoutMs, polling: 250 }, resultGlobal);
    if (errors.length > 0) throw errors[0];
    const result = await page.evaluate((name) => window[name] ?? { error: String(window.__benchFatal) }, resultGlobal);
    if (result && typeof result === "object" && "error" in result) throw new Error(`benchmark page failed: ${result.error}`);
    return result;
  } finally {
    await page.close();
  }
}
