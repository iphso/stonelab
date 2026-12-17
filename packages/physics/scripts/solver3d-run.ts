// Native runner for Solver3D (Node + Dawn):
//
//   npx vite-node scripts/solver3d-run.ts -- <config.json> <out-dir> [--gpu=auto|0|1] [--plugin=<module>[,<module>...]]
//
// --plugin: modules imported before the run is built, e.g. one that registers the body kinds the config's
// geometry.bodies name (src/solver3d/bodies.ts). Paths are relative to the working directory.
// Writes <out-dir>/config.json, outputs.json, fields.npz (layout: src/solver3d/output.ts) and
// log.txt. Exit code 0 on completion, 2 if the run diverged. Python launches this as a subprocess
// (stonelab.solver3d.run_solver3d).
import { mkdirSync, readFileSync, writeFileSync, appendFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { pathToFileURL } from "node:url";
import { execFileSync } from "node:child_process";
import { installNodeWebGpu, selectNvidiaGpu, describeNvidiaGpu, nvidiaGpuName } from "webgpu-compute-kit/node-gpu";
import { requestComputeDevice } from "webgpu-compute-kit";
import { runSolver3D } from "../src/solver3d/run.js";

const args = process.argv.slice(2).filter((a) => a !== "--");
const flags = Object.fromEntries(args.filter((a) => a.startsWith("--")).map((a) => a.slice(2).split("=") as [string, string]));
const [cfgPath, outDir] = args.filter((a) => !a.startsWith("--"));
if (!cfgPath || !outDir) {
  console.error("usage: solver3d-run.ts <config.json> <out-dir> [--gpu=auto|0|1] [--plugin=<module>[,<module>...]]");
  process.exit(1);
}
const plugins = (flags.plugin ?? "").split(",").filter(Boolean).map((p) => resolve(p));
for (const p of plugins) await import(pathToFileURL(p).href);
const config = JSON.parse(readFileSync(cfgPath, "utf8"));
mkdirSync(outDir, { recursive: true });
const logPath = join(outDir, "log.txt");
writeFileSync(logPath, "");
const log = (line: string) => {
  console.log(line);
  appendFileSync(logPath, line + "\n");
};

const gpuChoice = flags.gpu ?? config.gpu ?? "auto";
const { load } = await selectNvidiaGpu(gpuChoice === "auto" ? "auto" : Number(gpuChoice), 4096);
await installNodeWebGpu();
const { device } = await requestComputeDevice({
  raiseLimits: ["maxStorageBuffersPerShaderStage", "maxStorageBufferBindingSize", "maxBufferSize"],
  onUncapturedError: (e) => {
    log(`[webgpu] ${e.message}`);
    process.exitCode = 3;
  },
});
let gitSha: string | null = null;
try {
  gitSha = execFileSync("git", ["rev-parse", "HEAD"], { encoding: "utf8" }).trim();
} catch {}
const gpu = describeNvidiaGpu(load);
log(`solver3d on ${nvidiaGpuName() ?? "unknown GPU"}: ${gpu}`);
const res = await runSolver3D(device, config, { log });
const meta = { gitSha, plugins, gpu: nvidiaGpuName(), gpuPlacement: gpu, startedFrom: cfgPath, date: new Date().toISOString() };
writeFileSync(join(outDir, "config.json"), JSON.stringify({ ...res.config, run: meta }, null, 2));
writeFileSync(join(outDir, "outputs.json"), JSON.stringify(res.outputs, null, 1));
if (res.fields) writeFileSync(join(outDir, "fields.npz"), res.fields);
log(`done: ${res.outputs.status}, ${(res.outputs.runSeconds as number).toFixed(1)} s, ${(res.outputs.msPerStep as number).toFixed(2)} ms/step`);
device.destroy();
process.exit(res.outputs.status === "completed" ? (process.exitCode ?? 0) : 2);
