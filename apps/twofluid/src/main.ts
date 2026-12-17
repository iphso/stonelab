import { attachOrbitControls, configureCanvas, OrbitCamera, PipelineCache, requestComputeDevice } from "webgpu-compute-kit";
import { boxParticles, Nozzle, TwoFluidSolver, type TwoFluidParams } from "../../../packages/physics/src/twofluid/index.js";
import { Renderer } from "./render.js";

/** A scene: grid, parameters, initial water, and an optional nozzle. `res` scales the grid. */
interface Scene {
  label: string;
  blurb: string;
  build(res: number): { dims: [number, number, number]; h: number; params: Partial<TwoFluidParams>; init(sim: TwoFluidSolver): void; nozzle?: Nozzle; airScale: number };
}

const even = (x: number) => Math.max(8, 2 * Math.round(x / 2));

const SCENES: Record<string, Scene> = {
  jet: {
    label: "Pulsed jet",
    blurb: "A 6 m/s ± 35 % round water jet, pulsed at 12 Hz, into still air. Each pulse makes a cap that spreads into a sheet and breaks into spray (white: dispersed, φ < 0.3).",
    build(res) {
      const n = even(48 * res);
      const dims: [number, number, number] = [2 * n, (4 * n) / 3, (4 * n) / 3].map(even) as [number, number, number];
      const h = 0.75 / dims[0];
      return {
        dims,
        h,
        params: { openSides: "x+y-y+z-z+", dtMax: 2e-3 },
        init() {},
        nozzle: new Nozzle(0.75 * dims[1] * h, 0.5 * dims[2] * h, 0.024, (t) => 6 * (1 + 0.35 * Math.sin(2 * Math.PI * 12 * t))),
        airScale: 8,
      };
    },
  },
  dambreak: {
    label: "Dam break",
    blurb: "A water column collapses in air (the 3D setup checked against Martin & Moyce, 1952). The run-up at the far wall throws spray.",
    build(res) {
      const n = even(32 * res);
      const dims: [number, number, number] = [4 * n, (3 * n) / 2, (3 * n) / 2].map(even) as [number, number, number];
      const h = 1.6 / dims[0];
      return {
        dims,
        h,
        params: { openSides: "y+", dtMax: 2e-3 },
        init(sim) {
          const { positions, velocities } = boxParticles([0, 0, 0], [0.4, 0.4, dims[2] * h], h / 2, 0.2);
          sim.spawn(positions, velocities);
        },
        airScale: 3,
      };
    },
  },
  splash: {
    label: "Drop into pool",
    blurb: "A 20 cm ball of water hits a pool at 4 m/s: crown, rebound jet and spray.",
    build(res) {
      const n = even(64 * res);
      const dims: [number, number, number] = [n, even(0.8 * n), n];
      const h = 1.0 / n;
      return {
        dims,
        h,
        params: { openSides: "y+", dtMax: 2e-3 },
        init(sim) {
          const pool = boxParticles([0, 0, 0], [1, 0.16, 1], h / 2, 0.2, 3);
          sim.spawn(pool.positions, pool.velocities);
          const box = boxParticles([0.4, 0.3, 0.4], [0.6, 0.5, 0.6], h / 2, 0.2, 5);
          const keep: number[] = [];
          for (let i = 0; i < box.positions.length / 4; i++) {
            const dx = box.positions[i * 4]! - 0.5;
            const dy = box.positions[i * 4 + 1]! - 0.4;
            const dz = box.positions[i * 4 + 2]! - 0.5;
            if (dx * dx + dy * dy + dz * dz < 0.1 * 0.1) keep.push(i);
          }
          const pos = new Float32Array(keep.length * 4);
          const vel = new Float32Array(keep.length * 4);
          keep.forEach((i, q) => {
            pos.set(box.positions.subarray(i * 4, i * 4 + 4), q * 4);
            vel.set([0, -4, 0, 0], q * 4);
          });
          sim.spawn(pos, vel);
        },
        airScale: 5,
      };
    },
  },
};

const url = new URLSearchParams(location.search);
const canvas = document.getElementById("view") as HTMLCanvasElement;
const statsEl = document.getElementById("stats")!;
const blurbEl = document.getElementById("blurb")!;
const errEl = document.getElementById("error")!;

async function main(): Promise<void> {
  let compute;
  try {
    compute = await requestComputeDevice({ requiredLimits: { maxStorageBufferBindingSize: 128 << 20, maxBufferSize: 256 << 20 } });
  } catch (e) {
    errEl.textContent = String(e);
    errEl.hidden = false;
    return;
  }
  const { device } = compute;
  device.lost.then((info) => {
    errEl.textContent = `GPU device lost: ${info.message}`;
    errEl.hidden = false;
  });
  const target = configureCanvas(device, canvas);
  const pc = new PipelineCache(device);
  const renderer = new Renderer(device, target.format);
  const camera = new OrbitCamera({ yaw: -0.65, pitch: 0.35, fovY: (40 * Math.PI) / 180, near: 0.01, far: 50, minDistance: 0.2, maxDistance: 20 });
  const controls = attachOrbitControls(canvas, camera);

  let sceneKey = url.get("scene") && SCENES[url.get("scene")!] ? url.get("scene")! : "jet";
  const res = Number(url.get("res") ?? 1);
  let sim: TwoFluidSolver | null = null;
  let nozzle: Nozzle | undefined;
  let paused = false;
  let stepsPerFrame = 2;
  let inFlight = 0;
  let lastGpuMs = 0;
  let wall0 = performance.now();
  let simAtWall0 = 0;

  function load(key: string): void {
    sceneKey = key;
    sim?.destroy();
    const s = SCENES[key]!.build(res);
    sim = new TwoFluidSolver(device, pc, s.dims, s.h, s.params, key === "jet" ? 1 << 21 : 1 << 20);
    s.init(sim);
    nozzle = s.nozzle;
    renderer.attach(sim);
    renderer.airScale = s.airScale;
    const ext: [number, number, number] = [s.dims[0] * s.h, s.dims[1] * s.h, s.dims[2] * s.h];
    camera.target = [ext[0] / 2, ext[1] * 0.4, ext[2] / 2];
    target.resize();
    camera.distance = camera.distanceToFrame([0, 0, 0], ext, target.aspect, 1.15);
    camera.home = camera.state();
    controls.sync();
    blurbEl.textContent = SCENES[key]!.blurb;
    for (const b of document.querySelectorAll<HTMLButtonElement>("[data-scene]")) b.classList.toggle("on", b.dataset.scene === key);
    wall0 = performance.now();
    simAtWall0 = 0;
    const u = new URL(location.href);
    u.searchParams.set("scene", key);
    history.replaceState(null, "", u);
  }

  for (const b of document.querySelectorAll<HTMLButtonElement>("[data-scene]")) b.onclick = () => load(b.dataset.scene!);
  const pauseBtn = document.getElementById("pause") as HTMLButtonElement;
  const airBtn = document.getElementById("air") as HTMLButtonElement;
  pauseBtn.onclick = () => {
    paused = !paused;
    pauseBtn.textContent = paused ? "Play" : "Pause";
  };
  (document.getElementById("reset") as HTMLButtonElement).onclick = () => load(sceneKey);
  airBtn.onclick = () => {
    renderer.showAir = !renderer.showAir;
    airBtn.classList.toggle("on", renderer.showAir);
  };
  airBtn.classList.toggle("on", renderer.showAir);
  window.addEventListener("keydown", (e) => {
    if (e.key === " ") pauseBtn.click();
    else if (e.key === "r") load(sceneKey);
    else if (e.key === "a") airBtn.click();
  });

  load(sceneKey);
  let lastFrame = performance.now();
  let statsShown = 0;

  function frame(now: number): void {
    const dtFrame = (now - lastFrame) / 1000;
    lastFrame = now;
    controls.update(dtFrame);
    target.resize();
    const s = sim!;
    if (!paused && inFlight < 2) {
      for (let i = 0; i < stepsPerFrame; i++) {
        const dt = s.chooseDt();
        nozzle?.emit(s, dt);
        s.step(dt, i === stepsPerFrame - 1);
      }
      inFlight++;
      const t0 = performance.now();
      device.queue.onSubmittedWorkDone().then(() => {
        inFlight--;
        lastGpuMs = performance.now() - t0;
        // keep a frame's GPU work near 25 ms: more steps when there is room, fewer when not
        if (lastGpuMs < 22 && stepsPerFrame < 24) stepsPerFrame++;
        else if (lastGpuMs > 34 && stepsPerFrame > 1) stepsPerFrame--;
      });
    }
    const { right, up } = camera.basis();
    renderer.draw(target.context.getCurrentTexture().createView(), canvas.width, canvas.height, {
      viewProj: camera.viewProj(target.aspect),
      right,
      up,
    });
    if (now - statsShown > 250) {
      statsShown = now;
      const st = s.stats;
      const wall = (now - wall0) / 1000;
      const rate = wall > 0.5 ? (s.time - simAtWall0) / wall : 0;
      const [nx, ny, nz] = s.dims;
      statsEl.textContent =
        `t = ${s.time.toFixed(3)} s   (${rate > 0 ? `${(rate * 100).toFixed(rate < 0.1 ? 1 : 0)} % of real time` : "…"})\n` +
        `grid ${nx}×${ny}×${nz} = ${((nx * ny * nz) / 1e6).toFixed(2)} M cells, h = ${(s.h * 1000).toFixed(1)} mm\n` +
        `water particles ${st.live.toLocaleString()}   spray ${st.live ? ((100 * st.dispersed) / st.live).toFixed(1) : "0"} %\n` +
        `max speed ${st.maxSpeed.toFixed(1)} m/s   pressure CG ${st.pressureIterations} it\n` +
        `${stepsPerFrame} steps/frame, ${lastGpuMs.toFixed(0)} ms GPU`;
    }
    requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);
}

main();
