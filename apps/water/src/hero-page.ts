// hero.html: the embeddable hero (hero.ts) on its own, full window, with its options in the
// query string and its status readout -- for working on it without the site around it.
import { mountTideHero, type LookKey, type SceneKey, type TideHeroOptions } from "./hero.js";

const q = new URLSearchParams(location.search);
const num = (key: string) => (q.has(key) ? Number(q.get(key)) : undefined);
const flag = (key: string) => (q.has(key) ? q.get(key) !== "0" : undefined);
const pair = (key: string): [number, number] | undefined => {
  const v = q.get(key)?.split(",").map(Number);
  return v && v.length === 2 && v.every(Number.isFinite) ? [v[0]!, v[1]!] : undefined;
};

const status = document.getElementById("status")!;
const options: TideHeroOptions = {
  scene: (q.get("scene") as SceneKey | null) ?? "dambreak",
  look: (q.get("look") as LookKey | null) ?? undefined,
  speed: num("speed"),
  detail: num("detail"),
  closeness: pair("closeness"),
  frameShift: num("shift"),
  whitewater: flag("whitewater"),
  spray: (q.get("spray") as "neural" | "sprites" | null) ?? undefined,
  sprayLook: { droplets: num("drops"), size: num("dsize"), sun: num("sun") },
  replay: q.get("replay") === "manual" ? "manual" : flag("replay"),
  openingMove: flag("move"),
  orbit: flag("orbit"),
  autoCamera: q.get("auto") === "opening" ? "opening" : flag("auto"),
  onStatus: (s) => {
    const g = s.grid;
    status.textContent = `${g[0]}×${g[1]}×${g[2]} · ${s.particles.toLocaleString()} particles · t ${s.simTime.toFixed(1)} s · ${s.fps.toFixed(0)} fps · ${s.stepsPerFrame} step/frame · drawn at ${Math.round(s.resolutionScale * 100)}% · energy ${s.energy.toFixed(3)} · action ${s.action.map((v) => v.toFixed(2)).join(",")} · replays ${s.replays}${s.autoCamera ? " · auto camera" : ""}${s.intro ? " · intro" : ""}`;
  },
};
const canvas = document.getElementById("hero") as HTMLCanvasElement;
// ?intro=/path/to/video.mp4 lays that video over the canvas (served from Tide's public/).
if (q.get("intro")) {
  const video = document.createElement("video");
  video.src = q.get("intro")!;
  video.muted = true;
  video.playsInline = true;
  video.preload = "auto";
  video.style.cssText = "position:fixed;inset:0;width:100%;height:100%;object-fit:cover;z-index:1";
  document.body.append(video);
  options.intro = { video };
}
mountTideHero(canvas, options)
  .then((hero) => {
    (window as unknown as { __tideHero: unknown }).__tideHero = hero;
    hero.lost.then((reason) => (status.textContent = `lost: ${reason}`));
    addEventListener("keydown", (e) => {
      if (e.key === "d") hero.drop();
    });
  })
  .catch((e) => (status.textContent = `failed: ${e instanceof Error ? e.message : String(e)}`));
