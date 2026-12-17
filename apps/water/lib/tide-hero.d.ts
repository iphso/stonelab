// Public types of the hero build (dist-lib/tide-hero.d.ts): kept by hand, free of imports, so
// a site that vendors the built file needs none of Tide's or the kit's sources.
export type SceneKey = "dambreak" | "double" | "pool" | "glug" | "whirlpool" | "flood" | "lagoon" | "ocean" | "calm";
export type LookKey = "studio" | "lagoon" | "pool" | "ocean" | "sunset" | "night";

export interface TideHeroOptions {
  /** Default "calm": still water seen from above, as the site's old wave hero. */
  scene?: SceneKey;
  /** Grid resolution as a multiple of the scene's own. Default 1, or 0.75 on a phone or a
   * GPU that looks short of memory. */
  detail?: number;
  /** Sky, sun, ground and water. Default: the scene's own look. */
  look?: LookKey;
  /** Orbit, pan and pinch with the pointer (default: false for the calm scene, else true).
   * False: the camera stays on the scene's view and every pointer is a hand on the water. */
  orbit?: boolean;
  /** The camera on its own: true flies round the action without end; "opening" plays the
   * opening move and then holds still where it ends; false never moves it. Default:
   * "opening" with an opening move, else `orbit`. */
  autoCamera?: boolean | "opening";
  autoCameraResumeAfter?: number;
  /** How far the auto camera's framing breathes towards the action: the close-up's share at
   * its widest and its closest (0: the whole tank, 1: the action alone). Default [0.7, 1]. */
  closeness?: [number, number];
  /** Where the action sits across the frame: this fraction of the frame's width right of
   * centre (negative: left), so a page can keep its copy clear of it. Default 0. */
  frameShift?: number;
  /** Play the scene again from its start once its water has settled: the picture dips to
   * black, the simulation rewinds, and it comes back up. Default: on for "dambreak",
   * "double" and "flood", off elsewhere. */
  /** "manual": only on replay() or the R key; false: never. */
  replay?: boolean | "manual" | { minSeconds?: number; maxSeconds?: number; settledEnergy?: number; settledSeconds?: number };
  /** A scripted camera move over a dam break's first seconds -- in close, past the splash on
   * the far wall and through the wave that comes back -- before the auto camera takes
   * over; again on every replay. Default: with `replay`. */
  openingMove?: boolean;
  /** Keys: R plays the scene again, S shakes the tank (while the hero is on screen and no
   * text field has the focus). Default true. */
  keys?: boolean;
  /** A pre-rendered video of the scene's opening seconds (Tide's scripts/hero-video.ts), laid
   * over the canvas by the page: the hero plays it, runs the live simulation in step with it
   * underneath, and fades it out at its end onto the live picture. */
  intro?: {
    video: HTMLVideoElement;
    /** The fade from the video to the live picture (s). Default 0.6. */
    fadeSeconds?: number;
    /** The video plays once the whole of it can play through (until then it sits paused at
     * its start: the page's loading state); after this long without that, the hero gives it
     * up and goes live. Default 15. */
    loadTimeoutSeconds?: number;
  };
  /** The pointer stirs the water as it passes over it, no press needed (default: !orbit). */
  hoverPush?: boolean;
  /** Drifting sources that pulse the water now and then, within these fractions of the tank
   * along x and z (default when !orbit: the right-hand part, clear of the page's copy). */
  ambient?: false | { x: [number, number]; z: [number, number] };
  /** Simulated seconds per real second (default 0.5). */
  speed?: number;
  /** Spray, foam and bubbles. Default: off on a phone or a low-memory GPU. */
  whitewater?: boolean;
  /** How the spray is drawn: "neural" (a learned model of droplet clouds) or "sprites"
   * (Tide's discs). Default "neural". */
  spray?: "neural" | "sprites";
  /** The neural spray's look: `droplets` 0..1 (24..400 droplets per spray particle), `size`
   * 0..1 (0.12..1 mm), `sun` 1..8 (the sun on the spray). Defaults 0.5, 0.5, 3. */
  sprayLook?: { droplets?: number; size?: number; sun?: number };
  /** Canvas pixels per CSS pixel at most (default 1.5). */
  maxDevicePixelRatio?: number;
  /** Twice a second: frame rate and simulation figures, for a debug readout. */
  onStatus?: (status: TideHeroStatus) => void;
}

export interface TideHeroStatus {
  fps: number;
  particles: number;
  simTime: number;
  stepsPerFrame: number;
  resolutionScale: number;
  grid: [number, number, number];
  autoCamera: boolean;
  /** The water's mean kinetic energy (|v|^2, vertical motion counted four times over). */
  energy: number;
  /** Times the scene has been played again from its start. */
  replays: number;
  /** Where the action is (the probe's energy-weighted centre), tank metres. */
  action: [number, number, number];
  /** True while the intro video plays over the live picture. */
  intro: boolean;
}

export interface TideHero {
  /** Resolves with the reason once the GPU device is lost; the hero is dead by then. */
  readonly lost: Promise<string>;
  readonly running: boolean;
  pause(): void;
  resume(): void;
  /** Drops a ball of water somewhere over the scene. */
  drop(): void;
  /** Plays the scene again from its start now. */
  replay(): void;
  /** Shakes the tank: one period of sideways acceleration along its long axis. */
  shake(): void;
  tick(now?: number): void;
  destroy(): void;
}

/** Throws when the browser has no usable WebGPU; the page should show its fallback then. */
export function mountTideHero(canvas: HTMLCanvasElement, options?: TideHeroOptions): Promise<TideHero>;
