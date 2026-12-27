/**
 * Looks: where the tank stands. Each is a sky, a sun, the ground in and around the tank, and
 * the water's colour. Everything but the sun's direction is a uniform, so switching is
 * instant; a new sun direction rebuilds the sun pass (its floor texture follows the shadow).
 */

type Vec3 = [number, number, number];

/** The procedural floors (floorColor in render-shaders.ts). */
export const FLOORS = { studio: 0, sand: 1, pool: 2, pebbles: 3 } as const;

export interface Look {
  label: string;
  /** Towards the sun (normalized where used). */
  sun: Vec3;
  /** Sunlight's colour and strength (1: the studio's white sun). */
  sunColor: Vec3;
  /** A daylight sky (sky.ts: Preetham et al.) for the sun: the atmosphere's turbidity (2:
   * very clear, 6: hazy) and the zenith's brightness. Without one, a gradient from zenith to
   * horizon (a studio backdrop). */
  sky?: { turbidity: number; brightness: number };
  /** A deck of cloud over the gradient sky (not with `sky`): how much of the sky it covers (0..1),
   * how dark its heaviest parts are (0..1, of the gradient's colour), and the size of its
   * billows (m, on a deck 1 km up). It drifts with the simulated time. `gap`: a break in it
   * round the sun (radians across, a ragged edge) where the sky shows through, `glow` times brighter
   * towards the sun: the sun's own light (sunColor) then reads as coming through it. `scud`: cover of
   * a ragged, darker layer far lower, drifting `scudDrift` (billow sizes a second, x and z). */
  clouds?: { cover: number; darkness: number; scale: number; gap?: number; glow?: number; scud?: number; scudDrift?: [number, number] };
  /** The gradient sky straight up and at the horizon, and the haze below the horizon. */
  zenith: Vec3;
  horizon: Vec3;
  below: Vec3;
  /** A warm haze around the sun, low in the sky (sunsets): its strength. */
  sunGlow: number;
  /** Skylight on the floor and the foam (the sun comes on top). */
  ambient: Vec3;
  floor: (typeof FLOORS)[keyof typeof FLOORS];
  /** The floor's two colours inside the tank, and the ground's outside it. */
  floorA: Vec3;
  floorB: Vec3;
  groundA: Vec3;
  groundB: Vec3;
  /** Beer-Lambert absorption per meter, and the colour the liquid scatters back. */
  absorption: Vec3;
  deep: Vec3;
  /** Brightness of glass tubes' outlines (0: invisible; tank walls are drawn as real glass). */
  glass: number;
  /** Ground fog per meter of distance. */
  fog: number;
  exposure: number;
}

export const LOOKS = {
  studio: {
    label: "Studio",
    sun: [0.45, 0.8, 0.35],
    sunColor: [1, 1, 1],
    zenith: [0.32, 0.5, 0.78],
    horizon: [0.82, 0.86, 0.9],
    below: [0.55, 0.55, 0.57],
    sunGlow: 0,
    ambient: [0.35, 0.35, 0.35],
    floor: FLOORS.studio,
    floorA: [0.78, 0.8, 0.8],
    floorB: [0.45, 0.48, 0.5],
    groundA: [0.34, 0.35, 0.37],
    groundB: [0.4, 0.41, 0.43],
    absorption: [2.2, 0.55, 0.35],
    deep: [0.02, 0.16, 0.24],
    glass: 0.35,
    fog: 0.03,
    exposure: 1,
  },
  lagoon: {
    label: "Lagoon",
    sun: [0.3, 0.9, 0.3],
    sky: { turbidity: 2, brightness: 0.32 },
    sunColor: [1.05, 1.0, 0.92],
    zenith: [0.1, 0.34, 0.8],
    horizon: [0.68, 0.85, 0.95],
    below: [0.72, 0.68, 0.58],
    sunGlow: 0,
    ambient: [0.34, 0.38, 0.44],
    floor: FLOORS.sand,
    floorA: [0.6, 0.5, 0.36],
    floorB: [0.44, 0.35, 0.24],
    groundA: [0.72, 0.63, 0.48],
    groundB: [0.55, 0.47, 0.34],
    // Shallow tropical water: clear, red gone in a meter or so, turquoise where it is deep.
    absorption: [1.5, 0.16, 0.13],
    deep: [0.02, 0.2, 0.22],
    glass: 0.12,
    fog: 0.018,
    exposure: 1,
  },
  pool: {
    label: "Pool",
    sun: [0.4, 0.85, 0.3],
    sky: { turbidity: 2.2, brightness: 0.32 },
    sunColor: [1.05, 1.02, 0.97],
    zenith: [0.18, 0.43, 0.85],
    horizon: [0.78, 0.88, 0.96],
    below: [0.72, 0.71, 0.68],
    sunGlow: 0,
    ambient: [0.35, 0.38, 0.42],
    floor: FLOORS.pool,
    floorA: [0.52, 0.74, 0.82],
    floorB: [0.08, 0.17, 0.42],
    groundA: [0.6, 0.58, 0.53],
    groundB: [0.48, 0.46, 0.42],
    absorption: [0.9, 0.1, 0.06],
    deep: [0.01, 0.12, 0.22],
    glass: 0.12,
    fog: 0.02,
    exposure: 1,
  },
  ocean: {
    label: "Open ocean",
    // Mid-morning, ahead and to the side from the default view: a long glint on the water.
    sun: [-0.45, 0.55, -0.6],
    sky: { turbidity: 2.4, brightness: 0.3 },
    sunColor: [1.08, 1.02, 0.94],
    zenith: [0.12, 0.3, 0.72],
    horizon: [0.66, 0.8, 0.92],
    below: [0.05, 0.12, 0.2],
    sunGlow: 0,
    ambient: [0.3, 0.35, 0.42],
    floor: FLOORS.sand,
    floorA: [0.5, 0.44, 0.34],
    floorB: [0.38, 0.32, 0.24],
    groundA: [0.5, 0.44, 0.34],
    groundB: [0.38, 0.32, 0.24],
    // Blue water: the bottomless sea's own colour, red and green absorbed within a few meters.
    absorption: [2.4, 0.5, 0.22],
    deep: [0.005, 0.045, 0.11],
    glass: 0,
    fog: 0.0008,
    exposure: 1,
  },
  storm: {
    label: "Storm",
    // A gale under low overcast: no sky model, a slate gradient from a dark zenith to a pale band
    // at the horizon, and a break in the cloud low ahead of the film's camera, the sun through it
    // (crests against it read dark, the spray backlit, a glint path on the water); elsewhere the
    // sky does the lighting.
    // Dark, cool water (troughs nearly black), murky with churned-up air; a dark sky away from
    // the break; haze from spray and rain a few hundred metres out, so the white water is the
    // brightest thing in frame. For the full-scale storm sea (its film grades it harder still:
    // post.contrast).
    sun: [-0.93, 0.22, -0.28],
    sunColor: [1.5, 1.38, 1.18],
    zenith: [0.035, 0.042, 0.052],
    horizon: [0.16, 0.18, 0.2],
    below: [0.03, 0.04, 0.048],
    sunGlow: 0.6,
    clouds: { cover: 0.92, darkness: 0.75, scale: 2200, gap: 0.35, glow: 3.0, scud: 0.6, scudDrift: [0.05, 0.012] },
    ambient: [0.12, 0.135, 0.16],
    floor: FLOORS.sand,
    floorA: [0.3, 0.3, 0.29],
    floorB: [0.22, 0.22, 0.22],
    groundA: [0.3, 0.3, 0.29],
    groundB: [0.22, 0.22, 0.22],
    // (near grey: red goes first, but not so far ahead that long paths through churned water -- light
    // scattered about among a crest's bubbles -- come out a saturated teal; a storm sea under cloud is slate)
    absorption: [0.62, 0.36, 0.3],
    deep: [0.003, 0.009, 0.014],
    glass: 0,
    fog: 0.0015,
    exposure: 1.15,
  },
  sunset: {
    label: "Sunset",
    // Low, behind the tank from the default view: long shadows, and light through the water.
    sun: [-0.6, 0.3, -0.75],
    sky: { turbidity: 4, brightness: 0.2 },
    sunColor: [1.5, 0.78, 0.42],
    zenith: [0.14, 0.17, 0.38],
    horizon: [0.98, 0.58, 0.36],
    below: [0.3, 0.22, 0.2],
    sunGlow: 0.9,
    ambient: [0.22, 0.2, 0.27],
    floor: FLOORS.pebbles,
    floorA: [0.55, 0.49, 0.42],
    floorB: [0.32, 0.29, 0.27],
    groundA: [0.46, 0.39, 0.32],
    groundB: [0.3, 0.26, 0.22],
    absorption: [1.8, 0.45, 0.32],
    deep: [0.03, 0.08, 0.14],
    glass: 0.2,
    fog: 0.015,
    exposure: 1.1,
  },
  night: {
    label: "Night",
    // A lamp off to the +x side, at about 40 degrees, over a shallow pool with a plain grey
    // bed: the water absorbs red and green hard, so the lit bed reads as deep navy through
    // it, the lamp's light through ripples falls on the bed as cyan caustics (the sun pass,
    // sunlight.ts), and slopes tilted towards the lamp glint warm. The flat surface mirrors
    // a near-black sky. Made for the calm scene seen from above.
    sun: [0.75, 0.62, -0.2],
    sunColor: [1.0, 0.78, 0.45],
    zenith: [0.015, 0.025, 0.05],
    horizon: [0.3, 0.36, 0.46],
    below: [0.01, 0.01, 0.015],
    sunGlow: 0,
    ambient: [0.03, 0.04, 0.06],
    floor: FLOORS.sand,
    floorA: [0.3, 0.3, 0.29],
    floorB: [0.22, 0.22, 0.22],
    groundA: [0.3, 0.3, 0.29],
    groundB: [0.22, 0.22, 0.22],
    absorption: [7.0, 4.5, 1.4],
    deep: [0.004, 0.01, 0.03],
    glass: 0,
    fog: 0,
    exposure: 1,
  },
  tsunami: {
    label: "Tsunami",
    // Late afternoon, the sun low over the sea and off to the side of the town's streets: it rakes along the
    // facades that face across them and half backlights the wave. The shade stays lit by the sky (about two
    // thirds of the round-3 ambient): the flood's white water is lit mostly by it, and with less it turned a
    // grey-brown haze in the street canyons. A little haze. The water is churned and silted: opaque within a
    // meter or so of the model (tens of meters at 1:50), its own colour a grey-green-brown.
    sun: [-0.5, 0.32, 0.8],
    sky: { turbidity: 3, brightness: 0.22 },
    sunColor: [1.5, 1.25, 0.95],
    zenith: [0.16, 0.26, 0.48],
    horizon: [0.7, 0.72, 0.74],
    below: [0.3, 0.3, 0.28],
    sunGlow: 0.4,
    ambient: [0.22, 0.235, 0.27],
    floor: FLOORS.sand,
    floorA: [0.32, 0.3, 0.24],
    floorB: [0.22, 0.2, 0.16],
    groundA: [0.24, 0.27, 0.16],
    groundB: [0.16, 0.18, 0.11],
    absorption: [7.5, 5.0, 4.2],
    deep: [0.05, 0.065, 0.05],
    glass: 0,
    fog: 0.008,
    exposure: 1.05,
  },
} satisfies Record<string, Look>;

export type LookKey = keyof typeof LOOKS;

export function isLookKey(key: string | null | undefined): key is LookKey {
  return key != null && Object.hasOwn(LOOKS, key);
}
