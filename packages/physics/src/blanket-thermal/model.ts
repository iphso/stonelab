// FLiBe immersion blanket: reduced-order thermal-hydraulics of the
// double-walled vacuum vessel (W | Inconel 718 | FLiBe channel | Be | Inconel 718)
// and its cooling channel, wired from the generic thermal core (../thermal).
//
// Per poloidal station: a planar 1-D radial slab. Inner stack (W + inner VV) takes the
// plasma surface flux and its own nuclear heating and dumps it all into the channel;
// outer stack (Be + outer VV) splits its heating between the channel and the bulk
// blanket. The channel FLiBe heats up along two poloidal branches (pump inlet at the
// top, Sorbom 2015 Fig. 29, exhausting at the bottom into the bulk tank).
// Every modelling assumption is listed in ASSUMPTIONS below and docs/blanket-thermal.md.

import { marchChannel, allocChannel, type ChannelResult } from "../thermal/channel.js";
import { ductConvection, hartmann, stuart, type NusseltCorrelation } from "../thermal/convection.js";
import { BERYLLIUM, COOLANTS, FLIBE_SETS, INCONEL718, TUNGSTEN, type CoolantName, type FluidProps } from "../thermal/materials.js";
import { allocSlab, sampleSlab, solveSlab, type FaceBC, type SlabLayer } from "../thermal/slab.js";
import { bandVolume, contourArea, millerContour, type Contour, type MillerShape } from "./geometry.js";

export const VV_LAYERS = ["fw", "vv_in", "channel", "be", "vv_out"] as const;
export type VvLayer = (typeof VV_LAYERS)[number];
export type LayerThicknesses = Record<VvLayer, number>;
/** Region names match the OpenMC blanket model and @stonelab/physics/neutron. */
export type RegionHeating = Record<VvLayer | "blanket", number>;

export type OuterBoundary =
  | { kind: "convective"; hWm2K: number; TK: number }
  | { kind: "fixed"; TK: number }
  | { kind: "adiabatic" };

export interface BlanketThermalDesign {
  shape: MillerShape; // m
  layers: LayerThicknesses; // m
  fusionPowerMW: number;
  /** Optional: scale nuclear heating to this neutron wall loading instead of fusion power. */
  neutronWallLoadingMWm2?: number;
  /** Plasma heat flux on the first wall: fixed, or a radiated fraction of alpha + aux power. */
  surfaceHeat: { kind: "fixed"; MWm2: number } | { kind: "radiated"; fraction: number; auxPowerMW: number };
  /** Per-region nuclear heating and the case it was computed for. */
  heating: {
    MW: RegionHeating;
    fusionPowerMW: number;
    shape: MillerShape;
    layers: LayerThicknesses;
    /** density: keep W/m^3 when the build changes (P scales with layer volume); total: keep MW. */
    mode: "density" | "total";
  };
  /** e-folding depth of nuclear heating inside each layer, m (Infinity = uniform). */
  heatingDecayLengthM: number;
  /** Poloidal shape of nuclear heating, f = 1 + A cos(theta), area-normalised. 0 = uniform. */
  poloidalAsymmetry: number;
  channel: {
    massFlowKgS: number; // total, both branches
    inletK: number;
    correlation: NusseltCorrelation;
    flowSplit: "equal-dp" | "equal-mass";
    minorLossK: number;
    pumpEfficiency: number;
    /** Miller parameter of the pump inlet; the outlet is diametrically opposite. pi/2 = top. */
    inletAngle: number;
  };
  bulk: { massFlowKgS: number; inletK: number };
  outerBoundary: OuterBoundary;
  /** Contact conductances, W/m^2/K (Infinity = perfectly bonded). */
  contact: { fwVv: number; beVvOut: number };
  fluid: CoolantName;
  /** Uncertainty multipliers on the film coefficient and FLiBe k, mu (1 = nominal). */
  multipliers: { h: number; kFluid: number; muFluid: number };
  limits: { flibeFreezeK: number; inconelMaxK: number; wRecrystK: number; channelVelocityMaxMs: number };
  /** On-axis toroidal field for the MHD diagnostic, T (B = B0 R0 / R). */
  B0T: number;
  stationsPerBranch: number;
}

const NEUTRON_FRACTION = 14.07 / 17.59;
const ALPHA_FRACTION = 3.52 / 17.59;

/** StoneLab's example vessel (not a model of any device): a first wall 10 cm outside the example tokamak's plasma
 * (R0 4.5 m, a 1.2 m, kappa 1.6, delta 0.4; test/magnetics/fixtures/geqdsk-example), with round layer thicknesses. */
export const EXAMPLE_SHAPE: MillerShape = { R0: 4.5, a: 1.3, kappa: 1.6, delta: 0.4 };
export const EXAMPLE_LAYERS: LayerThicknesses = { fw: 0.01, vv_in: 0.01, channel: 0.02, be: 0.01, vv_out: 0.03 };
/** Round per-region nuclear heating of our own for the example at 500 MW fusion (the default "reference run"). */
export const EXAMPLE_HEATING_MW: RegionHeating = { fw: 50, vv_in: 30, channel: 70, be: 20, vv_out: 60, blanket: 240 };

/** Total channel flow giving a mean velocity v at R0 in each of the two branches. */
export function massFlowForVelocity(v: number, R0: number, gap: number, rho: number): number {
  return 2 * rho * v * 2 * Math.PI * R0 * gap;
}

export function defaultDesign(): BlanketThermalDesign {
  const fluid = FLIBE_SETS.romatoski2017;
  return {
    shape: { ...EXAMPLE_SHAPE },
    layers: { ...EXAMPLE_LAYERS },
    fusionPowerMW: 500,
    surfaceHeat: { kind: "radiated", fraction: 0.3, auxPowerMW: 40 },
    heating: { MW: { ...EXAMPLE_HEATING_MW }, fusionPowerMW: 500, shape: { ...EXAMPLE_SHAPE }, layers: { ...EXAMPLE_LAYERS }, mode: "density" },
    heatingDecayLengthM: 0.1,
    poloidalAsymmetry: 0,
    channel: {
      massFlowKgS: massFlowForVelocity(2.0, EXAMPLE_SHAPE.R0, EXAMPLE_LAYERS.channel, fluid.rho(800)),
      inletK: 800, correlation: "dittus-boelter", flowSplit: "equal-dp",
      minorLossK: 1.5, pumpEfficiency: 0.8, inletAngle: Math.PI / 2,
    },
    // 1 m^3/s through the bulk tank
    bulk: { massFlowKgS: 1.0 * fluid.rho(800), inletK: 800 },
    outerBoundary: { kind: "convective", hWm2K: 500, TK: 850 },
    contact: { fwVv: Infinity, beVvOut: Infinity },
    fluid: "romatoski2017",
    multipliers: { h: 1, kFluid: 1, muFluid: 1 },
    limits: { flibeFreezeK: 732.2, inconelMaxK: 923, wRecrystK: 1473, channelVelocityMaxMs: 2.0 },
    B0T: 11,
    stationsPerBranch: 48,
  };
}

type Plain = Record<string, unknown>;
/** Deep-merge a partial design over the defaults (or over a given base). */
export function withDesign(partial: DeepPartial<BlanketThermalDesign>, base: BlanketThermalDesign = defaultDesign()): BlanketThermalDesign {
  const merge = (a: Plain, b: Plain): Plain => {
    const out: Plain = { ...a };
    for (const [k, v] of Object.entries(b)) {
      if (v === undefined) continue;
      const av = a[k];
      out[k] = v && typeof v === "object" && !Array.isArray(v) && av && typeof av === "object" && !("kind" in (v as Plain)) ? merge(av as Plain, v as Plain) : v;
    }
    return out;
  };
  return merge(base as unknown as Plain, partial as Plain) as unknown as BlanketThermalDesign;
}
export type DeepPartial<T> = { [K in keyof T]?: T[K] extends object ? DeepPartial<T[K]> : T[K] };

// ------------------------------------------------------------------ geometry cache

interface GeomCache { key: string; area: number; volumes: LayerThicknesses; full: Contour }
let geomCache: GeomCache | null = null;
let refCache: GeomCache | null = null;

function geometry(sh: MillerShape, L: LayerThicknesses, slot: "cur" | "ref"): GeomCache {
  const key = JSON.stringify([sh, L]);
  const c = slot === "cur" ? geomCache : refCache;
  if (c && c.key === key) return c;
  const full = millerContour(sh, 0, 2 * Math.PI, 1440);
  const volumes = {} as LayerThicknesses;
  let x = 0;
  for (const l of VV_LAYERS) { volumes[l] = bandVolume(full, x, x + L[l]); x += L[l]; }
  const g = { key, area: contourArea(full), volumes, full };
  if (slot === "cur") geomCache = g; else refCache = g;
  return g;
}

// ------------------------------------------------------------------ results

export interface StationArrays {
  branch: Int8Array; // 0: t decreasing from the inlet (outboard for a top inlet), 1: t increasing
  s: Float64Array; // poloidal distance from the inlet, m
  R: Float64Array; Z: Float64Array;
  t: Float64Array; // Miller parameter of the station
  bulkK: Float64Array; // channel FLiBe bulk temperature (segment midpoint)
  wFaceK: Float64Array; // W plasma-facing surface (W peak)
  inconelPeakK: Float64Array; // inner VV peak (at the W/Inconel interface)
  wettedInnerK: Float64Array; // inner VV wetted wall
  wettedBeK: Float64Array; // Be wetted wall
  bePeakK: Float64Array; // Be peak
  vvOutPeakK: Float64Array; // outer VV (Inconel) peak
  outerFaceK: Float64Array; // outer VV blanket-side face
  qInnerWm2: Float64Array; // flux into the channel from the inner wall
  qOuterWm2: Float64Array; // flux into the channel from the Be side
  qBulkWm2: Float64Array; // flux from the outer VV into the bulk blanket
  filmDropK: Float64Array; // inner wall film drop
  h: Float64Array; velocity: Float64Array; Re: Float64Array;
}

export interface BlanketThermalResult {
  peaks: {
    /** *At: index into stations (2N and 2N+1 are the two branch outlets). A peak is NaN when its layer is absent (zero thickness). */
    wK: number; wAt: number; inconelK: number; inconelAt: number; vvOutK: number; vvOutAt: number;
    beK: number; wettedWallMaxK: number;
  };
  coolant: {
    outletK: number; branchOutletK: [number, number]; branchMassFlowKgS: [number, number];
    filmDropMaxK: number; filmDropMeanK: number; velocityMaxMs: number; ReMin: number; ReMax: number;
    hMin: number; hMax: number; outletToBulkK: number;
  };
  hydraulics: { dpPa: number; dpFrictionPa: [number, number]; dpMinorPa: [number, number]; pumpingHydraulicMW: number; pumpingShaftMW: number };
  bulk: { streamOutletK: number; mixedOutletK: number; heatFromVvMW: number; blanketHeatingMW: number };
  margins: { freezeK: number; inconelK: number; wRecrystK: number; velocityMs: number };
  mhd: { HaMax: number; stuartMax: number; ReOverHaMin: number };
  energy: { inputMW: Record<VvLayer | "surface", number>; toChannelMW: number; toBulkMW: number; residualMW: number; relResidual: number };
  derived: {
    fwAreaM2: number; surfaceHeatFluxMWm2: number; neutronWallLoadingMWm2: number; nuclearScale: number;
    layerVolumesM3: LayerThicknesses; layerHeatingMW: RegionHeating; meanDensityMWm3: LayerThicknesses;
  };
  stations: StationArrays;
  /** Radial T profile at the station of peak Inconel: x from the plasma face, m. */
  profile: { station: number; x: Float64Array; T: Float64Array; layer: string[] };
  warnings: string[];
  fluid: string;
}

// ------------------------------------------------------------------ evaluate

export interface EvaluateOptions {
  /** Per-layer poloidal shape of the nuclear heating as a function of the Miller
   * parameter t (any positive scale; each layer is renormalised so its total stays
   * exact). Multiplies the design's poloidalAsymmetry shape. Used by the 2-D field
   * (field2d.ts) to give the 1-D channel march the heating map's distribution. */
  layerShape?: (layer: VvLayer, t: number) => number;
}

export function evaluate(design: BlanketThermalDesign, opts: EvaluateOptions = {}): BlanketThermalResult {
  const d = design, L = d.layers, warnings: string[] = [];
  if (!(L.channel > 0)) throw new Error("blanket-thermal: the cooling channel needs a positive thickness");
  // A layer of zero thickness is absent (thermal/slab.ts isAbsent): no conduction, no contact;
  // heating it still carries (heating.mode "total") is deposited at its position.
  const has = (l: VvLayer) => L[l] > 0;
  const fluid: FluidProps = COOLANTS[d.fluid];
  const g = geometry(d.shape, L, "cur");
  const A = g.area;

  // nuclear heating per layer
  const gRef = d.heating.mode === "density" ? geometry(d.heating.shape, d.heating.layers, "ref") : null;
  const neutronRefMW = NEUTRON_FRACTION * d.heating.fusionPowerMW;
  const nuclearScale = d.neutronWallLoadingMWm2 !== undefined
    ? (d.neutronWallLoadingMWm2 * A) / neutronRefMW
    : d.fusionPowerMW / d.heating.fusionPowerMW;
  const P = {} as RegionHeating;
  for (const l of VV_LAYERS) {
    const vr = gRef ? gRef.volumes[l] : 0;
    const volRatio = gRef ? (vr > 0 ? g.volumes[l] / vr : 0) : 1;
    P[l] = d.heating.MW[l] * 1e6 * volRatio * nuclearScale;
  }
  P.blanket = d.heating.MW.blanket * 1e6 * nuclearScale;
  const qs = d.surfaceHeat.kind === "fixed"
    ? d.surfaceHeat.MWm2 * 1e6
    : (d.surfaceHeat.fraction * (ALPHA_FRACTION * d.fusionPowerMW + d.surfaceHeat.auxPowerMW) * 1e6) / A;

  // stations: two branches from the inlet
  const N = d.stationsPerBranch, t0 = d.channel.inletAngle;
  const branches = [millerContour(d.shape, t0, t0 - Math.PI, N), millerContour(d.shape, t0, t0 + Math.PI, N)];
  // poloidal heating shape, normalised so sum f dA = A over both branches
  const A_ = d.poloidalAsymmetry;
  const Asta = contourArea(branches[0]) + contourArea(branches[1]);
  const userShape = opts.layerShape;
  const rawShape = (l: number, t: number, R: number, Z: number) =>
    (userShape ? userShape(VV_LAYERS[l], t) : 1) * (1 + A_ * Math.cos(Math.atan2(Z, R - d.shape.R0)));
  const fNorm = new Float64Array(VV_LAYERS.length);
  for (const c of branches) for (let i = 0; i < N; i++) for (let l = 0; l < fNorm.length; l++) fNorm[l] += rawShape(l, c.t[i], c.R[i], c.Z[i]) * c.area[i];
  for (let l = 0; l < fNorm.length; l++) fNorm[l] /= Asta;
  const fl = new Float64Array(VV_LAYERS.length);

  const lam = d.heatingDecayLengthM;
  const inner: SlabLayer[] = [
    { thickness: L.fw, material: TUNGSTEN, generation: 0, decayLength: lam, contactToNext: has("fw") && has("vv_in") ? d.contact.fwVv : Infinity },
    { thickness: L.vv_in, material: INCONEL718, generation: 0, decayLength: lam },
  ];
  const outer: SlabLayer[] = [
    { thickness: L.be, material: BERYLLIUM, generation: 0, decayLength: lam, contactToNext: has("be") && has("vv_out") ? d.contact.beVvOut : Infinity },
    { thickness: L.vv_out, material: INCONEL718, generation: 0, decayLength: lam },
  ];
  const sIn = allocSlab(2), sOut = allocSlab(2);
  const ob = d.outerBoundary;
  const outerRight: FaceBC = ob.kind === "convective" ? { kind: "convective", h: ob.hWm2K, T: ob.TK }
    : ob.kind === "fixed" ? { kind: "temperature", T: ob.TK } : { kind: "flux", q: 0 };

  // 2N midpoint stations plus one outlet endpoint per branch (indices 2N, 2N+1; zero
  // area, so they only sharpen the peaks: T_b is highest exactly at the outlet).
  const n2 = 2 * N + 2;
  const st: StationArrays = {
    branch: new Int8Array(n2), s: new Float64Array(n2), R: new Float64Array(n2), Z: new Float64Array(n2), t: new Float64Array(n2),
    bulkK: new Float64Array(n2), wFaceK: new Float64Array(n2), inconelPeakK: new Float64Array(n2),
    wettedInnerK: new Float64Array(n2), wettedBeK: new Float64Array(n2), bePeakK: new Float64Array(n2), vvOutPeakK: new Float64Array(n2),
    outerFaceK: new Float64Array(n2), qInnerWm2: new Float64Array(n2), qOuterWm2: new Float64Array(n2),
    qBulkWm2: new Float64Array(n2), filmDropK: new Float64Array(n2), h: new Float64Array(n2),
    velocity: new Float64Array(n2), Re: new Float64Array(n2),
  };
  const xMid = L.fw + L.vv_in + L.channel / 2, dh = 2 * L.channel;
  /** Solve both wall stacks at contour point (t, R, Z), film h, bulk T; store at station k.
   * Returns the heat into the channel per unit first-wall area. */
  const solveWall = (t: number, R: number, Z: number, h: number, Tb: number, k: number): number => {
    for (let l = 0; l < fl.length; l++) fl[l] = rawShape(l, t, R, Z) / fNorm[l];
    st.t[k] = t;
    inner[0].generation = (P.fw * fl[0]) / Asta; inner[1].generation = (P.vv_in * fl[1]) / Asta;
    outer[0].generation = (P.be * fl[3]) / Asta; outer[1].generation = (P.vv_out * fl[4]) / Asta;
    solveSlab(inner, { kind: "flux", q: qs }, { kind: "convective", h, T: Tb }, sIn);
    solveSlab(outer, { kind: "convective", h, T: Tb }, outerRight, sOut);
    const qIn = sIn.qEnd[1], qOut = -sOut.qStart[0], qCh = (P.channel * fl[2]) / Asta;
    st.bulkK[k] = Tb; st.wFaceK[k] = sIn.tStart[0];
    st.inconelPeakK[k] = sIn.tMax[1]; st.wettedInnerK[k] = sIn.tEnd[1];
    st.wettedBeK[k] = sOut.tStart[0]; st.bePeakK[k] = sOut.tMax[0]; st.vvOutPeakK[k] = sOut.tMax[1];
    st.outerFaceK[k] = sOut.tEnd[1]; st.qInnerWm2[k] = qIn; st.qOuterWm2[k] = qOut; st.qBulkWm2[k] = sOut.qEnd[1];
    st.filmDropK[k] = qIn / h; st.h[k] = h;
    return qIn + qOut + qCh;
  };

  const ci = millerContour(d.shape, t0, t0, 1);
  const inletFlowArea = 2 * Math.PI * L.channel * (ci.R[0] + ci.nR[0] * xMid);
  const runBranch = (b: number, mdot: number, out: ChannelResult): ChannelResult => {
    const c = branches[b];
    return marchChannel({
      fluid, massFlow: mdot, inletK: d.channel.inletK, hydraulicDiameter: dh, correlation: d.channel.correlation,
      hMultiplier: d.multipliers.h, muMultiplier: d.multipliers.muFluid, kMultiplier: d.multipliers.kFluid,
      minorLossK: d.channel.minorLossK, minorLossArea: inletFlowArea, nSegments: N,
      segmentLength: (i) => c.ds[i],
      flowArea: (i) => 2 * Math.PI * L.channel * (c.R[i] + c.nR[i] * xMid),
      wallHeat: (i, Tb, conv) => {
        const k = b * N + i;
        st.Re[k] = conv.Re;
        return solveWall(c.t[i], c.R[i], c.Z[i], conv.h, Tb, k) * c.area[i];
      },
    }, out);
  };

  const mTot = d.channel.massFlowKgS;
  const res: [ChannelResult, ChannelResult] = [allocChannel(N), allocChannel(N)];
  const dpOf = (r: ChannelResult) => r.dpFriction + r.dpMinor;
  let phi = 0.5;
  const solveSplit = (p: number) => { runBranch(0, p * mTot, res[0]); runBranch(1, (1 - p) * mTot, res[1]); return dpOf(res[0]) - dpOf(res[1]); };
  let r1 = solveSplit(phi);
  if (d.channel.flowSplit === "equal-dp") {
    // power-law first step (dp ~ mdot^1.85), then secant to |ddp| < 1e-7 dp
    const c0 = dpOf(res[0]), c1 = dpOf(res[1]);
    let p0 = phi, r0 = r1, p1 = 1 / (1 + Math.pow(c0 / c1, 1 / 1.85));
    r1 = solveSplit(p1);
    for (let it = 0; it < 30 && Math.abs(r1) > 1e-7 * dpOf(res[0]) && r1 !== r0; it++) {
      const p2 = Math.min(0.98, Math.max(0.02, p1 - (r1 * (p1 - p0)) / (r1 - r0)));
      p0 = p1; r0 = r1; p1 = p2; r1 = solveSplit(p1);
    }
    phi = p1;
  }
  const mBr: [number, number] = [phi * mTot, (1 - phi) * mTot];
  for (let b = 0; b < 2; b++) {
    const c = branches[b];
    let s = 0;
    for (let i = 0; i < N; i++) {
      const k = b * N + i;
      st.branch[k] = b; st.R[k] = c.R[i]; st.Z[k] = c.Z[i];
      st.s[k] = s + c.ds[i] / 2; s += c.ds[i];
      st.velocity[k] = res[b].velocity[i];
    }
  }

  // outlet endpoints
  for (let b = 0; b < 2; b++) {
    const tEnd = t0 + (b === 0 ? -Math.PI : Math.PI), ce = millerContour(d.shape, tEnd, tEnd, 1);
    const k = 2 * N + b, Tb = res[b].outletK, rho = fluid.rho(Tb);
    const v = mBr[b] / (rho * 2 * Math.PI * L.channel * (ce.R[0] + ce.nR[0] * xMid));
    const cv = ductConvection(d.channel.correlation, rho, v, dh, fluid.mu(Tb) * d.multipliers.muFluid, fluid.cp, fluid.k(Tb) * d.multipliers.kFluid);
    st.branch[k] = b; st.R[k] = ce.R[0]; st.Z[k] = ce.Z[0]; st.s[k] = st.s[b * N + N - 1] + branches[b].ds[N - 1] / 2;
    st.velocity[k] = v; st.Re[k] = cv.Re;
    solveWall(tEnd, ce.R[0], ce.Z[0], cv.h * d.multipliers.h, Tb, k);
  }

  // reductions
  let wK = -Infinity, wAt = 0, incK = -Infinity, incAt = 0, outK = -Infinity, outAt = 0, beK = -Infinity, wetMax = -Infinity;
  let filmMax = 0, filmSum = 0, areaSum = 0, vMax = 0, ReMin = Infinity, ReMax = 0, hMin = Infinity, hMax = 0;
  let qBulkTot = 0, HaMax = 0, NMax = 0, ReHaMin = Infinity;
  for (let k = 0; k < n2; k++) {
    const b = st.branch[k], ar = k < 2 * N ? branches[b].area[k - b * N] : 0;
    if (st.wFaceK[k] > wK) { wK = st.wFaceK[k]; wAt = k; }
    if (st.inconelPeakK[k] > incK) { incK = st.inconelPeakK[k]; incAt = k; }
    if (st.vvOutPeakK[k] > outK) { outK = st.vvOutPeakK[k]; outAt = k; }
    beK = Math.max(beK, st.bePeakK[k]);
    wetMax = Math.max(wetMax, st.wettedInnerK[k], st.wettedBeK[k]);
    filmMax = Math.max(filmMax, st.filmDropK[k]); filmSum += st.filmDropK[k] * ar; areaSum += ar;
    vMax = Math.max(vMax, Math.abs(st.velocity[k]));
    ReMin = Math.min(ReMin, st.Re[k]); ReMax = Math.max(ReMax, st.Re[k]);
    hMin = Math.min(hMin, st.h[k]); hMax = Math.max(hMax, st.h[k]);
    qBulkTot += st.qBulkWm2[k] * ar;
    const B = (d.B0T * d.shape.R0) / st.R[k], Tb = st.bulkK[k];
    const mu = fluid.mu(Tb) * d.multipliers.muFluid;
    const Ha = hartmann(B, L.channel / 2, fluid.sigma, mu);
    HaMax = Math.max(HaMax, Ha); ReHaMin = Math.min(ReHaMin, st.Re[k] / Ha);
    NMax = Math.max(NMax, stuart(B, L.channel / 2, fluid.sigma, fluid.rho(Tb), st.velocity[k]));
  }
  const oor = res[0].outOfRange + res[1].outOfRange, lamN = res[0].laminar + res[1].laminar;
  if (lamN) warnings.push(`${lamN} stations laminar (Re < 2300): laminar plate Nu used`);
  else if (oor) warnings.push(`${oor} stations outside the ${d.channel.correlation} range (Re ${ReMin.toFixed(0)}..${ReMax.toFixed(0)})`);
  if (vMax > d.limits.channelVelocityMaxMs) warnings.push(`peak channel velocity ${vMax.toFixed(2)} m/s exceeds the ${d.limits.channelVelocityMaxMs} m/s flow-assisted-corrosion limit (Sorbom 2015)`);
  if (ReHaMin < 400) warnings.push(`Re/Ha down to ${ReHaMin.toFixed(0)}: MHD turbulence suppression possible, Nu may be overestimated`);
  if (NMax > 0.1) warnings.push(`Stuart number up to ${NMax.toFixed(2)}: MHD pressure drop not negligible`);

  const cp = fluid.cp;
  const toChannel = res[0].totalHeat + res[1].totalHeat;
  const outletK = d.channel.inletK + toChannel / (mTot * cp);
  const inputMW = { surface: (qs * Asta) / 1e6, fw: P.fw / 1e6, vv_in: P.vv_in / 1e6, channel: P.channel / 1e6, be: P.be / 1e6, vv_out: P.vv_out / 1e6 };
  const inSum = qs * Asta + P.fw + P.vv_in + P.channel + P.be + P.vv_out;
  const residual = inSum - toChannel - qBulkTot;
  const mB = d.bulk.massFlowKgS;
  const streamOut = d.bulk.inletK + (P.blanket + qBulkTot) / (mB * cp);
  const mixed = (mB * streamOut + mTot * outletK) / (mB + mTot);
  const dp = Math.max(dpOf(res[0]), dpOf(res[1]));
  const rhoIn = fluid.rho(d.channel.inletK);
  const pumpHyd = (mTot * dp) / rhoIn;

  // profile at the peak-Inconel station: re-solve its slabs (state was overwritten)
  solveWall(st.t[incAt], st.R[incAt], st.Z[incAt], st.h[incAt], st.bulkK[incAt], incAt);
  const TbP = st.bulkK[incAt];
  const npl = 12;
  const pi1 = sampleSlab(inner, sIn, npl, 0), po = sampleSlab(outer, sOut, npl, L.fw + L.vv_in + L.channel);
  const names = ["W", "Inconel 718 (inner VV)", "Be", "Inconel 718 (outer VV)"];
  const px = new Float64Array(pi1.x.length + 2 + po.x.length), pT = new Float64Array(px.length), pl: string[] = [];
  let q = 0;
  for (let j = 0; j < pi1.x.length; j++, q++) { px[q] = pi1.x[j]; pT[q] = pi1.T[j]; pl.push(names[pi1.layer[j]]); }
  px[q] = L.fw + L.vv_in + 0.25 * L.channel; pT[q] = TbP; pl.push("FLiBe channel (bulk)"); q++;
  px[q] = L.fw + L.vv_in + 0.75 * L.channel; pT[q] = TbP; pl.push("FLiBe channel (bulk)"); q++;
  for (let j = 0; j < po.x.length; j++, q++) { px[q] = po.x[j]; pT[q] = po.T[j]; pl.push(names[2 + po.layer[j]]); }

  const vols = g.volumes;
  const dens = {} as LayerThicknesses;
  for (const l of VV_LAYERS) dens[l] = vols[l] > 0 ? P[l] / 1e6 / vols[l] : 0;
  // absent layers have no peak (NaN), and drop out of the margins
  if (!has("fw")) wK = NaN;
  if (!has("vv_in")) incK = NaN;
  if (!has("be")) beK = NaN;
  if (!has("vv_out")) outK = NaN;
  const incMax = Math.max(has("vv_in") ? incK : -Infinity, has("vv_out") ? outK : -Infinity);
  const minFluidT = Math.min(d.channel.inletK, d.bulk.inletK, ob.kind === "adiabatic" ? Infinity : Math.min(...st.outerFaceK));

  return {
    peaks: { wK, wAt, inconelK: incK, inconelAt: incAt, vvOutK: outK, vvOutAt: outAt, beK, wettedWallMaxK: wetMax },
    coolant: {
      outletK, branchOutletK: [res[0].outletK, res[1].outletK], branchMassFlowKgS: mBr,
      filmDropMaxK: filmMax, filmDropMeanK: filmSum / areaSum, velocityMaxMs: vMax, ReMin, ReMax, hMin, hMax,
      outletToBulkK: outletK,
    },
    hydraulics: {
      dpPa: dp, dpFrictionPa: [res[0].dpFriction, res[1].dpFriction], dpMinorPa: [res[0].dpMinor, res[1].dpMinor],
      pumpingHydraulicMW: pumpHyd / 1e6, pumpingShaftMW: pumpHyd / d.channel.pumpEfficiency / 1e6,
    },
    bulk: { streamOutletK: streamOut, mixedOutletK: mixed, heatFromVvMW: qBulkTot / 1e6, blanketHeatingMW: P.blanket / 1e6 },
    margins: {
      freezeK: minFluidT - d.limits.flibeFreezeK,
      inconelK: Number.isFinite(incMax) ? d.limits.inconelMaxK - incMax : NaN,
      wRecrystK: d.limits.wRecrystK - wK,
      velocityMs: d.limits.channelVelocityMaxMs - vMax,
    },
    mhd: { HaMax, stuartMax: NMax, ReOverHaMin: ReHaMin },
    energy: { inputMW, toChannelMW: toChannel / 1e6, toBulkMW: qBulkTot / 1e6, residualMW: residual / 1e6, relResidual: residual / inSum },
    derived: {
      fwAreaM2: A, surfaceHeatFluxMWm2: qs / 1e6,
      neutronWallLoadingMWm2: (nuclearScale * neutronRefMW) / A,
      nuclearScale, layerVolumesM3: { ...vols },
      layerHeatingMW: { fw: P.fw / 1e6, vv_in: P.vv_in / 1e6, channel: P.channel / 1e6, be: P.be / 1e6, vv_out: P.vv_out / 1e6, blanket: P.blanket / 1e6 },
      meanDensityMWm3: dens,
    },
    stations: st,
    profile: { station: incAt, x: px, T: pT, layer: pl },
    warnings,
    fluid: fluid.source,
  };
}

