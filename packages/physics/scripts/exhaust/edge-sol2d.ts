/**
 * A tokamak's lower outer divertor as the coupled edge model (src/edge/edge-simulation.ts: Sol2D flux tubes + 2-D gas
 * with baffles, plena, pumps, optional D2 molecules). This script only reads the configuration, runs the iteration,
 * prints and writes; the physics, the convergence test and the conservation ledger live in the library.
 * The machine (equilibrium, wall, trace direction, pump hardware) comes from MACHINE (src/edge/machine.ts EDGE_MACHINES:
 * tcv-x21, plus any a wrapper script registers); default the START's, else DEFAULT_MACHINE (tcv-x21).
 *
 *   MACHINE=tcv-x21 START=base.json npx tsx scripts/exhaust/edge-sol2d.ts out.json
 * START: a multi-tube transport json (a device's start-state script), an earlier edge-sol2d output, or a checkpoint (*.ckpt.json); outputs and checkpoints
 *        carry the full coupled state (version 2), so a restart continues the iteration exactly.
 * env (defaults from START where it records them):
 *   plasma  SHEATH (consistent | ghost: default the START's, else consistent; LEG_SHEATH is ignored), D, CHI, P (MW), NSEP (1e20), FAR (closed | mm | simple: simple-SOL width sqrt(D L / c_s), L the shadow connection length or FARL m), CZ, CELLS (integer multiple of START's), COREDEP (separatrix-flux | volume: core power / particles along tube 0; default the START's, else separatrix-flux),
 *           GRID (graded | adaptive: default the START's, else graded),
 *           GRID_A (graded: target length scale along tube 0, m, 2e-4), GRID_UNIF (graded: uniform share of cells, 0.5), REGRID (adaptive: 50),
 *           RECYC, PROJ (1), MONLEN (0.02), NEUTX (1), PHIX (1: X-point matching; 0: poloidal), BAFFLE (0; 1: tubes past the first strike jump end on a baffle), ALLOW_FAN
 *   gas     RES, GASMAP (footprint | centre: tube cell -> gas cell mapping; default the START's, else footprint), ZTOP, GEOM (json; "" = none), ALBEDO (1), PUMPZ (-4) with PUMPS (m^3/s) or PUMPALB (0.9) when the
 *           geometry has no pumps, TN (atom eV, 3), MOL (0), FMOL (1), WREC (1), TMOL (D2 eV, 0.1), MOLWARM (3),
 *           REFL (0 | split | energy | both: target recycling from D-on-W reflection per tube), REFLRELAX (0.5)
 *   kinetic KINETIC (histories per Monte Carlo solve; 0 / unset = the diffusive exchange coupling): kinetic atoms with the
 *           tubes pinned to them (EdgeSimConfig gas.kinetic; NEUTX off; use a RES that resolves the fan), KSEED (1),
 *           KCUT (cutoff weight, 1e-12), KWALL (thermal | keep), KGPU (1: GpuKinetic on the GPU; 0: the CPU Monte Carlo).
 *           A checkpoint from an exchange run starts the kinetic coupling cold (its plasma is kept).
 *           FRICHEAT defaults to 1 with KINETIC (the atoms' flow-energy exchange; see Leg1D frictionalHeating).
 *   iterate NSEPCTL (gas: n_sep held by the neutral level, fuel = sinks; fuel: n_sep held by the fuelling), RELAX (0.5), ANDERSON (0), ANDCAP (1: largest Anderson step in ln n), CORELEAK (1), FARSCREEN (1), FUELMIN (1e21 /s), PUMPGAIN, ITER (30),
 *           MOMSCALE (1e24: Sol2D momentum scale), STEADYDT (1e3 s: plasma steady when a step this long converges at
 *           its first Newton iteration), WARM (1: warm-started plasma march, each iteration's first step 100x the last
 *           clean one's up to STEADYDT -- ~10x faster near the fixed point; 0: every iteration from DT0), STEPLOG (0: print every k-th plasma step),
 *           CONV_STREAK (2: consecutive converged iterations), GRID_POLISH (0 = off; e.g. 0.3: re-equidistribute at
 *           convergence until no face moves this many cells), STEPS (2000), DT0 (1e-6), TOL (1e-6), PHYS_DT (0), RESTOL (1e-3), MOLTOL (1e-3), CLOSETOL (1e-2: lag and
 *           balance rows of the ledger)
 *   speed   WCK (1: plasma Newton systems on wasm-compute-kit's resident multifrontal; 0: block Thomas in JS)
 */
import { existsSync, readFileSync, writeFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { HydrogenRates, RateTable, impurityCooling } from "../../src/atomic";
import { MolecularRates } from "../../src/atomic/amjuel";
import { conductionFront, EdgeSimulation, independentStart, legacyState, remapDepths, TubeFan, type EdgeSimConfig, type EdgeSimState, type LedgerRow } from "../../src/edge";
import { EDGE_MACHINES, machinePath } from "../../src/edge/machine";
import { Equilibrium, parseGeqdsk } from "../../src/magnetics";
import { atLength } from "../../src/magnetics/fluxtube";
import { type DivertorGeometry } from "../../src/neutrals";
import { kernelsSupported, loadKernelsSync, Multifrontal } from "wasm-compute-kit";
import { setFrontalEngine } from "../../src/ehd/frontal";
import type { KineticSolver } from "../../src/neutrals/coupling";

// Plasma Newton systems as sparse nested-dissection LU in wasm (Implicit1D's grid path; 3.5x on the
// linear solve at 18 tubes). WCK=0 keeps block Thomas.
const wck = process.env.WCK !== "0" && kernelsSupported();
if (wck) { const K = loadKernelsSync(); setFrontalEngine((t) => new Multifrontal(K, t)); }

const out = process.argv[2] ?? "edge-sol2d.json";
const env = (k: string, d: string) => process.env[k] ?? d;
const flag = (k: string, v: unknown, dflt: boolean) => (process.env[k] ?? (v === undefined ? (dflt ? "1" : "0") : v === true || v === "1" || v === 1 ? "1" : "0")) === "1";
if (!process.env.START) throw new Error("START=<transport / edge-sol2d json or checkpoint> required");
const start = JSON.parse(readFileSync(process.env.START, "utf8"));
const se = start.env;
const machine = EDGE_MACHINES[env("MACHINE", se.machine ?? env("DEFAULT_MACHINE", "tcv-x21"))];
if (!machine) throw new Error(`unknown MACHINE; have ${Object.keys(EDGE_MACHINES).join(", ")}`);
const geqdskPath = process.env.GEQDSK ?? (typeof se.geqdsk === "string" && existsSync(se.geqdsk) ? se.geqdsk : machine.geqdsk && machinePath(machine.geqdsk));
if (!geqdskPath) throw new Error(`${machine.name}: no gEQDSK (set GEQDSK or start from a run that records one)`);
const g = parseGeqdsk(readFileSync(geqdskPath, "utf8"));
// A machine wall contour replaces the gEQDSK limiter (before the equilibrium is built: the tracer ends tubes on it).
if (machine.wallFile) { const w = JSON.parse(readFileSync(machinePath(machine.wallFile), "utf8")); g.rlim = Float64Array.from(w.r_points); g.zlim = Float64Array.from(w.z_points); }
const eq = Equilibrium.fromGeqdsk(g);
const startDepthsMm: number[] = se.depthsMm;
// Impurity radiating at the fixed fraction CZ: argon (radas, default) or carbon (Mavrin 2018 at ne tau 5e16, coronal-ish; TCV's walls).
const impuritySpecies = env("IMPURITY", se.impurity ?? "argon");
if (impuritySpecies !== "argon" && impuritySpecies !== "carbon") throw new Error(`IMPURITY ${impuritySpecies}: argon or carbon`);
const depthsMm: number[] = process.env.DEPTHS ? process.env.DEPTHS.split(",").map(Number) : startDepthsMm;
const remap = depthsMm.join(",") !== startDepthsMm.join(",");
const far = env("FAR", String(se.far));
const ckIn: EdgeSimState | undefined = start.checkpoint;
const cold = process.env.COLD; // COLD=<lambda_q mm>: ignore START's plasma, start from independent tubes (independentStart)
// A START with no plasma (only env: a fresh machine) needs COLD; its cell count is then CELLS (default 240).
const startCells = ckIn || start.state ? (ckIn?.legs ?? start.state)[0].sf.length - 1 : Number(env("CELLS", "240"));
if (!ckIn && !start.state && !cold) throw new Error("START has no plasma state: set COLD=<lambda_q mm>");
const geomPath = process.env.GEOM ?? se.geom ?? "";
const geometry: DivertorGeometry = geomPath ? JSON.parse(readFileSync(geomPath, "utf8")) : process.env.GEOM === "" ? {} : machine.geometry ?? {};
const pumpZ = Number(env("PUMPZ", String(se.pumpZ ?? -4.0)));
const pumpS = process.env.PUMPS !== undefined ? Number(process.env.PUMPS) : se.pumpS ?? null;
const molOn = flag("MOL", se.mol, false);
// rate fixtures relative to this package, so a wrapper in another repository can run the driver from its own root
const json = (p: string) => JSON.parse(readFileSync(fileURLToPath(new URL(`../../${p}`, import.meta.url)), "utf8"));
// REFL: target recycling from D-on-W reflection per tube (neutrals/reflection.ts): "split" (D2 share 1 - R_N; needs MOL=1),
// "energy" (reflected atoms' temperature), "both", or "0" (default: the START's, else off). REFLRELAX (0.5).
const reflMode = env("REFL", se.reflection ? (se.reflection.split && se.reflection.atomEnergy ? "both" : se.reflection.split ? "split" : "energy") : "0");
if (!["0", "split", "energy", "both"].includes(reflMode)) throw new Error(`REFL ${reflMode}: 0, split, energy or both`);
const refl = { split: reflMode === "split" || reflMode === "both", atomEnergy: reflMode === "energy" || reflMode === "both", relax: Number(env("REFLRELAX", "0.5")) };
const kHist = Number(env("KINETIC", String(se.kinetic?.histories ?? 0)));
const kinetic = kHist > 0 ? { histories: kHist, seed: Number(env("KSEED", String(se.kinetic?.seed ?? 1))), cutoff: Number(env("KCUT", String(se.kinetic?.cutoff ?? 1e-12))), ...(env("KWALL", se.kinetic?.wall ?? "thermal") === "keep" ? { wall: { kind: "keep" as const } } : {}) } : undefined;
const cfg: EdgeSimConfig = {
  eq, wall: { R: Array.from(g.rlim), Z: Array.from(g.zlim) }, depths: depthsMm.map((d) => d * 1e-3), direction: se.dir ?? machine.direction,
  cells: Number(env("CELLS", String(startCells))),
  rates: { hydrogen: new HydrogenRates(json("test/plasma/fixtures/rates_deuterium.json")), impurity: impuritySpecies === "carbon" ? (() => { const cf = json("test/plasma/fixtures/carbon_mavrin_5e16.json"); return new RateTable(cf.Te, [1e17, 1e22], (cf.Lz as number[]).map((z) => [z, z])); })() : impurityCooling(json("test/plasma/fixtures/radas_ar_ne.json").argon), molecular: molOn ? new MolecularRates(json("test/plasma/fixtures/amjuel_h2.json")) : undefined },
  plasma: {
    D: Number(env("D", String(se.D))), chiE: Number(env("CHI", String(se.chiE))), chiI: Number(env("CHI", String(se.chiI))), far: far === "closed" ? "closed" : far === "simple" ? { kind: "simple-sol", ...(process.env.FARL ? { length: Number(process.env.FARL) } : {}) } : Number(far) * 1e-3,
    Psep: Number(env("P", String(se.Psep / 1e6))) * 1e6, fDiv: se.fDiv ?? machine.fDiv, nsep: Number(env("NSEP", String(se.nsep / 1e20))) * 1e20,
    cz: Number(env("CZ", String(start.cz ?? 0))), ionMass: se.amu ?? machine.ionMass, recycling: Number(env("RECYC", String(se.recycling ?? 1))),
    atomTemp: Number(env("TN", String(se.atomTemp ?? 3))), projectNeutralDiffusion: flag("PROJ", se.proj, true), twoTemperature: !!se.twoT, sheathFlux: env("SHEATH", se.sheath ?? "consistent") === "ghost" ? "ghost" : "consistent",
    momentumScale: Number(env("MOMSCALE", String(se.momentumScale ?? 1e24))),
    // Off by default: FLE / FLI flux-limiter alphas, CXE / CXM charge-exchange loss multipliers (a bracket, not physics).
    ...(env("FLE", String(se.fluxLimiter?.electron ?? "")) || env("FLI", String(se.fluxLimiter?.ion ?? "")) ? { fluxLimiter: {
      ...(env("FLE", String(se.fluxLimiter?.electron ?? "")) ? { electron: Number(env("FLE", String(se.fluxLimiter?.electron))) } : {}),
      ...(env("FLI", String(se.fluxLimiter?.ion ?? "")) ? { ion: Number(env("FLI", String(se.fluxLimiter?.ion))) } : {}) } } : {}),
    // Kinetic atoms: frictional heating (with the atoms' v_par) on by default, else the plasma loses flow energy the
    // Monte Carlo never receives (TCV 10 mm: 2 kW of 5.6; with it the tubes match the tally to 2%). FRICHEAT=0 overrides.
    ...(flag("FRICHEAT", kinetic && !se.kinetic ? undefined : se.frictionalHeating, !!kinetic) ? { frictionalHeating: true } : {}),
    ...(env("EXB", se.exb ?? "") ? { exb: env("EXB", se.exb ?? "") as "forward" | "reversed" } : {}),
    ...(env("EXBUP", se.exbUpwind === "smooth" ? "smooth" : se.exbUpwind ? "1" : "") === "1" ? { exbUpwind: true } : env("EXBUP", se.exbUpwind === "smooth" ? "smooth" : "") === "smooth" ? { exbUpwind: "smooth" as const } : {}),
    ...(env("EXBPHI", se.exbPotential ?? "") ? { exbPotential: env("EXBPHI", se.exbPotential ?? "") as "sheath" | "ohm" } : {}),
    ...(Number(env("RAMP", String(se.radialRamp ?? 0))) ? { radialRamp: Number(env("RAMP", String(se.radialRamp ?? 0))) } : {}),
    ...(env("RAMPD", se.radialRampD === undefined || se.radialRampD === null ? "" : String(se.radialRampD)) !== "" ? { radialRampD: Number(env("RAMPD", String(se.radialRampD))) } : {}),
    ...(env("LEGX", String(se.legTransport ?? "")) ? { legTransport: Number(env("LEGX", String(se.legTransport))) } : {}),
    ...(env("XENTH", String(se.exchangeEnthalpy ?? "")) ? { exchangeEnthalpy: Number(env("XENTH", String(se.exchangeEnthalpy))) } : {}),
    ...(env("CXE", String(se.cxLoss?.energy ?? "")) || env("CXM", String(se.cxLoss?.momentum ?? "")) ? { cxLoss: {
      energy: Number(env("CXE", String(se.cxLoss?.energy ?? 1))), momentum: Number(env("CXM", String(se.cxLoss?.momentum ?? 1))) } } : {}),
    coreDeposit: env("COREDEP", se.coreDeposit ?? "separatrix-flux") === "volume" ? "volume" : "separatrix-flux",
    grid: env("GRID", se.grid ?? "graded") === "adaptive" ? { kind: "adaptive" } : { kind: "graded", targetLength: Number(env("GRID_A", String(se.gridA ?? 2e-4))), uniformFraction: Number(env("GRID_UNIF", String(se.gridUnif ?? 0.5))) },
    monitorLength: Number(env("MONLEN", String(se.monitorLength ?? 0.02))), regridEvery: Number(env("REGRID", String(se.regridEvery ?? 50))), neutralsBetweenTubes: kinetic ? flag("NEUTX", undefined, false) : flag("NEUTX", se.neutX, true),
  },
  gas: {
    res: Number(env("RES", String(se.res ?? machine.neutralRes))), zTop: Number(env("ZTOP", String(machine.zTop))), geometry, albedo: Number(env("ALBEDO", "1")),
    ...(geometry.pumps?.length ? {} : { floorPump: pumpS !== null ? { z: pumpZ, speed: pumpS } : { z: pumpZ, albedo: Number(env("PUMPALB", String(se.pumpAlb ?? 0.9))) } }),
    moleculeTemp: Number(env("TMOL", String(se.moleculeTemp ?? 0.1))), mapping: env("GASMAP", se.gasMap ?? "footprint") === "centre" ? "centre" : "footprint",
    ...(molOn ? { molecules: { fraction: Number(env("FMOL", String(se.fMol ?? 1))), wallRecombination: Number(env("WREC", String(se.wRec ?? 1))) } } : {}),
    ...(refl.split || refl.atomEnergy ? { reflection: refl } : {}),
    ...(kinetic ? { kinetic } : {}),
  },
  coupling: { relax: Number(env("RELAX", "0.5")), anderson: Number(env("ANDERSON", "0")), andersonCap: Number(env("ANDCAP", "1")), coreLeak: flag("CORELEAK", se.useLeak, true), farScreen: flag("FARSCREEN", se.farScreen, true), fuelMin: Number(env("FUELMIN", "1e21")), nsepControl: env("NSEPCTL", "gas") === "fuel" ? "fuel" : "gas" },
  matching: env("PHIX", "1") === "1" ? "x-point" : "poloidal",
  allowFanJumps: env("ALLOW_FAN", "0") === "1",
  baffleTubes: flag("BAFFLE", se.baffleTubes, false),
};
// Start state: a version-2 checkpoint continues exactly; older files give the plasma (and the atom backgrounds).
let state: EdgeSimState;
const fanOf = (d: number[]) => new TubeFan(eq, d, { direction: cfg.direction, matching: cfg.matching, allowJumps: cfg.allowFanJumps, baffleTubes: cfg.baffleTubes });
if (cold) {
  const coldLn = process.env.COLD_LN; // upstream density decay length of the cold start (mm; default 2)
  console.log(`cold start: independent tubes, lambda_q ${cold} mm${coldLn ? `, lambda_n ${coldLn} mm` : ""}`);
  state = independentStart(cfg, Number(cold) * 1e-3, coldLn ? { lambdaN: Number(coldLn) * 1e-3 } : {});
} else if (remap) {
  const old = ckIn ?? legacyState(start, fanOf(startDepthsMm.map((d) => d * 1e-3)).bandArea[0]);
  console.log(`DEPTHS differ from START's (${startDepthsMm.join(",")}): plasma interpolated onto the new tubes, gas restarts cold`);
  state = remapDepths(old, startDepthsMm.map((d) => d * 1e-3), cfg.depths, fanOf(cfg.depths).tubes.map((t) => t.length));
} else if (ckIn) {
  state = ckIn;
  const startRes = se.res ?? machine.neutralRes;
  if (cfg.gas!.res !== startRes) { console.log(`RES ${cfg.gas!.res} != the checkpoint's ${startRes}: the coupling state is dropped (warm restart from the plasma only)`); state = { ...ckIn, coupling: undefined }; }
  if (cfg.cells !== startCells) { console.log(`CELLS ${cfg.cells} != the checkpoint's ${startCells}: the coupling state is dropped (warm restart from the plasma only)`); state = { ...ckIn, coupling: undefined }; }
} else state = legacyState(start, fanOf(cfg.depths).bandArea[0]);
if (kinetic && !se.kinetic && state.coupling) { console.log("KINETIC: the START was an exchange run; its coupling state is dropped (the kinetic coupling starts cold from its plasma)"); state = { ...state, coupling: undefined }; }
if (process.env.PUMPGAIN) state = { ...state, pumpGain: Number(process.env.PUMPGAIN) };

const sim = new EdgeSimulation(cfg, state);
// Kinetic atoms on the GPU: GpuKinetic on the gas grid (KGPU=0: the CPU Monte Carlo through the synchronous methods).
let solver: KineticSolver | undefined;
if (kinetic && env("KGPU", "1") === "1") {
  const { installNodeWebGpu, selectNvidiaGpu } = await import("webgpu-compute-kit/node-gpu");
  const { requestComputeDevice } = await import("webgpu-compute-kit");
  const { GpuKinetic } = await import("../../src/neutrals/kinetic-gpu");
  await selectNvidiaGpu("auto"); await installNodeWebGpu();
  const { device } = await requestComputeDevice({ onUncapturedError: (e) => { throw new Error(e.message); } });
  const gk = new GpuKinetic(device, sim.gas!.grid);
  solver = (_g, inp) => gk.solve(inp);
}
if (kinetic) console.log(`kinetic atoms: ${kinetic.histories} histories per solve, seed ${kinetic.seed}, cutoff ${kinetic.cutoff}, wall ${kinetic.wall?.kind ?? "thermal"}, on the ${solver ? "GPU" : "CPU"}`);
const ledgerOf = (t: Parameters<EdgeSimulation["ledger"]>[0]) => (solver ? sim.ledgerAsync(t ?? {}, solver) : Promise.resolve(sim.ledger(t)));
const gas = sim.gas!, cpl = sim.cpl!, legs = sim.legs, fan = sim.fan;
const tol = { residual: Number(env("RESTOL", "1e-3")), molecules: Number(env("MOLTOL", "1e-3")), balance: Number(env("CLOSETOL", "1e-2")) };
const envOut = { ...se, impurity: impuritySpecies, res: cfg.gas!.res, sheath: cfg.plasma.sheathFlux, machine: machine.name, geqdsk: geqdskPath, dir: cfg.direction, depthsMm, cells: cfg.cells, twoT: !!se.twoT, fDiv: cfg.plasma.fDiv, amu: cfg.plasma.ionMass, D: cfg.plasma.D, chiE: cfg.plasma.chiE, chiI: cfg.plasma.chiI, Psep: cfg.plasma.Psep, nsep: cfg.plasma.nsep, far, geom: geomPath || null, pumpZ, pumpS, pumpAlb: cfg.gas!.floorPump?.albedo ?? null, mol: molOn, fMol: cfg.gas!.molecules?.fraction, wRec: cfg.gas!.molecules?.wallRecombination, atomTemp: cfg.plasma.atomTemp, moleculeTemp: cfg.gas!.moleculeTemp, neutX: cfg.plasma.neutralsBetweenTubes, useLeak: cfg.coupling!.coreLeak, recycling: cfg.plasma.recycling, proj: cfg.plasma.projectNeutralDiffusion, phiX: cfg.matching === "x-point", grid: cfg.plasma.grid.kind, gridA: cfg.plasma.grid.kind === "graded" ? cfg.plasma.grid.targetLength : null, gridUnif: cfg.plasma.grid.kind === "graded" ? cfg.plasma.grid.uniformFraction : null, regridEvery: cfg.plasma.regridEvery, monitorLength: cfg.plasma.monitorLength, farScreen: cfg.coupling!.farScreen, nsepControl: cfg.coupling!.nsepControl, gasMap: cfg.gas!.mapping, coreDeposit: cfg.plasma.coreDeposit, momentumScale: cfg.plasma.momentumScale, fluxLimiter: cfg.plasma.fluxLimiter ?? null, cxLoss: cfg.plasma.cxLoss ?? null, frictionalHeating: !!cfg.plasma.frictionalHeating, exchangeEnthalpy: cfg.plasma.exchangeEnthalpy ?? 1.5, legTransport: cfg.plasma.legTransport ?? 1, radialRamp: cfg.plasma.radialRamp ?? 0, radialRampD: cfg.plasma.radialRampD ?? null, exb: cfg.plasma.exb ?? null, exbPotential: cfg.plasma.exbPotential ?? null, exbUpwind: cfg.plasma.exbUpwind ?? false, baffleTubes: !!cfg.baffleTubes, reflection: refl.split || refl.atomEnergy ? refl : null, kinetic: kinetic ?? null };
const P = cfg.plasma;
if (sim.simpleSol) console.log(`far boundary: simple-SOL width, shadow connection length ${sim.farShadowLength.toFixed(2)} m, decay length now ${(sim.farDecay * 1e3).toFixed(2)} mm`);
if (cfg.plasma.exb) { if (cfg.plasma.exb !== "forward" && cfg.plasma.exb !== "reversed") throw new Error(`EXB ${cfg.plasma.exb}: forward or reversed`); console.log(`radial E x B drift: ${cfg.plasma.exb} field (${cfg.plasma.exbPotential === "ohm" ? "parallel Ohm's law" : "phi = 3 T_e"}${cfg.plasma.exbUpwind === "smooth" ? ", Peclet-weighted upwind" : cfg.plasma.exbUpwind ? ", upwind" : ", central"})`); }
if (cfg.plasma.radialRamp) console.log(`radial transport ramp: D and chi x (1 + ${cfg.plasma.radialRamp} x / 1 cm) outside the separatrix`);
if (cfg.plasma.radialRampD !== undefined) console.log(`particle ramp: D x (1 + ${cfg.plasma.radialRampD} x / 1 cm) outside the separatrix (chi keeps the transport ramp)`);
if (cfg.plasma.legTransport !== undefined && cfg.plasma.legTransport !== 1) console.log(`divertor-leg transport: D and chi x ${cfg.plasma.legTransport} below the X-point`);
if (cfg.plasma.frictionalHeating || cfg.plasma.exchangeEnthalpy !== undefined) console.log(`frictional heating ${cfg.plasma.frictionalHeating ? "on" : "off"}, cross-field exchange enthalpy ${cfg.plasma.exchangeEnthalpy ?? 1.5} T`);
if (cfg.plasma.fluxLimiter || cfg.plasma.cxLoss) console.log(`flux limiter ${JSON.stringify(cfg.plasma.fluxLimiter ?? null)}, CX loss multipliers ${JSON.stringify(cfg.plasma.cxLoss ?? null)}`);
console.log(`${machine.name}: ${legs.length} tubes ${depthsMm[0]}-${depthsMm[depthsMm.length - 1]} mm, ${cfg.cells} cells, D ${P.D} chi ${P.chiE}/${P.chiI}, far ${far}, c_${impuritySpecies === "carbon" ? "C" : "Ar"} ${(P.cz * 100).toFixed(2)}%, n_sep ${(P.nsep / 1e20).toFixed(2)}e20, ${(sim.Pdiv / 1e6).toFixed(0)} MW; gas grid ${gas.grid.nR}x${gas.grid.nZ} (${gas.grid.nUnknown} cells), unmapped tube cells ${cpl.unmapped}, snapped ${cpl.snapped}; ${gas.geometry.baffles?.length ?? 0} baffles, ${gas.geometry.pumps?.length ?? 0} pumps; start ${ckIn ? `checkpoint (iteration ${ckIn.iteration})` : "legacy"}`);
{ const G = cfg.plasma.grid, l0 = legs[fan.sep], l9 = legs[legs.length - 1];
  console.log(G.kind === "graded" ? `grid: graded (a ${G.targetLength} m, uniform ${G.uniformFraction}), target cell ${((l0.sf[l0.n] - l0.sf[l0.n - 1]) * 1e3).toFixed(4)} / ${((l9.sf[l9.n] - l9.sf[l9.n - 1]) * 1e3).toFixed(4)} mm (tube 0 / outer), largest ${Math.max(...l0.ds).toFixed(3)} m; start ${sim.gridMoved ? "remapped onto it" : "already on it"}` : `grid: adaptive (REGRID ${cfg.plasma.regridEvery ?? 50}, MONLEN ${cfg.plasma.monitorLength ?? 0.02})`); }
if (cpl.snapped > 0) console.log(`snapped cells by tube (count, metres of field line from the first snapped cell to the tube end, max snap mm): ` + cpl.snapStats.map((st, i) => st.count ? `${i}:${st.count},${(cpl.tubes[i].leg.sf[cpl.tubes[i].leg.n] - cpl.tubes[i].leg.sc[st.first]).toFixed(3)}m,${(st.maxDist * 1e3).toFixed(1)}` : "").filter(Boolean).join(" "));
console.log(`species: atoms ${gas.atom.temp} eV, D2 ${gas.molecule.temp} eV${molOn ? ` (FMOL ${cfg.gas!.molecules!.fraction} WREC ${cfg.gas!.molecules!.wallRecombination})` : " (off)"}; nominal pump speed atoms ${gas.pumpSpeed(gas.atom).toFixed(2)} m^3/s, D2 ${gas.pumpSpeed(gas.molecule).toFixed(2)} m^3/s (gain ${gas.gain.toFixed(3)}${gas.fixedPumps ? ", fixed" : ", controlled"})`);
{ // where far-boundary losses re-enter: distance from the outer tube, and any in the core
  const last = legs.length - 1, own = cpl.cellOf[last], wc = cpl.wallCellOf, G = gas.grid;
  let dsum = 0, nIn = 0, n = 0;
  for (let i = 0; i < wc.length; i++) { if (wc[i] < 0 || own[i] < 0) continue; const gi = Math.floor(wc[i] / G.nZ), gj = wc[i] % G.nZ, oi = Math.floor(own[i] / G.nZ), oj = own[i] % G.nZ; dsum += Math.hypot(G.Rc[gi] - G.Rc[oi], G.Zc[gj] - G.Zc[oj]); n++; if (eq.psiN(G.Rc[gi], G.Zc[gj]) < 1) nIn++; }
  console.log(`far-boundary recycling: wall cells on average ${(dsum / Math.max(n, 1)).toFixed(3)} m outward of the outer tube; ${nIn} of ${n} inside the separatrix`);
}
const printLedger = (rows: LedgerRow[]) => {
  console.log("LEDGER (full torus, /s or W): handoff = identity at any state; lag = vanishes at the fixed point; balance = closes at steady state");
  for (const r of rows) console.log(`  ${r.ok ? "ok  " : "FAIL"} ${r.kind.padEnd(7)} ${r.name.padEnd(64)} ${r.a.toExponential(4)} | ${r.b.toExponential(4)}  rel ${r.rel.toExponential(2)} (tol ${r.tol.toExponential(0)})`);
};
const writeCkpt = () => writeFileSync(out.replace(/\.json$/, ".ckpt.json"), JSON.stringify({ version: 2, env: envOut, cz: P.cz, checkpoint: sim.checkpoint() }));

if (env("ITER", "30") === "0") {
  // Audit only: the ledger of START's state as loaded (e.g. an older output under newer ledger rows); writes nothing.
  printLedger(await ledgerOf({ residual: Number(env("RESTOL", "1e-3")), molecules: Number(env("MOLTOL", "1e-3")), balance: Number(env("CLOSETOL", "1e-2")) }));
  if (kinetic) {
    // The Monte Carlo on START's plasma as loaded (frozen): with a different RES this separates the gas grid's own
    // effect on the atoms (pumping, leakage) from the plasma's response to it.
    const snap = solver ? await cpl.solveNeutralsAsync({ commit: false }, solver) : cpl.solveNeutrals({ commit: false });
    const K = snap.kinetic!, B = K.balance, G = gas.grid, tw = 2 * Math.PI, pbox = gas.geometry.pumps?.[0]?.box;
    let nP = 0, eP = 0, vP = 0;
    if (pbox) for (let i = 0; i < G.nR; i++) for (let j = 0; j < G.nZ; j++) {
      const c = i * G.nZ + j, R = G.Rc[i], Z = G.Zc[j];
      if (G.index[c] < 0 || R < pbox[0] || R > pbox[1] || Z < pbox[2] || Z > pbox[3]) continue;
      const v = R * G.dR * G.dZ; nP += K.n[c] * v; eP += K.meanEnergy[c] * K.n[c] * v; vP += v;
    }
    console.log(`frozen-plasma Monte Carlo (RES ${cfg.gas!.res}, ${G.nUnknown} cells): source ${(tw * B.source).toExponential(4)} /s | ionised ${(B.ionised / B.source).toFixed(5)} loss ${(B.loss / B.source).toExponential(3)} pumped ${(B.pumped / B.source).toExponential(4)} (${(tw * B.pumped).toExponential(3)} /s) roulette ${(B.roulette / B.source).toExponential(2)}${pbox ? ` | pump-box cells: n ${(nP / vP).toExponential(3)} m^-3, mean energy ${(eP / nP).toFixed(3)} eV` : ""}`);
  }
  process.exit(0);
}
{ const nw = (kinetic && !se.kinetic ? state.coupling : ckIn?.coupling) ? 0 : Number(env("MOLWARM", "3")); if (solver) await sim.warmUpAsync(nw, solver, console.log); else sim.warmUp(nw, console.log); }
const t0 = performance.now(), iters = Number(env("ITER", "30"));
const stepLog = Number(env("STEPLOG", "0")); // STEPLOG=k: print every k-th plasma step (dt, Newton iterations)
let nStep = 0;
const solveOpts = {
  steps: Number(env("STEPS", "2000")), steadyDt: Number(env("STEADYDT", "1e3")), dt0: Number(env("DT0", "1e-6")), warmStart: env("WARM", "1") !== "0", ...(process.env.WARMDT0 ? { warmStartDt: Number(process.env.WARMDT0) } : {}), tol: Number(env("TOL", "1e-6")), physDt: Number(env("PHYS_DT", "0")),
  ...(stepLog > 0 ? { onStep: (t: number, s: { dt: number; newtonIterations: number }) => { if (++nStep % stepLog === 0) console.log(`  step ${nStep} t ${t.toExponential(3)} dt ${s.dt.toExponential(2)} newton ${s.newtonIterations}${process.env.STEPWORST ? (() => { sim.s2.unpack(); const w = sim.s2.worstSteadiness(); return ` | least steady tube ${w.tube} cell ${w.cell} var ${w.variable} ${w.value.toExponential(1)}`; })() : ""} | ${((performance.now() - t0) / 1000).toFixed(0)}s`); } } : {}),
};
// Converged = every criterion met on CONV_STREAK consecutive iterations (one pass can be a dip in a noisy residual).
const streakNeeded = Number(env("CONV_STREAK", "2"));
const polishTol = Number(env("GRID_POLISH", "0"));
let polished = false;
let ledger: LedgerRow[] = [], conv = { ok: false, failing: [] as string[] }, streak = 0;
for (let it = 0; it < iters; it++) {
  const r = solver ? await sim.iterateAsync(solveOpts, solver) : sim.iterate(solveOpts);
  const d = legs.map((_, k) => sim.diag(k)), c = r.coupling!;
  if (r.error) console.log(`  Sol2D threw: ${r.error}`);
  if (!r.plasmaSteady) { const w = sim.s2.worstSteadiness(), l = legs[Math.max(w.tube, 0)]; console.log(`  least steady: tube ${w.tube} cell ${w.cell}/${l.n} (${(l.p.length - l.sc[Math.max(w.cell, 0)]).toExponential(2)} m from the target) variable ${w.variable}: ${w.value.toExponential(2)}`); }
  console.log(`it ${r.iteration}: pump gain ${r.pumpGainBefore.toFixed(3)}${r.pumpGain !== r.pumpGainBefore ? ` -> ${r.pumpGain.toFixed(3)}` : ""} | resid ${r.residual.toExponential(2)} change ${r.change.toExponential(2)}${molOn ? ` | D2 mismatch ${r.molMismatch.toExponential(2)} wall lag ${r.molWallLag.toExponential(2)} rescale x${Math.exp(r.molScale).toFixed(2)}` : ""} | Sol2D ${r.plasmaSteady ? "steady" : "NOT steady"} ${r.plasmaSteps} steps from dt ${r.dtStart.toExponential(0)} (${r.steadiness.toExponential(1)}) | fuel ${r.fuel.toExponential(2)}${sim.nsepControl === "gas" ? ` (= sinks; level x${r.level.toPrecision(6)})` : ""} core leak ${r.leak.toExponential(2)} far-SOL ionised ${r.farIon.toExponential(2)} pumped ${r.pumped.toExponential(2)} edge out/in ${((c.exchangeOut ?? 0) * 2 * Math.PI).toExponential(2)}/${((c.exchangeIn ?? 0) * 2 * Math.PI).toExponential(2)} /s | n_u0 ${(legs[fan.sep].u[0] / 1e20).toFixed(3)} | T_t ${d.map((x) => x.targetTemp.toFixed(1)).join(" ")} | front ${d.map((x) => x.frontDistance.toFixed(1)).join(" ")}${sim.simpleSol ? ` | far decay ${(sim.farDecay * 1e3).toFixed(2)} mm` : ""} | ${((performance.now() - t0) / 1000).toFixed(0)}s`);
  ledger = await ledgerOf(tol);
  conv = sim.converged(tol, ledger);
  const worst = (k: string) => Math.max(0, ...ledger.filter((x) => x.kind === k).map((x) => x.rel));
  const nuc = ledger.find((x) => x.name.startsWith("nuclei: external fuel"));
  console.log(`  ledger: worst handoff ${worst("handoff").toExponential(1)}, lag ${worst("lag").toExponential(1)}, balance ${worst("balance").toExponential(1)}, resolution ${worst("resolution").toExponential(1)}; nuclei closure ${nuc ? ((nuc.b - nuc.a) / nuc.scale).toExponential(2) : "-"}${conv.ok ? " | CONVERGED" : ` | open: ${conv.failing.length}`}`);
  if (ledger.some((x) => x.kind === "handoff" && !x.ok)) { printLedger(ledger); throw new Error("a hand-off identity failed: a bookkeeping bug, not a convergence issue"); }
  streak = conv.ok ? streak + 1 : 0;
  if (it >= 2 && streak >= streakNeeded) {
    // GRID_POLISH: the adaptive grid only moves when the ideal grid has drifted >= 1.5 cells, so a converged state sits
    // on a grid that depends on the path (2026-11-26: two converged SPARC states on different grids differed 28% in
    // core leak; on one fixed grid the answer was unique). Re-equidistribute on the converged solution and converge
    // again until the grid stops moving (largest face move < GRID_POLISH cells), so the grid is a function of the
    // solution only.
    if (polishTol > 0) {
      const move = sim.s2.regrid({ minMove: polishTol }); // remaps only when the move reaches polishTol
      console.log(`  grid polish: largest face move ${move.toFixed(3)} cells${move < polishTol ? " -> grid settled" : " -> regridded, iterating on"}`);
      if (move >= polishTol) { streak = 0; polished = false; continue; }
      polished = true;
    }
    break;
  }
  if ((it + 1) % 10 === 0) writeCkpt();
}
if (polishTol > 0 && !polished && conv.ok) conv = { ok: false, failing: ["grid polish: the grid had not settled"] };
// Report.
printLedger(ledger);
if (conv.ok && streak < streakNeeded) conv = { ok: false, failing: [`criteria met on ${streak} consecutive iteration(s), ${streakNeeded} required`] };
console.log(`converged ${conv.ok}${conv.ok ? "" : `: ${conv.failing.join("; ")}`}`);
// eslint-disable-next-line @typescript-eslint/no-explicit-any
const S = sim.summary() as Record<string, any>;
const d = legs.map((_, k) => sim.diag(k));
console.log(`power (MW): ` + ["target", "impurity", "hydrogen", "ionisation", "molecular", "otherSources", "friction", "neutralEnergy", "external", "residual"].map((k) => `${k} ${((S.power[k] ?? 0) / 1e6).toFixed(2)}`).join(" "));
console.log("depth(mm) | n_u T_u | T_t n_t | front 5eV / conduction (m above target) | target MW | particle resid");
d.forEach((x, i) => { const Pr = legs[i].profile(), cf = conductionFront(Pr, legs[i].p.length); console.log(`${depthsMm[i].toFixed(2).padStart(5)} | ${(Pr.n[0] / 1e20).toFixed(3)} ${Pr.T[0].toFixed(0)} | ${x.targetTemp.toFixed(2)} ${(x.targetDensity / 1e20).toFixed(2)} | ${x.frontDistance.toFixed(2)} / ${cf.peak.toFixed(2)} | ${(fan.total(i, x.balance.target + x.balance.flowWork) / 1e6).toFixed(2)} | ${kinetic ? "pinned" : x.particleResidual.toExponential(1)}`); });
const pump = S.pump;
console.log(`pump: atoms ${pump.nAtom.toExponential(2)} m^-3, D2 ${pump.nMolecule.toExponential(2)} m^-3 -> ${pump.pressure.toFixed(3)} Pa at the species' own temperatures; nominal speed atoms ${pump.speedNominal.atom.toFixed(2)} D2 ${pump.speedNominal.molecule.toFixed(2)} m^3/s, effective (nuclei) ${pump.speedEffective.toFixed(2)} m^3/s; Kallenbach 900 K equivalent ${pump.kallenbach900.toExponential(2)} Pa (divertor max ${S.divertorMax900.toExponential(2)} Pa)`);
if (S.molecules) console.log(`D2 /s: target ${S.molecules.fromTarget.toExponential(2)} wall ${S.molecules.fromWall.toExponential(2)} destroyed(tubes) ${S.molecules.destroyed.toExponential(2)} background ${S.molecules.background.toExponential(2)} pumped ${S.molecules.pumped.toExponential(2)}`);
// Flux-inferred divertor D2 pressure as CFS / Kallenbach define it: peak target-normal ion flux at the CFS-assumed
// 2.5 deg incidence over 1.52e23 (300 K) / 8.8e22 (900 K) m^-2 s^-1 Pa^-1; and with our wall angles.
const gPar = Math.max(...d.map((x) => Math.abs(x.targetFlux))), gGeo = Math.max(...d.map((x, i) => Math.abs(x.targetFlux) * Math.sin(fan.tubes[i].incidence))), s25 = Math.sin((2.5 * Math.PI) / 180);
const pFlux = { gParMax: gPar, cfs900: (gPar * s25) / 8.8e22, cfs300: (gPar * s25) / 1.52e23, geo900: gGeo / 8.8e22, incidenceDeg: fan.tubes.map((t) => (t.incidence * 180) / Math.PI) };
console.log(`flux-inferred divertor D2 pressure: peak Gamma_par ${gPar.toExponential(2)} m^-2 s^-1 -> 2.5 deg: ${pFlux.cfs900.toFixed(2)} Pa (900 K) / ${pFlux.cfs300.toFixed(2)} Pa (300 K); our wall angles: ${pFlux.geo900.toFixed(2)} Pa (900 K)`);
// Atom pressure n_n T_n: T_n the kinetic atoms' own (pinned) temperature, else the fixed atom temperature.
const fanP = legs.map((l, i) => { const Pr = l.profile(), L = l.p.length, kT = kinetic ? l.p.neutralPin?.temp : undefined, Tn = (k: number) => kT?.[k] ?? gas.atom.temp; let a = 0, w = 0; for (let k = 0; k < Pr.s.length; k++) if (L - Pr.s[k] < 5) { a += Pr.nn[k] * Tn(k) * Pr.area[k]; w += Pr.area[k]; } const N = Pr.s.length - 1, nT = Pr.nn[N]; return { nTgt: nT, pTgt: nT * Tn(N) * 1.602e-19, p1m: (w > 0 ? a / w : nT * Tn(N)) * 1.602e-19, xd: fan.tubes[i].xPointL.map((x) => L - x) }; });
console.log(`in-fan atoms (${kinetic ? "kinetic T_n" : `${gas.atom.temp} eV`}): last 5 m ${fanP.map((f) => f.p1m.toFixed(2)).join(" ")} Pa | target cell ${fanP.map((f) => f.pTgt.toFixed(1)).join(" ")} Pa | X-point(s) above target (m) ${fanP.map((f) => f.xd.map((x) => x.toFixed(1)).join("/")).join(" ")}`);
const r = sim.last!.coupling!, G = gas.grid, q4 = (a: ArrayLike<number>) => Array.from(a, (x) => Number(x.toPrecision(4)));
writeFileSync(out, JSON.stringify({
  version: 2, env: envOut, cz: P.cz, converged: conv.ok, failing: conv.failing, ledger, iteration: sim.iteration,
  fuel: sim.fuel, leak: sim.leak, farIon: sim.farIon, farDecay: sim.farDecay, farShadowLength: sim.farShadowLength, pumped: S.pumped, pumpGain: sim.pumpGain, pump, molecules: S.molecules, power: S.power, pFlux, fan: fanP,
  rows: S.rows, checkpoint: sim.checkpoint(),
  // Plain copies for older readers (comparison and plotting scripts): the tubes' plasma states and exchange backgrounds.
  state: legs.map((l) => ({ sf: Array.from(l.sf), u: Array.from(l.u) })), background: kinetic ? null : legs.map((l) => Array.from(l.p.neutralEscape!.background as Float64Array)),
  grid2d: { R0: G.Rc[0] - G.dR / 2, Z0: G.Zc[0] - G.dZ / 2, dR: G.dR, dZ: G.dZ, nR: G.nR, nZ: G.nZ, n: q4(r.neutral.n), nm: r.molecules ? q4(r.molecules.neutral.n) : null, wall: cfg.wall },
  paths: fan.tubes.map((t) => ({ R: Array.from(t.tube.R), Z: Array.from(t.tube.Z) })),
  profiles: legs.map((l, i) => { const Pr = l.profile(), t = fan.tubes[i].tube; return { s: q4(Pr.s), R: q4(Array.from(Pr.s, (s) => atLength(t, t.R, s))), Z: q4(Array.from(Pr.s, (s) => atLength(t, t.Z, s))), Te: q4(Pr.T), Ti: q4(Pr.Ti), n: q4(Pr.n), nn: q4(Pr.nn), prad: q4(Array.from(Pr.s, (_, k) => Pr.pImpurity[k] + Pr.pHydrogen[k])), sIz: q4(Pr.sIz) }; }),
}));
console.log(`linear solves: ${wck ? "wasm frontal" : "block Thomas"} ${JSON.stringify(sim.s2.linStats)}`);
writeCkpt(); // a restart point at the final state (the periodic checkpoint only fires every 10 iterations)
console.log(`wrote ${out}`);
// Exit explicitly: an open WebGPU device keeps the event loop alive (a finished kinetic run otherwise spins forever).
process.exit(0);
