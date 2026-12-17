"""Reference outputs of CFS's extended Lengyel model on StoneLab's example tokamak, for lengyel-example.test.ts
(and the GPU check in gpu/lengyel-gpu.test.ts).

Runs the reference implementation (github.com/cfs-energy/extended-lengyel on cfspopcon; the same chain of
cfspopcon algorithms CFS's published exhaust analysis runs) over scans around exampleTokamak (src/plasma/presets.ts)
and writes every output the port reproduces to fixtures/lengyel_reference.json.

The atomic data is the radas table StoneLab's port reads (fixtures/radas_ar_ne.json, radas 2025.6.2 at
n_e tau = 0.5 ms 1e20 m^-3), written back to radas-style netCDF in a temporary directory, so both sides integrate
the same L_z(T_e) and <Z>(T_e) curves.

Pinned reference (the versions this fixture was made with):
  extended_lengyel 0.1.3  git+https://github.com/cfs-energy/extended-lengyel.git@1f2c67be8b03955a5567bb36c4726546406d7910
  cfspopcon 7.2.0         git+https://github.com/cfs-energy/cfspopcon.git@57baea2c2654386da50acba78cc36111fcdc7947
  radas 2025.6.2, numpy 2.3.1, scipy 1.16.0, xarray 2025.7.1, pint 0.24.4, pint-xarray 0.5.1, Python 3.12

Run in any Python 3.12 environment with those pins (extended_lengyel creates a folder in its own install directory
on import, so that has to be writable), e.g. from packages/physics:
  uv venv /tmp/xl --python 3.12 && uv pip install --python /tmp/xl/bin/python \
    "extended_lengyel @ git+https://github.com/cfs-energy/extended-lengyel.git@1f2c67be8b03955a5567bb36c4726546406d7910" \
    "cfspopcon @ git+https://github.com/cfs-energy/cfspopcon.git@57baea2c2654386da50acba78cc36111fcdc7947" \
    radas==2025.6.2 numpy==2.3.1 scipy==1.16.0 xarray==2025.7.1 pint==0.24.4 pint-xarray==0.5.1 netCDF4
  /tmp/xl/bin/python -I test/plasma/make_lengyel_reference.py
"""

import json
import sys
import tempfile
import warnings
from importlib.metadata import version
from pathlib import Path

import numpy as np
import xarray as xr

warnings.filterwarnings("ignore")

import cfspopcon  # noqa: E402
from cfspopcon.unit_handling import convert_units, ureg  # noqa: E402
from cfspopcon.unit_handling.default_units import extend_default_units_map  # noqa: E402
from extended_lengyel.config import setup_impurities  # noqa: E402
from extended_lengyel.initialize import calc_flux_density_to_pascals_factor  # noqa: E402
from extended_lengyel.xr_helpers import item  # noqa: E402

HERE = Path(__file__).resolve().parent
ATOMIC = HERE / "fixtures" / "radas_ar_ne.json"
OUT = HERE / "fixtures" / "lengyel_reference.json"

# exampleTokamak (src/plasma/presets.ts), in StoneLab's input names. The test rebuilds every point with
# exampleTokamak(overrides) and checks it against these, so a change to the preset shows up as a test failure.
BASE = dict(
    majorRadius=4.5, minorRadius=1.2, magneticFieldOnAxis=11.0, plasmaCurrent=10e6, arealElongation=1.6,
    elongationRatioArealToPsi95=1.03, triangularityPsi95=0.35, averageIonMass=2.5, powerCrossingSeparatrix=100e6,
    separatrixElectronDensity=1.0e20, fractionOfPsolToDivertor=0.5, divertorBroadeningFactor=3.0,
    momentumLossFraction=0.5, targetAngleOfIncidence=3 * np.pi / 180, wallTemperature=900.0,
    sheathHeatTransmissionFactor=7.5, ratioOfUpstreamToAveragePoloidalField=1.4, conductionPrefactorInDivertor=7 / 4,
    conductionPrefactorInMainChamber=7 / 4, SOLConductionFraction=0.9, iterationsForLengyelModel=5, iterationsForAlphat=50,
)
# Connection lengths scale as 10 MA / I_p (L ~ q ~ 1/I_p), as in exampleTokamak.
L_AT_10MA, LXPT_AT_10MA = 100.0, 40.0
SCANNABLE = ["plasmaCurrent", "separatrixElectronDensity", "powerCrossingSeparatrix", "divertorBroadeningFactor",
             "momentumLossFraction", "magneticFieldOnAxis"]

# Outputs compared (the cfspopcon dataset names LengyelResult uses), in the units the port returns.
OUTPUTS = {
    "impurity_fraction": "", "radiated_fraction_above_xpt": "", "divertor_z_effective": "", "separatrix_z_effective": "",
    "divertor_entrance_electron_temp": "eV", "separatrix_electron_temp": "eV", "separatrix_total_pressure": "Pa",
    "SOL_power_loss_fraction": "", "SOL_radiated_power_fraction": "", "parallel_heat_flux_at_target": "W/m**2",
    "parallel_heat_flux_at_cc_interface": "W/m**2", "alpha_t": "", "q_parallel": "W/m**2", "lambda_q": "m",
    "target_electron_temp": "eV", "electron_temp_at_cc_interface": "eV",
    "SOL_power_loss_fraction_in_convection_layer": "", "sound_speed_at_target": "m/s",
    "electron_density_at_target": "m**-3", "parallel_ion_flux_to_target": "m**-2/s", "perp_ion_flux_to_target": "m**-2/s",
    "neutral_pressure_in_divertor": "Pa", "heat_flux_perp_to_target": "W/m**2",
    "flux_density_to_pascals_factor": "m**-2/s/Pa", "divertor_parallel_length": "m", "q_star": "",
    "cylindrical_safety_factor": "", "separatrix_average_poloidal_field": "T", "fieldline_pitch_at_omp": "",
}


# Three algorithms CFS's exhaust analysis registers on top of cfspopcon/extended_lengyel (arc_analysis/
# shared_calculations.py in Eich & Body et al., J. Plasma Phys. 92 E66 (2026), code at Zenodo 18869845; MIT License,
# Copyright 2026 Commonwealth Fusion Systems), copied verbatim in substance; they hold formulas, no device numbers.
# Their MIT License notice, which applies to these three functions:
#   Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
#   documentation files (the "Software"), to deal in the Software without restriction, including without limitation
#   the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and
#   to permit persons to whom the Software is furnished to do so, subject to the following conditions: The above
#   copyright notice and this permission notice shall be included in all copies or substantial portions of the
#   Software. THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT
#   LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT
#   SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION
#   OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
#   DEALINGS IN THE SOFTWARE.
# StoneLab's port follows this chain: note calc_safety_factor takes the separatrix-averaged B_pol with the areal
# elongation, where extended_lengyel's own calc_magnetic_field_and_safety_factor uses kappa_95.
@cfspopcon.Algorithm.register_algorithm(return_keys=["divertor_parallel_length"])
def calc_divertor_parallel_length(parallel_connection_length, parallel_connection_length_omp_to_xpt):
    """Divertor leg parallel connection length."""
    return parallel_connection_length - parallel_connection_length_omp_to_xpt


extend_default_units_map(dict(SOL_radiated_power_fraction=""))


@cfspopcon.Algorithm.register_algorithm(return_keys=["SOL_radiated_power_fraction"])
def calc_SOL_radiated_power_fraction(divertor_broadening_factor, SOL_power_loss_fraction):
    """SOL radiated power fraction accounting for divertor broadening."""
    return 1.0 - divertor_broadening_factor * (1.0 - SOL_power_loss_fraction)


@cfspopcon.Algorithm.register_algorithm(return_keys=["cylindrical_safety_factor", "separatrix_average_poloidal_field"])
def calc_safety_factor(magnetic_field_on_axis, major_radius, minor_radius, plasma_current, elongation_psi95, areal_elongation,
                       triangularity_psi95):
    """Cylindrical safety factor and separatrix-averaged poloidal field."""
    d = triangularity_psi95
    shaping_correction_1 = np.sqrt((1.0 + areal_elongation**2.0 * (1.0 + 2.0 * d**2.0 - 1.2 * d**3.0)) / 2.0)
    separatrix_average_poloidal_field = convert_units(
        ureg.mu_0 * plasma_current / (2.0 * np.pi * minor_radius * shaping_correction_1), ureg.T)
    shaping_correction_2 = np.sqrt((1.0 + elongation_psi95**2.0 * (1.0 + 2.0 * d**2.0 - 1.2 * d**3.0)) / 2.0)
    poloidal_circumference = 2.0 * np.pi * minor_radius * shaping_correction_2
    cylindrical_safety_factor = convert_units(
        magnetic_field_on_axis / (ureg.mu_0 * plasma_current / poloidal_circumference) * minor_radius / major_radius
        * shaping_correction_2, ureg.dimensionless)
    return cylindrical_safety_factor, separatrix_average_poloidal_field


@cfspopcon.Algorithm.register_algorithm(return_keys=["flux_density_to_pascals_factor"])
def calc_flux_density_to_pascals_factor_scalar(ion_mass, ratio_of_molecular_to_ion_mass=2.0, wall_temperature=300.0 * ureg.K):
    """calc_flux_density_to_pascals_factor on scalar inputs (as CFS's own analysis patches it for xarray inputs)."""
    return calc_flux_density_to_pascals_factor(item(ion_mass), item(ratio_of_molecular_to_ion_mass), item(wall_temperature))


ALGORITHM = cfspopcon.CompositeAlgorithm.from_list([
    "calc_elongation_at_psi95_from_areal_elongation", "calc_inverse_aspect_ratio", "calc_f_shaping_for_qstar",
    "calc_plasma_surface_area", "calc_q_star_from_plasma_current", "calc_divertor_parallel_length", "calc_safety_factor",
    "calc_B_pol_omp", "calc_B_tor_omp", "calc_fieldline_pitch_at_omp", "read_atomic_data",
    "build_CzLINT_for_seed_impurities", "build_mean_charge_for_seed_impurities",
    "build_CzLINT_for_fixed_impurities", "build_mean_charge_for_fixed_impurities", "calc_kappa_e0",
    "calc_target_electron_temp_from_cc_fit", "calc_power_loss_from_cc_fit", "calc_electron_temp_from_cc_fit",
    "run_extended_lengyel_model_with_S_Zeff_and_alphat_correction", "calc_SOL_radiated_power_fraction",
    "calc_sound_speed_at_target", "calc_target_density", "calc_flux_density_to_pascals_factor_scalar",
    "calc_parallel_to_perp_factor", "calc_ion_flux_to_target", "calc_divertor_neutral_pressure",
    "calc_heat_flux_perp_to_target",
])


def write_radas_dir(root: Path) -> None:
    """StoneLab's radas JSON back to the netCDF layout cfspopcon's AtomicData reads (only what the Lengyel model uses;
    the coronal fields AtomicData insists on are filled with the equilibrium ones, which the model never reads)."""
    (root / "output").mkdir(parents=True)
    for name, sp in json.loads(ATOMIC.read_text()).items():
        Te, ne = np.array(sp["Te"]), np.array(sp["ne"])
        Lz = np.array(sp["equilibrium_Lz"])[:, :, None]
        Z = np.array(sp["equilibrium_mean_charge"])[:, :, None]
        dims = ("dim_electron_temp", "dim_electron_density", "dim_ne_tau")
        ds = xr.Dataset(
            {
                "ne_tau": ("dim_ne_tau", [sp["ne_tau"]], {"units": "second / meter ** 3"}),
                "reference_electron_density": ((), 1e20, {"units": "1 / meter ** 3"}),
                "reference_electron_temp": ((), 100.0, {"units": "electron_volt"}),
                "equilibrium_Lz": (dims, Lz, {"units": "meter ** 3 * watt"}),
                "equilibrium_mean_charge_state": (dims, Z),
                "coronal_Lz": (dims[:2], Lz[:, :, 0], {"units": "meter ** 3 * watt"}),
                "coronal_mean_charge_state": (dims[:2], Z[:, :, 0]),
            },
            coords={"dim_electron_temp": Te, "dim_electron_density": ne, "dim_ne_tau": [sp["ne_tau"]]},
            attrs={"atomic_number": sp["atomic_number"], "species_name": name, "radas_version": sp["radas_version"]},
        )
        ds.to_netcdf(root / "output" / f"{name}.nc")


def run(radas_dir: Path, scans: dict[str, np.ndarray], seed: list[tuple[str, float]], fixed: list[tuple[str, float]]) -> dict:
    """One vectorised run over the points of a case (every scanned input is an array along dim_point)."""
    n = len(next(iter(scans.values())))
    p = {**BASE}
    for k, v in scans.items():
        p[k] = xr.DataArray(np.asarray(v, dtype=float), dims="dim_point")
    Ip = p["plasmaCurrent"]
    q = ureg.Quantity
    ds = xr.Dataset()
    ds["major_radius"] = q(p["majorRadius"], "m")
    ds["minor_radius"] = q(p["minorRadius"], "m")
    ds["magnetic_field_on_axis"] = p["magneticFieldOnAxis"] * ureg.T
    ds["plasma_current"] = Ip * ureg.A
    ds["areal_elongation"] = p["arealElongation"]
    ds["elongation_ratio_areal_to_psi95"] = p["elongationRatioArealToPsi95"]
    ds["triangularity_psi95"] = p["triangularityPsi95"]
    ds["average_ion_mass"] = q(p["averageIonMass"], "amu")
    ds["ion_mass"] = ds["average_ion_mass"]
    ds["power_crossing_separatrix"] = p["powerCrossingSeparatrix"] * ureg.W
    ds["separatrix_electron_density"] = p["separatrixElectronDensity"] * ureg.m**-3
    ds["fraction_of_P_SOL_to_divertor"] = p["fractionOfPsolToDivertor"]
    ds["divertor_broadening_factor"] = p["divertorBroadeningFactor"] * ureg.dimensionless
    ds["parallel_connection_length"] = L_AT_10MA * (10e6 / Ip) * ureg.m
    ds["parallel_connection_length_omp_to_xpt"] = LXPT_AT_10MA * (10e6 / Ip) * ureg.m
    ds["SOL_momentum_loss_fraction"] = p["momentumLossFraction"] * ureg.dimensionless
    ds["target_angle_of_incidence"] = q(p["targetAngleOfIncidence"], "radian")
    ds["wall_temperature"] = q(p["wallTemperature"], "K")
    ds["sheath_heat_transmission_factor"] = p["sheathHeatTransmissionFactor"]
    ds["ratio_of_upstream_to_average_poloidal_field"] = p["ratioOfUpstreamToAveragePoloidalField"]
    ds["conduction_prefactor_in_divertor"] = p["conductionPrefactorInDivertor"]
    ds["conduction_prefactor_in_main_chamber"] = p["conductionPrefactorInMainChamber"]
    ds["SOL_conduction_fraction"] = p["SOLConductionFraction"]
    ds["iterations_for_Lengyel_model"] = int(p["iterationsForLengyelModel"])
    ds["iterations_for_alphat"] = int(p["iterationsForAlphat"])
    ds["radas_dir"] = radas_dir
    # Seed and fixed species share the dim_species coordinate: build them in one Dataset (an outer join, as
    # extended_lengyel's read_config does), so each list is NaN-padded to the union and the integrators drop the
    # padding. Assigning them one at a time into ds would left-join the fixed list onto the seed species and drop it.
    imp = {}
    for kind, lst in (("seed", seed), ("fixed", fixed)):
        imp[f"{kind}_impurity_species"], imp[f"{kind}_impurity_weights"] = setup_impurities(
            [s.capitalize() for s, _ in lst], [w for _, w in lst])
    ds = xr.merge([ds, xr.Dataset(imp)])
    ds = ALGORITHM.update_dataset(ds)

    out = {}
    for k, unit in OUTPUTS.items():
        v = ds[k]
        v = v.pint.to(unit) if hasattr(v.data, "units") else v
        mag = np.asarray(v.pint.dequantify().broadcast_like(xr.DataArray(np.zeros(n), dims="dim_point")).values, dtype=float)
        out[k] = [None if np.isnan(x) else float(x) for x in mag]
    return {
        "seed": [{"species": s, "weight": w} for s, w in seed],
        "fixed": [{"species": s, "weight": w} for s, w in fixed],
        "inputs": {k: [float(x) for x in v] for k, v in scans.items()},
        "outputs": out,
    }


def main() -> None:
    ar = [("argon", 1.0)]
    lin = lambda a, b, n: np.linspace(a, b, n)  # noqa: E731
    cases: dict[str, tuple[dict[str, np.ndarray], list, list]] = {
        # The nominal point and two lower-current, denser points (the GPU test's three points).
        "points": ({"plasmaCurrent": [10e6, 9e6, 8e6], "separatrixElectronDensity": [1.0e20, 1.1e20, 1.4e20]}, ar, []),
        "nsep_scan": ({"separatrixElectronDensity": lin(0.5e20, 1.5e20, 50)}, ar, []),
        "Psep_scan": ({"powerCrossingSeparatrix": lin(50e6, 200e6, 50)}, ar, []),
        "Ip_scan": ({"plasmaCurrent": lin(8e6, 12e6, 25)}, ar, []),
        "fmom_scan": ({"momentumLossFraction": lin(0.3, 0.7, 25)}, ar, []),
        "B0_scan": ({"magneticFieldOnAxis": lin(10.0, 12.0, 11)}, ar, []),
        # Argon seed over a fixed neon background, and an argon + neon seed mixture.
        "nsep_scan_ne_background": ({"separatrixElectronDensity": lin(0.6e20, 1.6e20, 26)}, ar, [("neon", 0.002)]),
        "Psep_scan_ar_ne_mix": ({"powerCrossingSeparatrix": lin(60e6, 200e6, 26)}, [("argon", 1.0), ("neon", 0.5)], []),
    }
    for Ip, ns in [(10e6, 1.0e20), (9e6, 1.1e20), (8e6, 1.4e20)]:
        b = lin(1.0, 10.0, 50)
        cases[f"b_scan_Ip{Ip / 1e6:.0f}"] = (
            {"divertorBroadeningFactor": b, "plasmaCurrent": np.full_like(b, Ip), "separatrixElectronDensity": np.full_like(b, ns)}, ar, [])

    with tempfile.TemporaryDirectory() as tmp:
        radas_dir = Path(tmp) / "radas_dir"
        write_radas_dir(radas_dir)
        result = {name: run(radas_dir, *c) for name, c in cases.items()}

    pkgs = ["extended_lengyel", "cfspopcon", "radas", "numpy", "scipy", "xarray", "pint", "pint-xarray"]
    meta = {
        "generator": "test/plasma/make_lengyel_reference.py",
        "reference": {
            "extended_lengyel": "git+https://github.com/cfs-energy/extended-lengyel.git@1f2c67be8b03955a5567bb36c4726546406d7910",
            "cfspopcon": "git+https://github.com/cfs-energy/cfspopcon.git@57baea2c2654386da50acba78cc36111fcdc7947",
        },
        "versions": {k: version(k) for k in pkgs} | {"python": sys.version.split()[0]},
        "atomic_data": "fixtures/radas_ar_ne.json at 1e20 m^-3",
        "base": BASE,
        "connection_length_at_10MA_m": [L_AT_10MA, LXPT_AT_10MA],
    }
    OUT.write_text(json.dumps({"meta": meta, "cases": result}, indent=None, separators=(",", ":")) + "\n")
    n = sum(len(c["outputs"]["impurity_fraction"]) for c in result.values())
    nom = result["points"]["outputs"]
    print(f"{n} points -> {OUT}")
    print({k: nom[k][0] for k in ["impurity_fraction", "neutral_pressure_in_divertor", "alpha_t", "separatrix_electron_temp"]})


if __name__ == "__main__":
    main()
