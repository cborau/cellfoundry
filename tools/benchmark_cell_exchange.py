"""Matched GPU timings and independent mass checks for CELL_EXCHANGE_CORRECTION.

Run python tools/benchmark_cell_exchange.py --output result_files/exchange.json
The closed grid uses normalized length and amount units. Each repeat starts
from the same host populations. The timed interval includes grid publication,
CELL exchange, all diffusion substeps, error checks, commit and accounting.
No movement, division, reactions, reservoirs, de novo synthesis or exports.
"""

import argparse
import json
import math
from pathlib import Path
import platform
import sys
import time

import numpy as np
import pyflamegpu as fg

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from helper_module import validate_diffusion_parameters
from manual_tests.validate_multiscale_diffusion import build_transport_model, reference_step


DIMS = [50, 40, 25]
VOXELS = math.prod(DIMS)
DIFFUSION = [0.6, 0.25, 0.1]
PRODUCTION = [1., 0., 0.]
UPTAKE = [1., 0.125, 0.5]
CONCENTRATIONS = [0.3, 0.6, 0.25]
# Two low-stock cell types and one with enough for every main step.
STOCK = np.array([0.05, 0.12, 4.0])
VOLUME = 1 / 32
RADIUS = (3 * VOLUME / (4 * math.pi)) ** (1 / 3)
STEPS = 4
SUBSTEPS = 8
SEED = 374


def case(n, percent):
    """Shuffle each full or partial layer of cells over the same grid."""
    rng = np.random.default_rng(SEED)
    voxel = np.concatenate([rng.permutation(VOXELS) for _ in range(math.ceil(n / VOXELS))])[:n]
    low = round(percent * n / 100)
    types = np.full(n, 2, dtype=int)
    types[rng.permutation(n)[:low]] = np.arange(low) % 2
    return voxel, types


def reference(voxel, types):
    """Float64 no-flux stencil and bisection of the per-voxel mass balance.

    Within a voxel, equal starting pools and kinetic parameters give equal
    trajectories. Three counts per voxel suffice for all population sizes.
    """
    hist = np.bincount(types * VOXELS + voxel, minlength=3 * VOXELS).reshape(3, -1)
    count = hist.sum(axis=0)
    # Start with exactly the field and amounts uploaded to float32 agents.
    initial = np.asarray(CONCENTRATIONS, dtype=np.float32).astype(float)
    m = np.float32(STOCK * VOLUME).astype(float)
    field = np.broadcast_to(initial[:, None], (3, VOXELS)).copy()
    pools = np.broadcast_to(m[:, None], (3, VOXELS)).copy()
    uptake = np.zeros((2, VOXELS))
    h = 1 / SUBSTEPS
    coeff = np.broadcast_to(np.array(DIFFUSION)[:, None, None, None], (3, *DIMS))
    for _ in range(STEPS * SUBSTEPS):
        field = reference_step(field.reshape(3, *DIMS), coeff, [1.] * 3, h, [0.] * 3).reshape(3, -1)
        # Cell secretion is h*V*(1-2*C) for species 0, with a finite net cap.
        lo, hi = np.zeros(VOXELS), field[0] + count * h * VOLUME
        for _ in range(40):
            mid = (lo + hi) / 2
            q = np.minimum(pools, h * VOLUME * (1 - 2 * mid))
            upper = mid - field[0] > (hist * q).sum(axis=0)
            hi[upper] = mid[upper]
            lo[~upper] = mid[~upper]
        field[0] = (lo + hi) / 2
        pools -= np.minimum(pools, h * VOLUME * (1 - 2 * field[0]))
        k = h * VOLUME * np.array(UPTAKE[1:])[:, None]
        field[1:] /= 1 + k * count
        uptake += k * field[1:]
    amounts = np.vstack([pools[types, voxel], uptake[:, voxel]])
    initial_total = initial * VOXELS
    initial_total[0] += m[types].sum()
    np.testing.assert_allclose(field.sum(axis=1) + amounts.sum(axis=1), initial_total,
                               atol=1e-6, rtol=1e-10)
    return field, amounts


class Trial:
    def __init__(self, correction, capacity):
        no_flux = [[-1.] * 6 for _ in range(3)]
        ns = dict(N_SPECIES=3, ECM_POPULATION_SIZE=VOXELS, ECM_AGENTS_PER_DIR=DIMS,
                  TIME_STEP=1., TIME_STEP_DIFFUSION=[1 / SUBSTEPS] * 3, DIFFUSION_CFL_SAFETY=0.9,
                  DIFFUSION_MAX_SUBSTEPS=10000, ECM_DEGRADATION_RATE_MULTI=[0.] * 3,
                  HETEROGENEOUS_DIFFUSION=False, DIFFUSION_COEFF_MULTI=DIFFUSION,
                  MOVING_BOUNDARIES=False, DIFFUSION_MIN_SPACING=[1.] * 3,
                  INIT_ECM_CONCENTRATION_VALS=CONCENTRATIONS, INIT_ECM_SAT_CONCENTRATION_VALS=[1.] * 3,
                  INCLUDE_CELLS=True, INCLUDE_FIBRE_NETWORK=False, INCLUDE_LUMEN=False,
                  DIFFUSION_EARLY_EXIT=[False] * 3, DIFFUSION_CHECK_INTERVAL=100,
                  DIFFUSION_REL_TOL=1e-5, DIFFUSION_ABS_TOL=1e-8, DE_NOVO_PRODUCTION=[0] * 3,
                  ECM_VOXEL_VOLUME=1., CELL_EXCHANGE_CORRECTION=correction,
                  CELL_EXCHANGE_CAPACITY=None, MAX_EXPECTED_N_CELLS=capacity,
                  INIT_CELL_CONSUMPTION_RATES=UPTAKE, INIT_CELL_PRODUCTION_RATES=PRODUCTION,
                  INIT_CELL_REACTION_RATES=[0.] * 3, BOUNDARY_CONC_INIT_MULTI=no_flux,
                  BOUNDARY_CONC_FIXED_MULTI=no_flux, L0_x=DIMS[0] - 1, L0_y=DIMS[1] - 1, L0_z=DIMS[2] - 1)
        ns["DIFFUSION_GROUPS"] = validate_diffusion_parameters(ns)
        self.model, self.grid, self.cell, self.engine = build_transport_model(ns, [1.] * 3)
        self.model.newLayer("ECM_Locations").addAgentFunction("ECM", "ecm_grid_location_data")
        self.engine.add_layers()
        self.sim = fg.CUDASimulation(self.model)
        self.sim.SimulationConfig().random_seed = SEED
        self.ecm = fg.AgentVector(self.grid, VOXELS)
        for j, xyz in enumerate(np.ndindex(*DIMS)):
            node = self.ecm[j]
            node.setVariableInt("grid_lin_id", j)
            for axis, key, value in zip("xyz", "ijk", xyz):
                node.setVariableFloat(axis, value)
                node.setVariableUInt8("grid_" + key, value)
            node.setVariableArrayFloat("C_sp", CONCENTRATIONS)
            node.setVariableArrayFloat("C_sp_sat", [1.] * 3)
        self.cells = fg.AgentVector(self.cell, 0)

    def populate(self, voxel, types):
        """Set a matched, reproducible population before the timed runs."""
        self.cells.resize(len(voxel))
        xyz = np.column_stack(np.unravel_index(voxel, DIMS))
        for j, (item, position, kind) in enumerate(zip(self.cells, xyz, types)):
            item.setVariableInt("id", j)
            for axis, coord in zip("xyz", position):
                item.setVariableFloat(axis, float(coord))
            item.setVariableFloat("radius", RADIUS)
            item.setVariableArrayFloat("k_consumption", UPTAKE)
            item.setVariableArrayFloat("k_production", PRODUCTION)
            item.setVariableArrayFloat("M_sp", [STOCK[kind] * VOLUME, 0., 0.])
            item.setVariableArrayFloat("C_sp", [STOCK[kind], 0., 0.])

    def run(self):
        self.sim.resetStepCounter()
        self.sim.setPopulationData(self.ecm)
        self.sim.setPopulationData(self.cells)
        # The final CELL error reduction synchronizes each step with the host.
        # Use a high-resolution clock around the complete integration interval.
        ticks = [time.perf_counter()]
        for _ in range(STEPS):
            self.sim.step()
            ticks.append(time.perf_counter())
        assert self.sim.getStepCounter() == STEPS and self.engine.clocks[0].condition.last_count == SUBSTEPS
        return dict(steps_ms=(np.diff(ticks) * 1000).tolist(), elapsed_ms=(ticks[-1] - ticks[0]) * 1000)

    def errors(self, expected, types):
        grid, cells = fg.AgentVector(self.grid, 0), fg.AgentVector(self.cell, 0)
        self.sim.getPopulationData(grid)
        self.sim.getPopulationData(cells)
        field = np.full((3, VOXELS), np.nan)
        amounts = np.full((3, len(types)), np.nan)
        for node in grid:
            field[:, node.getVariableInt("grid_lin_id")] = node.getVariableArrayFloat("C_sp")
        for cell in cells:
            amounts[:, cell.getVariableInt("id")] = cell.getVariableArrayFloat("M_sp")
        assert np.isfinite(field).all() and np.isfinite(amounts).all()
        assert field.min() >= 0 and amounts.min() >= 0
        start = np.float32(CONCENTRATIONS).astype(float) * VOXELS
        start[0] += np.float32(STOCK[types] * VOLUME).sum(dtype=float)
        residual = field.sum(axis=1) + amounts.sum(axis=1) - start
        reference_field, reference_pools = expected
        field_error = abs(field - reference_field)
        pool_error = abs(amounts - reference_pools)
        relative = abs(residual) / start
        assert max(relative) < 1e-5, relative
        if self.engine.correction:
            assert field_error.max() < 5e-6 and pool_error.max() < 5e-6
        return dict(initial_mass=start.tolist(), signed_mass_error=residual.tolist(),
                    relative_mass_error=relative.tolist(), min_field=float(field.min()),
                    min_amount=float(amounts.min()), field_linf=field_error.max(axis=1).tolist(),
                    pool_linf=pool_error.max(axis=1).tolist(),
                    species0_field_relative_l1=float(field_error[0].sum() / abs(reference_field[0]).sum()),
                    species0_mean_absolute_pool_error=float(pool_error[0].mean()))


def measure(trials, n, percent, repeats):
    voxel, types = case(n, percent)
    expected = reference(voxel, types)
    samples = {key: [] for key in trials}
    for trial in trials.values():
        trial.populate(voxel, types)
        trial.run()
    for iteration in range(repeats):
        order = ["on", "off"] if iteration % 2 else ["off", "on"]
        for key in order:
            samples[key].append(trials[key].run())
    occupancy = np.bincount(voxel[types != 2], minlength=VOXELS)
    result = dict(cells=n, percent_at_risk=percent, candidates=int(occupancy.sum()),
                  one_candidate_nodes=int((occupancy == 1).sum()), multiple_candidate_nodes=int((occupancy > 1).sum()),
                  max_candidates_per_node=int(occupancy.max()))
    for key, trial in trials.items():
        errors = trial.errors(expected, types)
        totals = [x["elapsed_ms"] for x in samples[key]]
        result[key] = dict(median_ms=float(np.median(totals)), iqr_ms=np.percentile(totals, [25, 75]).tolist(),
                           samples=samples[key], **errors)
    result["overhead_percent"] = 100 * (result["on"]["median_ms"] / result["off"]["median_ms"] - 1)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--cells", nargs="+", type=int, default=[1000, 10000, 100000, 500000, 1000000])
    parser.add_argument("--risk", nargs="+", type=int, default=[10, 0, 100])
    parser.add_argument("--repeats", type=int, default=20)
    args = parser.parse_args()
    if min(args.cells) <= 0 or args.repeats < 1 or not 0 <= min(args.risk) <= max(args.risk) <= 100:
        parser.error("Use positive counts and repeats and percentages between 0 and 100")
    report = dict(python=platform.python_version(), pyflamegpu=fg.VERSION_FULL, grid=DIMS, steps=STEPS,
                  substeps=SUBSTEPS, seed=SEED, repeats=args.repeats, capacity=max(args.cells),
                  seconds_per_step=1.0, early_exit=False, warmups_per_setting=1,
                  saturation=[1.] * 3, reference="float64 diffusion and 40 bisection iterations",
                  voxel_volume=1, cell_volume=VOLUME, initial_field=CONCENTRATIONS, stock=STOCK.tolist(),
                  uptake=UPTAKE, production=PRODUCTION, diffusion=DIFFUSION, cases=[])
    args.output.parent.mkdir(exist_ok=True, parents=True)
    trials = {key: Trial(key == "on", max(args.cells)) for key in ("off", "on")}
    for pct in args.risk:
        for n in args.cells:
            result = measure(trials, n, pct, args.repeats)
            report["cases"].append(result)
            args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + chr(10), encoding="utf-8")
            print(f"{n} cells, {pct}% at risk | off {result['off']['median_ms']:.3f} ms | "
                  f"on {result['on']['median_ms']:.3f} ms | overhead {result['overhead_percent']:+.1f}%", flush=True)


if __name__ == "__main__":
    main()
