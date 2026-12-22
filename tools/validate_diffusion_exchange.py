"""Verify the production CELL/ECM exchange and stopping policy on small GPU grids.

Run python tools/validate_diffusion_exchange.py --output exchange.json
Add --benchmark for a 600-second parent step and an independent NumPy check.
No changes to model.py, RTC literals or the configured production grid.
"""

import argparse
import json
import math
from pathlib import Path
import platform
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.validate_multiscale_diffusion import reference_step, run_gpu


UNIT_RADIUS = (3 / (4 * math.pi)) ** (1 / 3)
CENTER = (1, 1, 1)


def unit_cell(**values):
    return dict(position=CENTER, radius=UNIT_RADIUS, **values)


def amounts(meta):
    return np.array([cell["M_sp"] for cell in meta["cells"]])


def check_crowding():
    initial = np.zeros((1, 3, 3, 3))
    initial[0, 1, 1, 1] = 1
    live = unit_cell(k_consumption=[1.5])
    dead = unit_cell(dead=True, k_consumption=[100], M_sp=[2], C_sp=[2])
    field, info = run_gpu(initial, [0], [1] * 3, 1, [1], 1, cells=[live, live, dead])
    # Individual proposals would each claim 1 - 1/(1+1.5) = 0.6 units.
    # The joint backward Euler solution has C = 1/(1+1.5+1.5).
    np.testing.assert_allclose(field, initial / 4, atol=1e-7)
    np.testing.assert_allclose(amounts(info)[:, 0], [0.375, 0.375, 2], atol=1e-7)
    return dict(voxel=float(field.sum()), live_amounts=amounts(info)[:2, 0].tolist(),
                closed_mass_error=float(abs(field.sum() + amounts(info)[:2].sum() - 1)))


def check_automatic_clocks():
    """The CFL budget alone triggers checks. Only the settled group stops."""
    initial = np.ones((3, 3, 3, 3))
    # 128 cells share a supplied node. Their uptake totals 2 units/s. The
    # second species decays everywhere. All cells compete for the third,
    # with only one unit in their voxel and no diffusion to refill it.
    cells = [dict(position=(0, 1, 1), radius=UNIT_RADIUS, k_consumption=[1 / 64, 0, 1 / 64])
             for _ in range(128)]
    field, info = run_gpu(initial, [60, 30, 0], [1] * 3, 1, None, 2, cells=cells,
                          fixed=[[-1, 1, -1, -1, -1, -1], [-1] * 6, [-1] * 6],
                          decay=[0, 1, 0])
    assert info["substeps"] == [400, 200, 1], info
    assert info["actual_substeps"] == [[100, 200, 1]] * 2
    assert not any(info["roundoff_stops"])
    np.testing.assert_array_equal(field[0], initial[0])
    np.testing.assert_allclose(field[1], math.exp(-2), rtol=2e-5)
    remaining = initial[2].copy()
    remaining[0, 1, 1] = (1 + 128 / 64) ** -2
    np.testing.assert_allclose(field[2], remaining, rtol=2e-6)
    np.testing.assert_allclose(amounts(info)[:, 0], 1 / 32, rtol=1e-6)
    np.testing.assert_array_equal(amounts(info)[:, 1], 0)
    np.testing.assert_allclose(amounts(info)[:, 2], (1 - 1 / 9) / 128, rtol=2e-6)
    error = abs(float(field[2, 0, 1, 1] + amounts(info)[:, 2].sum()) - 1)
    assert error < 2e-6
    return dict(planned=info["substeps"], executed=info["actual_substeps"],
                cells=len(cells), supplied_uptake=float(amounts(info)[:, 0].sum()),
                closed_voxel=float(field[2, 0, 1, 1]), closed_mass_error=error)


def check_depletion():
    """Analytic, closed, unit-volume voxel. Include a very stiff sink."""
    initial = np.zeros((1, 3, 3, 3))
    initial[0, 1, 1, 1] = 1
    results = []
    for rate, n in [(3.0, 1000), (3.0e6, 17000)]:
        field, info = run_gpu(initial, [0], [1] * 3, 1, [1 / n], 1,
                              cells=[unit_cell(k_consumption=[rate])], early_exit=[True])
        exact = (1 + rate / n) ** (-n)
        amount = amounts(info)[0, 0]
        np.testing.assert_allclose([field.sum(), amount], [exact, 1 - exact], atol=3e-6)
        results.append(dict(rate=rate, planned=n, executed=info["actual_substeps"][0][0],
                            voxel=float(field.sum()), uptake=float(amount),
                            closed_mass_error=float(abs(field.sum() + amount - 1))))
    return results


def check_mixed_exchange():
    """Compare heterogeneous diffusion with two cells and three different pools."""
    grid = np.indices((4, 3, 3))
    initial = np.stack([0.3 + 0.2 * grid[0], 0.1 + 0.02 * grid[1], 0.0 * grid[0]])
    diffusion = np.stack([0.2 + 0.05 * grid[0], 0.1 + 0.1 * grid[1], 0.0 * grid[0]])
    uptake = np.array([2.0, 0.25, 0.2])
    cells = [unit_cell(k_consumption=uptake),
             unit_cell(k_production=[0, 2, 2], M_sp=[0, 0.6, 0], C_sp=[0, 0.6, 0])]
    field, info = run_gpu(initial, diffusion, [1] * 3, 1, [0.1, 0.1, 1], 1,
                          heterogeneous=True, cells=cells, saturation=[1, 2, 1], de_novo=[0, 0, 1],
                          early_exit=[True, False, False], check_interval=2)
    assert info["groups"] == [[0], [1], [2]] and info["actual_substeps"] == [[10, 10, 1]]
    # Independent reference: explicitly debit/credit each cell after every
    # substep. Unit volumes, T=1. The finite source is capped at 0.6/2=0.3.
    reference = initial.copy()
    pools = np.array([[0., 0., 0.], [0., 0.6, 0.]])
    for s, (count, production, saturation) in enumerate([(10, 0, 1), (10, 0.3, 2), (1, 2, 1)]):
        i = (s,) + CENTER
        h = 1 / count
        for _ in range(count):
            reference[s:s+1] = reference_step(reference[s:s+1], diffusion[s:s+1], [1] * 3, h, [0])
            reference[i] = (reference[i] + h * production * saturation) / (1 + h * (production + uptake[s]))
            pools[0, s] += h * uptake[s] * reference[i]
            if s != 2:
                pools[1, s] -= h * production * (saturation - reference[i])
    np.testing.assert_allclose(field, reference, rtol=2e-6, atol=2e-7)
    np.testing.assert_allclose(amounts(info), pools, atol=3e-7)
    np.testing.assert_allclose([c["C_sp"] for c in info["cells"]], pools, atol=3e-7)
    totals = field.sum(axis=(1, 2, 3)) + amounts(info).sum(axis=0)
    start = initial.sum(axis=(1, 2, 3)) + [0, 0.6, 0]
    np.testing.assert_allclose(totals[:2], start[:2], atol=2e-6)
    return dict(field_linf=float(np.max(abs(field - reference))),
                pool_linf=float(np.max(abs(amounts(info) - pools))),
                closed_mass_errors=abs(totals[:2] - start[:2]).tolist(),
                de_novo_mass_gain=float(totals[2] - start[2]))


def check_supplied_voxels():
    """Fixed faces and vessel floors replenish uptake during skipped time."""
    initial = np.ones((3, 3, 3, 3))
    initial[1:] = 0
    floors = np.full_like(initial, -1.0)
    floors[0, 2, 1, 1] = 1
    fixed = [[-1, 1, -1, -1, -1, -1], [-1] * 6, [-1] * 6]
    cell = dict(radius=UNIT_RADIUS, k_consumption=[3, 0, 0])
    cells = [dict(cell, position=(0, 1, 1), k_reaction=[0.125, 0.25, 0]),
             dict(cell, position=(2, 1, 1))]
    results = []
    for stop in (False, True):
        field, info = run_gpu(initial, [0.2, 0, 0], [1] * 3, 2, [0.004] * 3, 2,
                              cells=cells, floors=floors, fixed=fixed, early_exit=[stop, False, stop])
        np.testing.assert_array_equal(field, initial)
        # 6 units supplied per cell each interval, then apply the intracellular
        # reactions exactly once: 6*0.75=4.5, (4.5+6)*0.75=7.875.
        np.testing.assert_allclose(amounts(info), [[7.875, 6.1875, 0], [12, 0, 0]], atol=2e-6)
        expected = [100, 500] if stop else [500]
        assert info["actual_substeps"] == [expected] * 2, info
        assert not any(info["roundoff_stops"])
        results.append(amounts(info))
    np.testing.assert_array_equal(*results)
    return dict(early_counts=info["actual_substeps"], groups=info["groups"],
                replenished_uptake=float(results[1][1, 0]), pool_linf=float(np.max(abs(results[1] - results[0]))))


def check_supply_release():
    """Rebuild the coefficients and stopping decision after a supply disappears."""
    initial = np.zeros((1, 3, 3, 3))
    cell = dict(position=(0, 1, 1), radius=UNIT_RADIUS, k_consumption=[1])
    field, info = run_gpu(initial, [0], [1] * 3, 1, [0.002], 2, cells=[cell], early_exit=[True],
                          initial_boundary=[[-1, 1, -1, -1, -1, -1]])
    assert info["actual_substeps"] == [[100], [500]], info
    expected = (1 + 1 / 500) ** -500
    final = float(field[0, 0, 1, 1])
    uptake = float(amounts(info)[0, 0])
    # First interval: one unit from the reservoir. Second interval: only
    # what the cell actually removes from the now isolated unit voxel.
    np.testing.assert_allclose([final, uptake], [expected, 2 - expected], atol=2e-6)
    return dict(executed=info["actual_substeps"], voxel=final, uptake=uptake,
                closed_interval_error=abs(final + uptake - 2))


def check_exchange_balance():
    """A small concentration drift can still account for the entire net uptake."""
    initial = np.ones((3, 3, 3, 3))
    initial[1:] = 0
    args = (initial, [0] * 3, [1] * 3, 1, [0.001, 1, 1], 1)
    cells = [unit_cell(k_consumption=[0.02, 0, 0])]
    full, fixed = run_gpu(*args, cells=cells, early_exit=[False] * 3)
    # Field tolerance alone would stop at 800 and add 0.00394 excess units.
    field, info = run_gpu(*args, cells=cells, rel_tol=0.005, abs_tol=0)
    assert info["actual_substeps"] == [[1000, 1]]
    np.testing.assert_array_equal(field, full)
    np.testing.assert_array_equal(amounts(info), amounts(fixed))
    remaining = float(field[(0,) + CENTER])
    uptake = float(amounts(info)[0, 0])
    error = abs(remaining + uptake - 1)
    assert error < 2e-6
    return dict(executed=info["actual_substeps"], remaining=remaining, uptake=uptake, closed_mass_error=error)


def check_held_gradient():
    """Verify uptake when a changing, supplied field stops by tolerance."""
    initial = np.zeros((3, 5, 3, 3))
    initial[0] = 0.2
    center = (2, 1, 1)
    h, rate = 0.05, 0.1
    args = (initial, [1, 0, 0], [1] * 3, 20, [h, 20, 20], 1)
    options = dict(cells=[dict(position=center, radius=UNIT_RADIUS, k_consumption=[rate, 0, 0])],
                   fixed=[[1, 1, -1, -1, -1, -1], [-1] * 6, [-1] * 6])
    full, fixed = run_gpu(*args, **options, early_exit=[False] * 3)
    field, info = run_gpu(*args, **options, rel_tol=0.001)
    executed = info["actual_substeps"][0][0]
    planned = info["substeps"][0]
    assert 0 < executed < planned and not any(info["roundoff_stops"])
    # Independently integrate the first j samples, then hold sample j.
    ref = initial[:1].copy()
    ref[0, [0, -1]] = 1
    diffusion = np.ones_like(ref)
    exposure = []
    for _ in range(executed):
        ref = reference_step(ref, diffusion, [1] * 3, h, [0])
        ref[0, [0, -1]] = 1
        ref[(0,) + center] /= 1 + h * rate
        exposure.append(ref[(0,) + center])
    expected = h * rate * (sum(exposure) + (planned - executed) * exposure[-1])
    uptake = amounts(info)[0, 0]
    np.testing.assert_allclose(uptake, expected, rtol=3e-6)
    field_error = float(np.max(abs(field - full)))
    uptake_error = float(abs(uptake / amounts(fixed)[0, 0] - 1))
    assert 0 < field_error < 0.001 and uptake_error < 0.001
    return dict(executed=executed, planned=planned, field_linf_vs_full=field_error,
                uptake_relative_error_vs_full=uptake_error, uptake_error_vs_held=float(abs(uptake - expected)))


def check_many_species():
    """Independent clocks and non-unit voxel volumes with off-node cells."""
    initial = np.ones((5, 3, 3, 3))
    rates = np.array([4.0, 2.0, 1.0, 0.0, 8.0])
    clocks = np.array([1, 4, 8, 8, 20])
    # The two positions both map to (2,1,1) on an anisotropic grid.
    cells = [dict(position=position, radius=UNIT_RADIUS, k_consumption=scale * rates)
             for position, scale in [((1.6, 2.2, 4.1), 1), ((1.8, 1.9, 3.8), 2)]]
    field, info = run_gpu(initial, [0] * 5, [1, 2, 4], 1, list(1.0 / clocks), 1, cells=cells)
    remaining = (1 + 3 * rates / (8 * clocks)) ** -clocks
    removed = (1 - remaining) * 8
    expected = initial.copy()
    expected[:, 2, 1, 1] = remaining
    np.testing.assert_allclose(field, expected, atol=3e-7)
    np.testing.assert_allclose(amounts(info), [removed / 3, removed * 2 / 3], atol=2e-6)
    errors = abs(8 * (field[:, 2, 1, 1] - 1) + amounts(info).sum(axis=0))
    assert max(errors) < 3e-6
    return dict(groups=info["groups"], closed_mass_errors=errors.tolist())


def check_stopping():
    """Exercise tolerance-based exit, full clock, invalidation and float stagnation."""
    initial = np.ones((3, 3, 3, 3))
    # Each substep changes C by only 2e-5, well below a 0.5% tolerance.
    # The remaining changes together exceed the tolerance until step 800.
    args = (initial, [0] * 3, [1] * 3, 1, [0.001] * 3, 1)
    options = dict(decay=[0.02, 0.02, 0.0], rel_tol=0.005, abs_tol=0)
    full, _ = run_gpu(*args, **options, early_exit=[False] * 3)
    early, info = run_gpu(*args, **options, early_exit=[True, False, True])
    assert info["actual_substeps"] == [[800, 1000]], info
    assert not any(info["roundoff_stops"])
    np.testing.assert_array_equal(early[1:], full[1:])
    relative = float(np.max(abs(early[0] / full[0] - 1)))
    assert 0 < relative < 0.005
    # A transient in one species keeps all species on its clock running.
    _, transient = run_gpu(*args, early_exit=[True] * 3, decay=[0, 1, 0])
    assert transient["actual_substeps"] == [[1000]]
    # A below-ULP decay does not satisfy the analytic residual. Flag this
    # separately from convergence, even though further float steps repeat.
    _, stalled = run_gpu(*args, early_exit=[True] * 3, decay=[1e-5, 0, 0], rel_tol=0, abs_tol=0)
    assert stalled["roundoff_stops"] == [1], stalled
    return dict(early_counts=info["actual_substeps"], relative_error=relative,
                transient_counts=transient["actual_substeps"], roundoff_stops=stalled["roundoff_stops"])


def check_guards():
    initial = np.ones((1, 3, 3, 3))
    errors = {}
    for name, options, expected in (
        ("bad_rate", dict(cells=[unit_cell(k_consumption=[-1])]), "Invalid aggregated CELL"),
        ("bad_radius", dict(cells=[unit_cell() | {"radius": 0.0}]), "Invalid aggregated CELL"),
        ("bad_reaction", dict(cells=[unit_cell(k_reaction=[2], M_sp=[1])]), "Invalid aggregated CELL"),
        ("unsafe_cfl", dict(cells=[unit_cell()], minimum_spacing=[1] * 3,
                            actual_spacing=[0.01] * 3), "fixed CFL bound"),
    ):
        try:
            run_gpu(initial, [1.0], [1] * 3, 1, [0.01], 1, early_exit=[True], check_interval=1, **options)
        except Exception as exc:
            if expected not in str(exc):
                raise
            errors[name] = expected
        else:
            raise AssertionError(f"Accepted invalid input {name}")
    return errors


def benchmark(repeats):
    """Compare identical workloads with two parent steps, cold then settled."""
    initial = np.full((1, 11, 5, 5), 0.2)
    cell = dict(position=(100, 40, 40), radius=8, k_consumption=[1.0])
    args = (initial, [1700], [20] * 3, 600, None, 2)
    options = dict(cells=[cell], fixed=[[1, 1, -1, -1, -1, -1]])
    timings = {"fixed": [], "early": []}
    fields, stats = {}, {}
    # Alternate order, use simulation step timers only (excludes RTC setup).
    for pair in range(repeats):
        for mode in (("fixed", "early") if pair % 2 == 0 else ("early", "fixed")):
            output, info = run_gpu(*args, early_exit=[mode == "early"], **options)
            assert info["substeps"] == [17000]
            if mode in fields:
                np.testing.assert_array_equal(output, fields[mode])
                np.testing.assert_array_equal(amounts(info), amounts(stats[mode]))
            fields[mode], stats[mode] = output, info
            timings[mode].append(sum(info["step_seconds"]))
    full, early = fields["fixed"], fields["early"]
    np.testing.assert_allclose(full, early, rtol=2e-5, atol=1e-8)
    np.testing.assert_allclose(amounts(stats["fixed"]), amounts(stats["early"]), rtol=2e-5)
    assert stats["fixed"]["actual_substeps"] == [[17000], [17000]]
    actual = [counts[0] for counts in stats["early"]["actual_substeps"]]
    assert sum(actual) < 34000

    # Independent float64 stencil and a direct uptake integral. No early exit,
    # no offset recurrence, no cached CELL coefficients, no solver callbacks.
    ref = initial[0].copy()
    ref[[0, -1]] = 1
    center = (5, 2, 2)
    h = 600 / 17000
    v = 4 * math.pi * 8**3 / 3
    mass = 0.0
    for _ in range(34000):
        p = np.pad(ref, 1, mode="edge")
        neighbors = (p[:-2, 1:-1, 1:-1] + p[2:, 1:-1, 1:-1] + p[1:-1, :-2, 1:-1]
                     + p[1:-1, 2:, 1:-1] + p[1:-1, 1:-1, :-2] + p[1:-1, 1:-1, 2:])
        ref += (1700 * h / 20**2) * (neighbors - 6 * ref)
        ref[center] /= 1 + h * v / 20**3
        ref[[0, -1]] = 1
        mass += h * v * ref[center]
    np.testing.assert_allclose(early[0], ref, atol=5e-6)
    uptake = float(amounts(stats["early"])[0, 0])
    np.testing.assert_allclose(uptake, mass, rtol=5e-6)
    medians = {mode: float(np.median(times)) for mode, times in timings.items()}
    return dict(shape=list(ref.shape), spacing_um=20, parent_seconds=600, parent_steps=2,
                planned_per_step=17000, executed_per_step=actual,
                roundoff_stops=stats["early"]["roundoff_stops"][0],
                field_linf_vs_full=float(np.max(abs(early - full))),
                uptake_error_vs_full=float(abs(uptake - amounts(stats["fixed"])[0, 0])),
                field_linf_vs_float64=float(np.max(abs(early[0] - ref))),
                uptake_relative_error_vs_float64=float(abs(uptake / mass - 1)),
                uptake=uptake, reference_uptake=mass,
                centerlines={**{key: a[0, :, 2, 2].tolist() for key, a in fields.items()},
                             "reference": ref[:, 2, 2].tolist()},
                step_seconds=timings, median_step_seconds=medians,
                speedup=medians["fixed"] / medians["early"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--repeats", type=int, default=3, help="Paired timing runs for --benchmark")
    args = parser.parse_args()
    if args.repeats <= 0:
        parser.error("--repeats must be positive")
    import pyflamegpu
    results = dict(python=platform.python_version(), pyflamegpu=pyflamegpu.VERSION_FULL)
    for test in (check_crowding, check_automatic_clocks, check_depletion, check_mixed_exchange, check_supplied_voxels,
                 check_supply_release, check_exchange_balance, check_held_gradient, check_many_species,
                 check_stopping, check_guards):
        results[test.__name__] = test()
        print(f"Passed {test.__name__}", flush=True)
    if args.benchmark:
        results["benchmark"] = benchmark(args.repeats)
    report = json.dumps(results, indent=2, allow_nan=False)
    print(report)
    if args.output:
        args.output.parent.mkdir(exist_ok=True, parents=True)
        args.output.write_text(report + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
