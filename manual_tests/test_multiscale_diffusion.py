"""CPU-only clock, configuration and numerical-reference regressions."""

import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from helper_module import (exchange_capacity, expected_min_diffusion_spacing, plan_diffusion,
                           substep_count, validate_diffusion_parameters)
from manual_tests.validate_multiscale_diffusion import validate


class DiffusionClockTests(unittest.TestCase):
    def test_noninteger_ratios_fill_main_step_without_overshoot(self):
        groups = plan_diffusion(1.0, [0.3, 1.0, 0.3], [0, 0, 0], [1, 1, 1])
        self.assertEqual(groups[0].species, (0, 2))
        self.assertEqual(groups[0].substeps, 4)
        self.assertEqual(groups[1].substeps, 1)
        for group in groups:
            self.assertEqual(group.dt * group.substeps, 1.0)

    def test_cfl_only_is_automatic_and_long_clocks_check_convergence(self):
        groups = plan_diffusion(600, None, [1700, 5, 0], [20] * 3)
        self.assertEqual([(g.substeps, g.early_exit) for g in groups],
                         [(17000, True), (50, False), (1, False)])
        full, = plan_diffusion(600, None, [1700], [20] * 3, early_exit=[False])
        self.assertEqual(full.substeps, 17000)
        self.assertFalse(full.early_exit)

    def test_no_timestep_override_or_cells_requires_no_exchange_inputs(self):
        config = self.diffusion_config(INCLUDE_CELLS=False)
        del config["TIME_STEP_DIFFUSION"]
        group, = validate_diffusion_parameters(config)
        self.assertEqual(group.substeps, 4)

    def test_oxygen_and_protein_example(self):
        groups = plan_diffusion(600.0, [600.0] * 3, [1000, 50, 5], [20, 20, 20])
        self.assertEqual([g.substeps for g in groups], [10000, 500, 50])

    def test_equal_clocks_split_only_when_stopping_policy_can_change_the_count(self):
        groups = plan_diffusion(2, [0.01, 0.01, 0.01, 0.02, 0.02, 2], [0] * 6, [1] * 3,
                                early_exit=[True, False, True, True, False, True])
        self.assertEqual([(g.species, g.substeps, g.early_exit) for g in groups],
                         [((0, 2), 200, True), ((1,), 200, False), ((3, 4), 100, False), ((5,), 1, False)])
        self.assertTrue(all(g.dt * g.substeps == 2 for g in groups))

    def test_early_exit_keeps_the_cfl_budget_and_hard_limit(self):
        group, = plan_diffusion(600, [600], [1700], [20] * 3, early_exit=[True])
        self.assertTrue(group.early_exit)
        self.assertEqual(group.substeps, 17000)
        with self.assertRaisesRegex(ValueError, "more than 1000"):
            plan_diffusion(600, [600], [1700], [20] * 3, max_substeps=1000, early_exit=[True])

    def test_invalid_stopping_options(self):
        for value in (True, [], [0], [True, False], "auto"):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "EARLY_EXIT"):
                validate_diffusion_parameters(self.diffusion_config(DIFFUSION_EARLY_EXIT=value))
        for value in (True, 0, -1, 0.25, 2**31):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "CHECK_INTERVAL"):
                validate_diffusion_parameters(self.diffusion_config(DIFFUSION_CHECK_INTERVAL=value))
        for name in ("DIFFUSION_REL_TOL", "DIFFUSION_ABS_TOL"):
            for value in (math.nan, math.inf, -1.0, False):
                with self.subTest(name=name, value=value), self.assertRaisesRegex(ValueError, name):
                    validate_diffusion_parameters(self.diffusion_config(**{name: value}))

    def test_aggregated_exchange_validates_its_physical_inputs(self):
        config = self.diffusion_config(INCLUDE_CELLS=True,
                                       CELL_EXCHANGE_CORRECTION=True, CELL_EXCHANGE_CAPACITY=None,
                                       MAX_EXPECTED_N_CELLS=10,
                                       ECM_VOXEL_VOLUME=1.0, DE_NOVO_PRODUCTION=[0],
                                       INIT_CELL_CONSUMPTION_RATES=[1.0], INIT_CELL_PRODUCTION_RATES=[0.0],
                                       INIT_CELL_REACTION_RATES=[0.0])
        validate_diffusion_parameters(config)
        for key, value in (("ECM_VOXEL_VOLUME", 0), ("DE_NOVO_PRODUCTION", [2]),
                           ("CELL_EXCHANGE_CORRECTION", "False"), ("CELL_EXCHANGE_CORRECTION", 1),
                           ("CELL_EXCHANGE_CAPACITY", 0), ("CELL_EXCHANGE_CAPACITY", True),
                           ("CELL_EXCHANGE_CAPACITY", 1.5), ("CELL_EXCHANGE_CAPACITY", 2**32),
                           ("INIT_CELL_CONSUMPTION_RATES", [-1.0]),
                           ("INIT_CELL_PRODUCTION_RATES", [math.nan]), ("INIT_CELL_REACTION_RATES", [])):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                validate_diffusion_parameters({**config, key: value})

    def test_reserve_only_finite_producing_species(self):
        config = dict(CELL_EXCHANGE_CORRECTION=True, CELL_EXCHANGE_CAPACITY=None,
                      INIT_CELL_PRODUCTION_RATES=[1, 0, 3, 5], DE_NOVO_PRODUCTION=[0, 0, 1, 0],
                      MAX_EXPECTED_N_CELLS=100)
        self.assertEqual(exchange_capacity(config), 200)
        self.assertEqual(exchange_capacity(dict(config, DE_NOVO_PRODUCTION=[1] * 4)), 0)
        self.assertEqual(exchange_capacity(dict(config, CELL_EXCHANGE_CAPACITY=12)), 12)
        self.assertEqual(exchange_capacity(dict(config, CELL_EXCHANGE_CORRECTION=False)), 0)

    def test_anisotropic_cfl_is_sum_of_all_axes(self):
        group, = plan_diffusion(1.0, [1.0], [2], [1, 2, 4])
        limit = 0.9 / (4 * (1 + 1 / 4 + 1 / 16))
        self.assertEqual(group.substeps, math.ceil(1 / limit))
        self.assertLessEqual(group.dt, limit)

    def test_lumen_bound_overrides_lower_base_diffusivity(self):
        group, = plan_diffusion(1.0, [1.0], [1], [1, 1, 1], coefficient_upper_bounds=[20])
        self.assertEqual(group.substeps, 134)

    def test_integer_roundoff_does_not_add_a_step(self):
        self.assertEqual(substep_count(0.6, 0.04), 15)
        self.assertEqual(substep_count(1.0, 0.1 - 1e-10), 11)

    def test_invalid_inputs_fail_before_gpu_construction(self):
        for requested in ([0], [-1], [math.nan], [math.inf], [2], [], [True]):
            with self.subTest(requested=requested), self.assertRaises(ValueError):
                plan_diffusion(1, requested, [1], [1, 1, 1])
        for kwargs in (dict(safety=1), dict(safety=0), dict(max_substeps=0),
                       dict(max_substeps=2), dict(coefficient_upper_bounds=[-1])):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                plan_diffusion(1, [0.1], [1], [1, 1, 1], **kwargs)

    def test_boundary_speeds_predict_spacing_over_the_full_run(self):
        config = self.diffusion_config(STEPS=100, L0_x=50.0, L0_y=50.0, L0_z=50.0,
                                      ECM_AGENTS_PER_DIR=[6, 6, 6],
                                      BOUNDARY_DISP_RATES=[-0.9, 0, 0, 0, 0, 0])
        self.assertEqual(expected_min_diffusion_spacing(config), [1.0, 10.0, 10.0])

    def test_translation_and_expansion_do_not_reduce_initial_spacing(self):
        config = self.diffusion_config(STEPS=100,
                                      BOUNDARY_DISP_RATES=[3, 3, 0.1, -0.1, 0, 0])
        self.assertEqual(expected_min_diffusion_spacing(config), [1.0, 1.0, 1.0])

    def test_predicted_boundary_crossing_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "boundary crossing"):
            validate_diffusion_parameters(self.diffusion_config(STEPS=100,
                                          BOUNDARY_DISP_RATES=[-1, 0, 0, 0, 0, 0]))

    def test_minimum_spacing_fixes_the_count_before_grid_contraction(self):
        config = self.diffusion_config(MOVING_BOUNDARIES=True,
                                      DIFFUSION_MIN_SPACING=[0.25, 0.25, 0.25])
        group, = validate_diffusion_parameters(config)
        self.assertEqual(group.substeps, 54)
        self.assertAlmostEqual(group.dt, 0.5 / 54)

    def test_minimum_spacing_cannot_exceed_initial_spacing(self):
        for spacing in ([2, 1, 1], [0, 1, 1], [float("nan"), 1, 1], [1, 1]):
            with self.subTest(spacing=spacing), self.assertRaises(ValueError):
                validate_diffusion_parameters(self.diffusion_config(DIFFUSION_MIN_SPACING=spacing))

    def test_lumen_upper_bound_is_used_by_configuration_validator(self):
        config = self.diffusion_config(INCLUDE_LUMEN=True, LUMEN_DIFFUSION_COEFF_MULTI=[20.0])
        group, = validate_diffusion_parameters(config)
        self.assertEqual(group.substeps, 67)

    @staticmethod
    def diffusion_config(**overrides):
        config = dict(N_SPECIES=1, DIFFUSION_COEFF_MULTI=[1.0], ECM_DEGRADATION_RATE_MULTI=[0.0],
                      INIT_ECM_CONCENTRATION_VALS=[0.0], INIT_ECM_SAT_CONCENTRATION_VALS=[1.0],
                      BOUNDARY_CONC_INIT_MULTI=[[-1.0] * 6], BOUNDARY_CONC_FIXED_MULTI=[[-1.0] * 6],
                      ECM_AGENTS_PER_DIR=[5, 5, 5], L0_x=4.0, L0_y=4.0, L0_z=4.0,
                      TIME_STEP=0.5, TIME_STEP_DIFFUSION=[0.5], DIFFUSION_CFL_SAFETY=0.9,
                      DIFFUSION_MAX_SUBSTEPS=1000000)
        config.update(overrides)
        return config

    def test_reference_numerical_invariants(self):
        report = validate(gpu=False)
        self.assertLess(report["checks"]["three_species_cosine_and_exact_decay"]["linf"], 1e-12)


if __name__ == "__main__":
    unittest.main()
