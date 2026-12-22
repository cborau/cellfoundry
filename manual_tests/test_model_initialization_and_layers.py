"""Regression tests for model wiring that do not require FLAMEGPU/CUDA."""

import ast
from pathlib import Path
import unittest
from types import SimpleNamespace


MODEL_PATH = Path(__file__).resolve().parents[1] / "model.py"
RADIAL_GLIA_VARIANT_PATH = (
    Path(__file__).resolve().parents[1] / "variants" / "radial_glia" / "__init__.py"
)


class _FakeRTCFunction:
    def setMessageInput(self, _message):
        return self


class _FakeAgent:
    def newRTCFunctionFile(self, _name, _path):
        return _FakeRTCFunction()


class _FakeLayer:
    def __init__(self, name, events):
        self.name = name
        self.events = events

    def addAgentFunction(self, agent, function):
        self.events.append((self.name, agent, function))
        return self


class _FakeModel:
    def __init__(self):
        self.events = []
        self.layers = {}

    def newLayer(self, name):
        layer = _FakeLayer(name, self.events)
        self.layers[name] = layer
        return layer

    def Layer(self, name):
        return self.layers[name]

    def Agent(self, _name):
        return _FakeAgent()


def _run_default_layer_builder(**overrides):
    """Extract and execute only _build_default_layers from model.py."""
    tree = ast.parse(MODEL_PATH.read_text(encoding="utf-8"))
    function = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_build_default_layers"
    )
    isolated_module = ast.Module(body=[function], type_ignores=[])
    ast.fix_missing_locations(isolated_module)

    fake_model = _FakeModel()
    namespace = {
        "model": fake_model,
        "INCLUDE_VASCULARIZATION": False,
        "INCLUDE_VASCULAR_CELL_RECRUITMENT": False,
        "INCLUDE_DIFFUSION": False,
        "MONOLAYER_ASSAY": False,
        "MOVING_BOUNDARIES": False,
        "INCLUDE_CELLS": False,
        "INCLUDE_FOCAL_ADHESIONS": False,
        "ORGANOID_ASSAY": False,
        "INCLUDE_LUMEN": False,
        "INCLUDE_FIBRE_NETWORK": False,
        "INCLUDE_NETWORK_REMODELING": False,
        "INCLUDE_CELL_CYCLE": False,
        "HETEROGENEOUS_DIFFUSION": False,
        "INCLUDE_CELL_CELL_INTERACTION": False,
        "INCLUDE_CELL_FNODE_REPULSION": False,
        "_DIFFUSION_ENGINE": SimpleNamespace(add_layers=lambda: fake_model.events.append(
            ("L5_Transport", "ECM", "subcycled_diffusion")
        )),
    }
    namespace.update(overrides)
    exec(compile(isolated_module, str(MODEL_PATH), "exec"), namespace)
    namespace["_build_default_layers"]()
    return fake_model.events


def _run_radial_glia_layer_builder(**overrides):
    """Execute the variant-owned full schedule with an explicit context."""
    tree = ast.parse(RADIAL_GLIA_VARIANT_PATH.read_text(encoding="utf-8"))
    function = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "configure_layers"
    )
    isolated_module = ast.Module(body=[function], type_ignores=[])
    ast.fix_missing_locations(isolated_module)

    fake_model = _FakeModel()
    variant_globals = {
        "MOVING_BOUNDARIES": False,
        "INCLUDE_CELL_CELL_INTERACTION": False,
        "INCLUDE_CELL_CYCLE": False,
    }
    variant_globals.update(overrides)
    namespace = {
        "_HERE": RADIAL_GLIA_VARIANT_PATH.parent,
        "_register_rg_env_properties": lambda _env, _globals: None,
    }
    exec(compile(isolated_module, str(RADIAL_GLIA_VARIANT_PATH), "exec"), namespace)
    namespace["configure_layers"](SimpleNamespace(
        model=fake_model, config=variant_globals,
        add_multiscale_diffusion_layers=lambda: fake_model.events.append(("L5", "ECM", "subcycled_diffusion")),
    ))
    return fake_model.events


class TestECMLayerDependencies(unittest.TestCase):
    def test_exchange_finishes_before_division_and_post_cycle_updates(self):
        functions = [f for _, _, f in _run_default_layer_builder(
            INCLUDE_DIFFUSION=True, INCLUDE_CELLS=True, INCLUDE_CELL_CYCLE=True, INCLUDE_FOCAL_ADHESIONS=True)]
        ordered = ["ecm_grid_location_data", "subcycled_diffusion", "cell_MaxID_update", "cell_cycle",
                   "focad_post_cycle_update", "cell_move"]
        self.assertEqual([f for f in functions if f in ordered], ordered)

    def test_radial_glia_birth_then_exchange_then_differentiation(self):
        functions = [f for _, _, f in _run_radial_glia_layer_builder(INCLUDE_CELL_CYCLE=True)]
        ordered = ["ecm_grid_location_data", "cell_cycle", "subcycled_diffusion", "cell_rg_differentiation",
                   "cell_rg_polarity_update", "cell_move"]
        self.assertEqual([f for f in functions if f in ordered], ordered)

    def test_cell_and_mechanical_operators_run_once_on_parent_clock(self):
        functions = [f for _, _, f in _run_default_layer_builder(
            INCLUDE_DIFFUSION=True, INCLUDE_CELLS=True, MOVING_BOUNDARIES=True)]
        ordered = ["ecm_grid_location_data", "ecm_ecm_interaction", "subcycled_diffusion", "cell_move", "ecm_move"]
        self.assertEqual([f for f in functions if f in ordered], ordered)

    def test_vascular_motion_uses_the_post_move_velocity_message(self):
        source = MODEL_PATH.read_text(encoding="utf-8")
        self.assertLess(source.index('model.newAgent("CELL")'), source.index('_DIFFUSION_ENGINE = DiffusionEngine('))
        self.assertLess(source.index('model.newMessageArray3D("multiscale_ecm_velocity_message")'),
                        source.index('VASC_agent.newRTCFunctionFile("vasc_move"'))
        for diffusion in (True, False):
            functions = [f for _, _, f in _run_default_layer_builder(
                INCLUDE_DIFFUSION=diffusion, MOVING_BOUNDARIES=True, INCLUDE_VASCULARIZATION=True)]
            ordered = ["ecm_grid_location_data", "ecm_move", "multiscale_ecm_velocity_output", "vasc_move"]
            self.assertEqual([f for f in functions if f in ordered], ordered)

    def test_static_ecm_without_diffusion_skips_message_and_interaction(self):
        events = _run_default_layer_builder()
        functions = [function for _, _, function in events]
        self.assertNotIn("ecm_grid_location_data", functions)
        self.assertNotIn("ecm_ecm_interaction", functions)

    def test_moving_ecm_without_diffusion_runs_mechanics(self):
        events = _run_default_layer_builder(MOVING_BOUNDARIES=True)
        functions = [function for _, _, function in events]
        self.assertIn("ecm_grid_location_data", functions)
        self.assertIn("ecm_ecm_interaction", functions)
        self.assertIn("ecm_move", functions)
        self.assertLess(
            functions.index("ecm_grid_location_data"),
            functions.index("ecm_ecm_interaction"),
        )
        self.assertLess(
            functions.index("ecm_ecm_interaction"),
            functions.index("ecm_move"),
        )

    def test_static_grid_without_cells_only_needs_diffusion_snapshots(self):
        functions = [f for _, _, f in _run_default_layer_builder(INCLUDE_DIFFUSION=True)]
        self.assertEqual(functions.count("subcycled_diffusion"), 1)
        self.assertNotIn("ecm_grid_location_data", functions)
        self.assertNotIn("ecm_ecm_interaction", functions)

    def test_static_grid_with_cells_publishes_voxel_mapping_once(self):
        functions = [f for _, _, f in _run_default_layer_builder(INCLUDE_DIFFUSION=True, INCLUDE_CELLS=True)]
        self.assertEqual(functions.count("ecm_grid_location_data"), 1)
        self.assertEqual(functions.count("subcycled_diffusion"), 1)
        self.assertNotIn("ecm_ecm_interaction", functions)
        self.assertLess(functions.index("ecm_grid_location_data"), functions.index("subcycled_diffusion"))

    def test_moving_grid_without_cells_advances_transport_before_motion(self):
        functions = [f for _, _, f in _run_default_layer_builder(INCLUDE_DIFFUSION=True, MOVING_BOUNDARIES=True)]
        ordered = ["ecm_grid_location_data", "ecm_ecm_interaction", "subcycled_diffusion", "ecm_move"]
        self.assertEqual([f for f in functions if f in ordered], ordered)

    def test_radial_glia_scheduler_runs_moving_ecm_mechanics(self):
        events = _run_radial_glia_layer_builder(MOVING_BOUNDARIES=True)
        functions = [function for _, _, function in events]
        self.assertIn("ecm_grid_location_data", functions)
        self.assertIn("ecm_ecm_interaction", functions)
        self.assertIn("ecm_move", functions)
        self.assertLess(
            functions.index("ecm_grid_location_data"),
            functions.index("ecm_ecm_interaction"),
        )
        self.assertLess(
            functions.index("ecm_ecm_interaction"),
            functions.index("ecm_move"),
        )


class TestFocalAdhesionTypeInheritance(unittest.TestCase):
    def test_focal_adhesion_type_is_never_recomputed_from_index(self):
        tree = ast.parse(MODEL_PATH.read_text(encoding="utf-8"))
        assignments = [
            node.value
            for node in ast.walk(tree)
            if isinstance(node, ast.Assign)
            and any(
                isinstance(target, ast.Name) and target.id == "cell_type_i"
                for target in node.targets
            )
        ]
        modulo_assignments = [value for value in assignments if isinstance(value, ast.BinOp) and isinstance(value.op, ast.Mod)]
        inherited_assignments = [
            value
            for value in assignments
            if isinstance(value, ast.Subscript)
            and isinstance(value.value, ast.Name)
            and value.value.id == "cell_types"
        ]
        self.assertEqual(modulo_assignments, [])
        self.assertGreaterEqual(len(inherited_assignments), 2)


if __name__ == "__main__":
    unittest.main()
