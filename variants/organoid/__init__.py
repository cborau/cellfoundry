"""
Variant: organoid
=================
Configures CellFoundry to reproduce the organoid growth assay described in
organoid_paper.json.  Cells start as a compact cluster and expand radially
while undergoing cell-cycle driven proliferation.

Usage
-----
    # Direct run:
    python model.py --variant organoid

    # With additional JSON overrides (JSON wins over variant PARAMS):
    python model.py --variant organoid --overrides configs/my_overrides.json

    # Optimizer (via YAML model.variant key — see Tutorial-Model-Variants.md):
    python -m optimizer.optimize --config optimizer/optuna_config_organoid_variant.yaml

"""

from __future__ import annotations


# ---------------------------------------------------------------------------
# PARAMS — parameter overrides
# ---------------------------------------------------------------------------
# All keys must exist as globals in model.py.  Scalars are broadcast to lists
# of the correct length by apply_param_overrides().  Explicitly override here
# only the values that differ from the base model defaults.
PARAMS: dict = {
    # --- Simulation control -------------------------------------------------
    "STEPS": 2400,
    "TIME_STEP": 180,           # [s] 3-minute steps — 2400 × 180 s = 120 h
    "SAVE_EVERY_N_STEPS": 12,

    # --- Feature flags ------------------------------------------------------
    "INCLUDE_CELLS": True,
    "INCLUDE_CELL_CELL_INTERACTION": True,
    "INCLUDE_CELL_CYCLE": True,
    "INCLUDE_FOCAL_ADHESIONS": False,
    "DEAD_CELLS_DISAPPEAR": False,
    "PERIODIC_BOUNDARIES_FOR_CELLS": False,
    "INCLUDE_CELL_FNODE_REPULSION": False,
    "INCLUDE_FIBRE_NETWORK": False,
    "INCLUDE_NETWORK_REMODELING": False,
    "INCLUDE_DIFFUSION": False,
    "INCLUDE_CHEMOTAXIS": False,
    "INCLUDE_CHEMOKINESIS": False,
    "INCLUDE_LUMEN": False,
    "INCLUDE_VASCULARIZATION": False,

    # --- Organoid initialisation --------------------------------------------
    "ORGANOID_ASSAY": True,
    "MONOLAYER_ASSAY": False,
    "ORGANOID_INIT_RADIUS": 20.0,           # [um] tight initial cluster
    "ORGANOID_ORIENTATION_NOISE": 0.3,      # [rad] mild radial jitter

    # --- Output & visualisation ---------------------------------------------
    "VISUALISATION": False,
    "SHOW_PLOTS": False,
    "SAVE_DATA_TO_FILE": True,
    "SAVE_PICKLE": True,

    # --- Cell population ----------------------------------------------------
    "N_CELLS": 13,
    "CELL_RADIUS": [20.0, 20.0, 20.0],     # [um] large cells for organoid

    # --- Cell migration (calibrated from organoid_paper) --------------------
    # Scalars are broadcast to all N_CELL_TYPES automatically.
    "CELL_SPEED_REF": 0.006197015748809144,          # [um/s]
    "ROTATIONAL_DIFFUSION_RATE": 0.0004325207525386532,  # [rad^2/s]

    # --- Cell–cell mechanics (calibrated) -----------------------------------
    "CELL_CELL_DV_MAX": 0.000285673742984719,        # [um/s] — scalar broadcast
    "CELL_CELL_ADHESION_K": 9.857444189237748,       # [nN/um]
    "CELL_CELL_REPULSION_K": 60.793730704953695,     # [nN/um]

    # --- Cell cycle timing --------------------------------------------------
    # Non-uniform G1 durations give three distinct proliferation rates.
    "DIVISION_RATE_MULTIPLIER": [1.0, 1.0, 1.0],
    "CYCLE_PHASE_G1_DURATION": [12000.0, 24000.0, 36000.0],  # [s]

    # --- Damage / death (disabled — no diffusion in this assay) ------------
    "CELL_HYPOXIA_DAMAGE_RATE": [0.0, 0.0, 0.0],
    "CELL_NUTRIENT_DAMAGE_RATE": [0.0, 0.0, 0.0],
    "CELL_STRESS_DAMAGE_RATE": [0.0, 0.0, 0.0],
    "CELL_BASAL_DAMAGE_REPAIR_RATE": [0.0, 0.0, 0.0],
}


# ---------------------------------------------------------------------------
# FILES — agent function file overrides
# ---------------------------------------------------------------------------
# Keys are the *_file variable names set in model.py (e.g. cell_cycle_file).
# Values are paths relative to the project root (CURR_PATH in model.py).
# Only include files that actually differ from the base model.
FILES: dict = {
    # Custom cell-cycle logic: apical cells (type 0) undergo asymmetric
    # division; luminal cells (type 1) exit cycle at high density.
    "cell_cycle_file": "variants/organoid/cell_cycle.cpp",
}


PARAM_DEFAULTS = {
    "ORGANOID_CONTACT_INHIBIT_SIGMA": 1.5,  # kPa
    "ORGANOID_CONTACT_INHIBIT_FACTOR": 3.0,
}


def validate_config(config):
    import math
    for name in PARAM_DEFAULTS:
        value = config[name]
        if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and non-negative")


def declare_model(ctx):
    for name in PARAM_DEFAULTS:
        ctx.env.newPropertyFloat(name, ctx.config[name])


def configure_layers(ctx):
    """Complete organoid schedule, including explicitly enabled optional features."""
    model, config = ctx.model, ctx.config
    HETEROGENEOUS_DIFFUSION = config["HETEROGENEOUS_DIFFUSION"]
    INCLUDE_CELLS = config["INCLUDE_CELLS"]
    INCLUDE_CELL_CELL_INTERACTION = config["INCLUDE_CELL_CELL_INTERACTION"]
    INCLUDE_CELL_CYCLE = config["INCLUDE_CELL_CYCLE"]
    INCLUDE_CELL_FNODE_REPULSION = config["INCLUDE_CELL_FNODE_REPULSION"]
    INCLUDE_DIFFUSION = config["INCLUDE_DIFFUSION"]
    INCLUDE_FIBRE_NETWORK = config["INCLUDE_FIBRE_NETWORK"]
    INCLUDE_FOCAL_ADHESIONS = config["INCLUDE_FOCAL_ADHESIONS"]
    INCLUDE_LUMEN = config["INCLUDE_LUMEN"]
    INCLUDE_NETWORK_REMODELING = config["INCLUDE_NETWORK_REMODELING"]
    INCLUDE_VASCULARIZATION = config["INCLUDE_VASCULARIZATION"]
    INCLUDE_VASCULAR_CELL_RECRUITMENT = config["INCLUDE_VASCULAR_CELL_RECRUITMENT"]
    MONOLAYER_ASSAY = config["MONOLAYER_ASSAY"]
    MOVING_BOUNDARIES = config["MOVING_BOUNDARIES"]
    MULTISCALE_DIFFUSION = config["MULTISCALE_DIFFUSION"]
    ORGANOID_ASSAY = config["ORGANOID_ASSAY"]

    # L0: VASC concentration update — runs BEFORE L1 so the ECM grid message
    # (broadcast in L1) already reflects the VASC-imposed concentration floor.
    if INCLUDE_VASCULARIZATION:
        model.newLayer("L0_VASC_Bucket_Locations").addAgentFunction("VASC", "vasc_bucket_location_data")
        model.newLayer("L0_VASC_Csp_Update").addAgentFunction("VASC", "vasc_Csp_update")
        model.newLayer("L0_VASC_Spatial_Locations").addAgentFunction("VASC", "vasc_spatial_location_data")
        model.newLayer("L0_ECM_VASC_Csp_Update").addAgentFunction("ECM", "ecm_vasc_Csp_update")
        if INCLUDE_CELLS and INCLUDE_VASCULAR_CELL_RECRUITMENT:
            model.newLayer("L0_VASC_Cell_Spawn").addAgentFunction("VASC", "vasc_ecm_cell_spawn")

    if MULTISCALE_DIFFUSION:
        # Array3D producers append within a parent step, so pin before the one
        # L1 broadcast instead of attempting to overwrite the same message.
        model.newLayer("L0_ECM_Diffusion_Boundary").addAgentFunction("ECM", "ecm_boundary_concentration_conditions")
    # L1: Agent_Locations
    model.newLayer("L1_Agent_Locations").addAgentFunction("BCORNER", "bcorner_output_location_data")
    # The ECM message carries both concentration data and mechanical state.
    # Moving-boundary ECM mechanics (and VASC advection) need it even when
    # soluble-factor diffusion is disabled.
    if INCLUDE_DIFFUSION or MOVING_BOUNDARIES:
        model.Layer("L1_Agent_Locations").addAgentFunction("ECM", "ecm_grid_location_data")
    if INCLUDE_CELLS:
        model.Layer("L1_Agent_Locations").addAgentFunction("CELL", "cell_spatial_location_data")
        if INCLUDE_FOCAL_ADHESIONS:
            model.newLayer("L1_CELL_Locations_2").addAgentFunction("CELL", "cell_bucket_location_data")  # these functions share data of the same agent, so must be in separate layers
    if INCLUDE_CELLS and (ORGANOID_ASSAY or MONOLAYER_ASSAY) and INCLUDE_LUMEN:
        model.newLayer("L1_LUMEN_Locations").addAgentFunction("LUMEN", "lumen_spatial_location_data")
    if INCLUDE_FIBRE_NETWORK:
        model.newLayer("L1_FNODE_Locations_1").addAgentFunction("FNODE", "fnode_spatial_location_data")
        # These functions share data of the same agent, so must be in separate layers
        model.newLayer("L1_FNODE_Locations_2").addAgentFunction("FNODE", "fnode_bucket_location_data")

    # L2: Boundary_Interactions
    if INCLUDE_DIFFUSION and not MULTISCALE_DIFFUSION:
        model.newLayer("L2_ECM_Boundary_Interactions").addAgentFunction("ECM", "ecm_boundary_concentration_conditions")
    if INCLUDE_FIBRE_NETWORK:
        model.newLayer("L2_FNODE_Boundary_Interactions").addAgentFunction("FNODE", "fnode_boundary_interaction")
    if INCLUDE_FIBRE_NETWORK and INCLUDE_CELLS and INCLUDE_NETWORK_REMODELING:
        model.newLayer("L2_CELL_FNODE_Remodel").addAgentFunction("CELL", "cell_fnode_remodel")
        model.newLayer("L2_FNODE_Remodel").addAgentFunction("FNODE", "fnode_remodel")
        model.newLayer("L2_FNODE_Remodel_Apply").addAgentFunction("FNODE", "fnode_apply_remodel_updates")
        model.newLayer("L2_FNODE_Update_Links").addAgentFunction("FNODE", "fnode_update_links")

    # A parent must receive its full exchange before division or death.
    aggregate = config.get("DIFFUSION_AGGREGATE_EXCHANGE", False)

    def add_cell_cycle_layers():
        if INCLUDE_CELLS and INCLUDE_CELL_CYCLE:
            model.newLayer("L3_Cell_MaxID_Update").addAgentFunction("CELL", "cell_MaxID_update")
            model.newLayer("L3_Cell_Cycle").addAgentFunction("CELL", "cell_cycle")
            if INCLUDE_FOCAL_ADHESIONS:
                model.newLayer("L3_Cell_Bucket_PostCycle").addAgentFunction("CELL", "cell_bucket_location_data")
                model.newLayer("L3_FOCAD_PostCycle_Update").addAgentFunction("FOCAD", "focad_post_cycle_update")

    if not aggregate:
        if INCLUDE_CELLS and INCLUDE_DIFFUSION:
            model.newLayer("L3_Metabolism").addAgentFunction("CELL", "cell_ecm_interaction_metabolism")
        add_cell_cycle_layers()
    if INCLUDE_DIFFUSION:
        # L4_ECM_Csp_Update
        model.newLayer("L4_ECM_Csp_Update").addAgentFunction("ECM", "ecm_Csp_update")
        if HETEROGENEOUS_DIFFUSION and INCLUDE_FIBRE_NETWORK:
            model.newLayer("L4_ECM_Dsp_Update").addAgentFunction("ECM", "ecm_Dsp_update")
        if INCLUDE_CELLS and (ORGANOID_ASSAY or MONOLAYER_ASSAY) and INCLUDE_LUMEN and HETEROGENEOUS_DIFFUSION:
            model.newLayer("L4_ECM_Dsp_Lumen_Update").addAgentFunction("ECM", "ecm_Dsp_lumen_update")
    # ECM spring/damping forces run once on the parent clock. In compatibility
    # mode this function also performs the historical concentration update.
    if INCLUDE_DIFFUSION or MOVING_BOUNDARIES:
        model.newLayer("L5_Diffusion").addAgentFunction("ECM", "ecm_ecm_interaction")
    if MULTISCALE_DIFFUSION:
        ctx.add_multiscale_diffusion_layers()
    if aggregate:
        add_cell_cycle_layers()
    if INCLUDE_DIFFUSION:
        # L6_Diffusion_Boundary (called twice to ensure concentration at boundaries is properly shown visually)
        model.newLayer("L6_Diffusion_Boundary").addAgentFunction("ECM", "ecm_boundary_concentration_conditions")
    if INCLUDE_FIBRE_NETWORK:
        # L7_Fibre_Network Mechanical interactions
        model.newLayer("L7_FNODE_Repulsion").addAgentFunction("FNODE", "fnode_fnode_spatial_interaction")
        model.newLayer("L7_FNODE_Network_Mechanics").addAgentFunction("FNODE", "fnode_fnode_bucket_interaction")
        if INCLUDE_FOCAL_ADHESIONS:
            model.newLayer("L7_FOCAD_Mechanics").addAgentFunction("FOCAD", "focad_fnode_interaction")
            # These FOCAD location functions are placed here because they require updated force information to be broadcasted to  FNODE and CELL update functions
            model.newLayer("L7_FOCAD_Locations_1").addAgentFunction("FOCAD", "focad_spatial_location_data")
            model.newLayer("L7_FOCAD_Locations_2").addAgentFunction("FOCAD", "focad_bucket_location_data")
            model.newLayer("L7_FNODE_Force_Update").addAgentFunction("FNODE", "fnode_focad_interaction")
            model.newLayer("L7_CELL_Stress_Update").addAgentFunction("CELL", "cell_focad_update")

    if INCLUDE_CELLS and INCLUDE_CELL_CELL_INTERACTION:
        model.newLayer("L7_CELL_CELL_Interaction").addAgentFunction("CELL", "cell_cell_interaction")
    if INCLUDE_CELLS and INCLUDE_FIBRE_NETWORK and INCLUDE_CELL_FNODE_REPULSION:
        model.newLayer("L7_CELL_FNODE_Repulsion").addAgentFunction("CELL", "cell_fnode_repulsion")
        model.newLayer("L7_FNODE_CELL_Repulsion").addAgentFunction("FNODE", "fnode_cell_repulsion")
    if INCLUDE_CELLS and ORGANOID_ASSAY and INCLUDE_LUMEN:
        model.newLayer("L7_LUMEN_LUMEN_Interaction").addAgentFunction("LUMEN", "lumen_lumen_interaction")
        model.newLayer("L7_LUMEN_CELL_Interaction").addAgentFunction("LUMEN", "lumen_cell_interaction")
        model.newLayer("L7_CELL_LUMEN_Interaction").addAgentFunction("CELL", "cell_lumen_interaction")
    # Unified nucleus stress finalization
    if INCLUDE_CELLS:
        model.newLayer("L7_CELL_Stress_State_Update").addAgentFunction("CELL", "cell_stress_state_update")

    # L8_Agent_Movement
    if INCLUDE_CELLS:
        model.newLayer("L8_CELL_Movement").addAgentFunction("CELL", "cell_move")
        if INCLUDE_FOCAL_ADHESIONS:
            # Re-broadcast CELL bucket after movement so FOCAD anchor update
            # reads post-move anchor positions instead of stale L1 data.
            model.newLayer("L8_CELL_Bucket_Post_Move").addAgentFunction("CELL", "cell_bucket_location_data")
    if INCLUDE_CELLS and ORGANOID_ASSAY and INCLUDE_LUMEN:
        model.newLayer("L8_LUMEN_Movement").addAgentFunction("LUMEN", "lumen_move")
        model.newLayer("L8_CELL_LUMEN_Secretion").addAgentFunction("CELL", "cell_lumen_secretion")
    if INCLUDE_FIBRE_NETWORK:
        model.newLayer("L8_FNODE_Movement").addAgentFunction("FNODE", "fnode_move")
        if INCLUDE_FOCAL_ADHESIONS:
            # Broadcast FNODE post-move positions into dedicated message list
            # so focad_move reads current-step coordinates.
            model.newLayer("L8_FNODE_Locations_Post_Move").addAgentFunction("FNODE", "fnode_bucket_location_data_postmove")
            # Sync FOCAD anchor (x_i) with post-move cell position before focad_move,
            # so the ori vector (x_i - x) is consistent at step end.
            model.newLayer("L8_FOCAD_Anchor_Post_Move").addAgentFunction("FOCAD", "focad_anchor_update")
            model.newLayer("L8_FOCAD_Movement").addAgentFunction("FOCAD", "focad_move")
    # If boundaries are not moving, the ECM grid does not need to be updated
    if MOVING_BOUNDARIES:
        model.newLayer("L8_BCORNER_Movement").addAgentFunction("BCORNER", "bcorner_move")
        model.newLayer("L8_ECM_Movement").addAgentFunction("ECM", "ecm_move")
        if INCLUDE_VASCULARIZATION:
            # Refresh the ECM Array3D after ecm_move.  Otherwise vasc_move
            # consumes the pre-force/pre-move velocity broadcast in L1.
            model.newLayer("L8_ECM_Locations_Post_Move").addAgentFunction(
                "ECM", "multiscale_ecm_velocity_output" if MULTISCALE_DIFFUSION else "ecm_grid_location_data")
            model.newLayer("L8_VASC_Movement").addAgentFunction("VASC", "vasc_move")
