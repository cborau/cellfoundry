"""
variants/radial_glia/__init__.py

Radial-glia (RG) differentiation variant.

Starting from a monolayer of iPSC (cell_type=0), cells progressively
differentiate to NEP (neuroepithelial progenitor, cell_type=1) and then
RG (cell_type=2) in response to a locally secreted morphogen (ECM
species 2).  Differentiated cells develop apical-basal polarity and form
rosette-like structures.

Key additions versus the base model:
  - cell_cycle.cpp override                — proliferation with asymmetric RG division
  - cell_rg_differentiation.cpp  — commitment + cell-type switching ODE
  - cell_rg_polarity_update.cpp  — apical-vector relaxation toward sp-2 gradient
  - cell_spatial_location_data.cpp override — broadcasts RG variables in messages
  - cell_cell_interaction.cpp override     — type-pair adhesion matrix + epi boost
  - cell_move.cpp override                 — substrate spring + apical bias

Layer sequence (full, with inserted layers):
  L1   cell_spatial_location_data   ← OVERRIDE
  L2   ECM boundary conditions
  L2b  cell_cycle                   ← OVERRIDE (RG variant)
  L3   cell_ecm_interaction_metabolism
  L3b  cell_rg_differentiation      ← NEW
  L4   ECM Csp update
  L5   ECM-ECM diffusion
  L6   ECM boundary (second call)
  L6b  cell_rg_polarity_update      ← NEW
  L7   cell_cell_interaction        ← OVERRIDE
       cell_stress_state_update
  L8   cell_move                    ← OVERRIDE
"""

from pathlib import Path

_HERE = Path(__file__).parent

# ---------------------------------------------------------------------------
# PARAMS — override / extend default model.py globals
# ---------------------------------------------------------------------------
PARAMS = {
    # --- Domain ---
    # BOUNDARY_COORDS applies the 1000×1000×50 µm physical domain, but PARAMS
    # does not rebuild the core ECM lattice. With a core 11×11×11 grid this
    # produces spacings of 100, 100, 5 µm; N=6 here does not change that grid.
    # The intended uniform 10 µm lattice (101×101×6 = 61,206 agents) requires
    # setting BOTH this geometry and N=6 in model.py, then synchronizing core
    # and variant RTC constants. See Tutorial-Model-Variants.md. Z is 50 µm
    # for the monolayer (approximately 2-3 cell diameters).
    "BOUNDARY_COORDS":            [500.0, -500.0, 500.0, -500.0, 25.0, -25.0],
    "N":                          6,

    # --- Assay type ---
    "MONOLAYER_ASSAY":            True,
    "ORGANOID_ASSAY":             False,
    "MONOLAYER_CELL_TYPE_RATIOS": [1, 0, 0],   # all iPSC at start
    # Biological seeding density: 10,000 cells/cm² on day 3 post-replating.
    # 1000×1000 µm domain = 0.01 cm² → 100 cells match protocol density exactly.
    # Near-domain-wide radius gives near-uniform placement across the xy-plane.
    "MONOLAYER_CLUSTER_RADIUS":   490.0,         # [µm]  near-uniform seeding across ±500 µm domain
    "MONOLAYER_Z":                -15.0,          # [µm]  substrate sits at z=-25; place cells 10 µm above floor
    # Wrap cells in x and y to avoid border pile-up in the finite domain.
    # The override cell_move.cpp already implements wrapf() for all axes.
    "PERIODIC_BOUNDARIES_FOR_CELLS": True,

    # --- Agents ---
    "INCLUDE_CELLS":              True,
    "INCLUDE_CELL_CELL_INTERACTION": True,
    "INCLUDE_CELL_CYCLE":         True,
    # Cell-cycle timing — biological: ~42h for iPSC and NEP; RG ~52h.
    # Phases scale from the base-model 24h reference (G1:S:G2:M = 10:8:4:2 h → same proportions).
    "CYCLE_PHASE_G1_DURATION":    [75600.0, 75600.0, 93600.0],   # [s]  iPSC/NEP 21h, RG 26h
    "CYCLE_PHASE_S_DURATION":     [36000.0, 36000.0, 43200.0],   # [s]  iPSC/NEP 10h, RG 12h
    "CYCLE_PHASE_G2_DURATION":    [18000.0, 18000.0, 21600.0],   # [s]  iPSC/NEP  5h, RG  6h
    "CYCLE_PHASE_M_DURATION":     [21600.0, 21600.0, 28800.0],   # [s]  iPSC/NEP  6h, RG  8h  → totals 42h/42h/52h
    # RG division-rate multiplier slightly suppressed (0.7) to reflect the specialised
    # Notch-mediated cell cycle; the longer cycle duration already handles most of the delay.
    "DIVISION_RATE_MULTIPLIER":   [1.0, 1.0, 0.7],               # [-]  per cell type
    # Fraction of RG divisions that are symmetric (both daughters stay RG).
    # The remaining fraction are asymmetric (one RG + one NEP progenitor).
    "INCLUDE_DIFFUSION":          True,
    "INCLUDE_VASCULARIZATION":    False,
    "INCLUDE_FIBRE_NETWORK":      False,
    "INCLUDE_FOCAL_ADHESIONS":    False,
    "INCLUDE_LUMEN":              False,

    # --- Cell geometry ---
    "N_CELLS":                    300,
    "CELL_RADIUS":                [10.0, 10.0, 10.0],       # [µm]

    # --- Cell motility ---
    "CELL_SPEED_REF":             [5e-4, 3e-4, 1e-4],       # [µm/s]
    "ROTATIONAL_DIFFUSION_RATE":  [2e-3, 1e-3, 2e-4],       # [rad²/s]

    # --- Cell-cell mechanics — scalars disabled; matrices registered in declare_model ---
    "CELL_CELL_ADHESION_K":       [0.0, 0.0, 0.0],          # [nN/µm] (replaced by matrix)
    "CELL_CELL_REPULSION_K":      [4.0, 4.0, 4.0],          # [nN/µm] (fallback; matrix used)
    # DV_MAX caps the cell-cell velocity contribution.  Default = 0.5×CELL_SPEED_REF = 2.5e-4 µm/s,
    # which is so small that adhesion is outcompeted by random motility and cells cannot cluster.
    # Raise to 10×CELL_SPEED_REF so adhesive/repulsive forces dominate self-propulsion.
    "CELL_CELL_DV_MAX":           [5e-3, 3e-3, 1e-3],       # [µm/s]  10× CELL_SPEED_REF

    # --- Diffusion ---
    # sp0/sp1 unchanged at D=0.1 µm²/s.  sp2 reduced to D=0.03 µm²/s to sharpen
    # the local RG signal relative to the background from distributed NEP cells.
    # Signal-to-noise analysis (2-D Green's function, steady state):
    #   Background from ~600 NEP cells: C_bg ≈ N*m_NEP*q / (A*λ) = 1.5 q_RG  (with m_NEP=0.1)
    #   Single-RG local signal at r=10 µm: C_local ≈ q/(2πD)*K0(R/L) ≈ 6.5 q_RG
    #   Ratio C_local / C_bg ≈ 4.3:1  (vs 0.37:1 with old D=0.1, m_NEP=0.5)
    # Diffusion length: L = sqrt(D/λ) = sqrt(0.03/4e-5) = 27.4 µm (~2.7 cell diameters).
    # Only cells within ~27 µm of a committed RG cluster see a significant sp2 boost.
    # Stability: Fi = 3*0.03*60/100 = 0.054 < 0.5;  λ*dt = 4e-5*60 = 0.0024 < 1.
    "DIFFUSION_COEFF_MULTI":      [0.1, 0.1, 0.03],         # [µm²/s]  sp2 tightened to L=27 µm
    "ECM_DEGRADATION_RATE_MULTI": [0.0, 0.0, 4e-5],         # [1/s]  sp2 half-life 4.8h
    # sp2: ALL six faces zero-flux (-1.0).  With first-order degradation the steady-state
    # sp2 profile is set by the local balance of secretion and degradation; no boundary
    # sink is needed.  With D=0.03 µm²/s and L=27 µm the gradient is steeper than before,
    # giving the polarity update a stronger directional cue near the cluster.
    # Index convention: [0]=+X, [1]=-X, [2]=+Y, [3]=-Y, [4]=+Z, [5]=-Z (substrate).
    "BOUNDARY_CONC_INIT_MULTI":   [[2.5]*6, [2.5]*6, [-1.0]*6],
    "BOUNDARY_CONC_FIXED_MULTI":  [[2.5]*6, [2.5]*6, [-1.0]*6],
    # Cell intracellular starting concentrations: sp2=0 so cells start with no internal morphogen
    "INIT_CELL_CONCENTRATION_VALS": [2.5, 2.5, 0.0],        # species 2 starts at 0
    # ECM voxel starting concentrations: sp2 MUST also be 0 (default is 2.5 for all species).
    # Without this override the ECM grid is pre-loaded with sp2=2.5, the autocrine term fires
    # at full strength from step 0, and all cells commit in ~12 minutes instead of ~24 h.
    "INIT_ECM_CONCENTRATION_VALS":  [2.5, 2.5, 0.0],        # species 2 starts at 0
    # C_sp_sat is the equilibrium ECM sp2 that NPC/RG cells drive their local voxel toward.
    # Without this override C_sp_sat[2]=0, so c1=dt*alpha*k_prod*0=0 and NO sp2 is ever secreted.
    # Caps the local sp2 peak so the autocrine drive near the
    # cluster centre is at most k_auto * C_sat (NPC->RG in ~54h from NPC formation).
    "INIT_ECM_SAT_CONCENTRATION_VALS": [0.0, 0.0, 0.5],     # sp2 secretion target [µM]  — raised from 0.5: lets ECM accumulate more sp2
                                                              # so the drive at high-density zones builds faster.
                                                              # SNR unchanged: q_RG cancels in C_local/C_bg ratio.

    # --- Metabolism / secretion ---
    # sp0 and sp1 consumed by all types; sp2 secreted only by committed cells.
    # DE_NOVO_PRODUCTION[2]=1: RG morphogen (sp2) is synthesised de-novo from cellular
    # metabolism — no intracellular pool is depleted when secreting (PhysiCell-style source
    # term).  sp0 and sp1 are nutrients transported from ECM → cell, so they stay at 0
    # (mass-conserved uptake; no de-novo production by cells).
    "INIT_CELL_PRODUCTION_RATES": [0.0, 0.0, 5e-4],         # [1/s] base for fully committed RG
    "CELL_PRODUCTION_MULTIPLIER": [0.0, 0.1, 1.0],          # type 0: silent, 1: low background (0.1×), 2: full
                                                              # NEP reduced from 0.5→0.1: background C_bg drops 5×
                                                              # while local RG signal (C_local, set by D and λ) is
                                                              # unchanged → C_local/C_bg ≈ 4.3:1 vs old 0.37:1.
                                                              # NEP still contributes enough background to allow
                                                              # first-RG nucleation within the 120h window.
    "DE_NOVO_PRODUCTION":         [0, 0, 1],                 # 1 = de-novo (sp2), 0 = mass-conserved (sp0, sp1)

    # --- Simulation timing ---
    # TIME_STEP=60 s. With dx=10 µm (N=6, 1000×1000×50 domain), D=0.03 µm²/s for sp2:
    # Fi = 3×0.03×60/100 = 0.054 << 0.5 (stable).
    # Simulate day 3 (post-replating) → day 8 (rosette analysis): 5 days = 7200 steps.
    "TIME_STEP":                  60.0,                      # [s]
    "STEPS":                      7200,                      # 5 days: 120 h × 3600 s/h ÷ 60 s/step
    "SAVE_EVERY_N_STEPS":         60,                        # save every 1h; fine enough to capture type transitions
    "DEBUG_PRINTING": False,                                 # FLAMEGPU2 debug printing is very verbose; disable for production runs
    "DEBUG_PRINT_INTERVAL":       60,                        # print live stats every 1h of sim time
}

# ---------------------------------------------------------------------------
# FILES — redirect *_file global variables to variant-specific .cpp paths
# ---------------------------------------------------------------------------
FILES = {
    "cell_spatial_location_data_file": str(_HERE / "cell_spatial_location_data.cpp"),
    "cell_cell_interaction_file":      str(_HERE / "cell_cell_interaction.cpp"),
    "cell_move_file":                  str(_HERE / "cell_move.cpp"),
    "cell_cycle_file":                 str(_HERE / "cell_cycle.cpp"),
    # cell_rg_differentiation and cell_rg_polarity_update are new functions
    # registered in register_functions(ctx) below.
}


# ---------------------------------------------------------------------------
# PARAM_DEFAULTS — new variant parameters, declared before user overrides
# ---------------------------------------------------------------------------
PARAM_DEFAULTS = {
    "RG_COMMIT_RATE": 5e-6,    # [1/s]  basal commit rate (iPSC only; community-gated).
                                                          #        This encodes the "community effect": a
                                                          #        minimum local cell density is required before
                                                          #        isolated cells can initiate differentiation.
                                                          #        tau = 1/(5e-6+2.5e-6) = 37h; first NEP at ~28h.
                                                          #        x_eq_basal = 5e-6/7.5e-6 = 0.667 < RG threshold;
                                                          #        sp2 autocrine required to cross into RG territory.
    "RG_COMMIT_AUTOCRINE_RATE": 3.95e-5,    # [1/(s·µM)]  morphogen-driven amplification.
                                                          #        x_eq = drive/(drive+k_decay); drive=k_auto*sp2
                                                          #        τ = 1/(k_auto*sp2 + k_decay);
                                                          #          at sp2=0.14µM: τ = 1/(8.4e-6+1e-6) = 29h  (was 62h at 2.5e-5)
                                                          #          at sp2=0.30µM: τ = 1/(18e-6+1e-6) = 14.6h
                                                          #        x_eq at sp2=0.14: 8.4e-6/9.4e-6 = 0.89 >> 0.67
                                                          #        First RG expected ~65h (NEP at ~22h + 43h drive at rising sp2).
    "RG_COMMIT_INHIBIT_RATE": 2e-5,    # [1/s]  Notch-Delta lateral inhibition rate.
                                                          #        x_eq = drive/(drive+k_decay+k_inhibit*delta)
                                                          #        1 RG neighbor (delta~0.08), sp2=0.22: x_eq=0.679 -> borderline
                                                          #        2 RG neighbors (delta~0.16), sp2=0.22: x_eq=0.567 -> inhibited ✓
                                                          #        Boundary at ~2 RG neighbors -> small 7-cell rosettes.
    "RG_COMMIT_THRESHOLD_NEP": 0.35,    # [-]
    "RG_COMMIT_THRESHOLD_RG": 0.67,    # [-]
    "RG_EPITHELIAL_RATE": 2e-6,    # [1/s]  τ ≈ 140 h → polarity develops
                                                          #        only for fully committed RG in 7 days;
                                                          #        also gated on cell_type==2 so NEP
                                                          #        cells never accumulate epi>0
    "RG_POLARITY_SP2_THRESHOLD": 0.1,     # [uM]  sp2 gate for z-bias; at L=50 um: C(75 um)~0.09 < threshold
    "RG_SUBSTRATE_K": 1e-4,    # [nN/µm / (nN·s/µm)] → effective 1/s
                                                          #        stability: λ = K/D·dt = 1e-4/0.4×60 ≈ 0.015 (< 1, stable)
                                                          #        equilibrium height: z_eq = bias·D/K
                                                          #          RG  (bias=8e-4): z_eq ≈  8 µm (rosette elevation)
                                                          #          NEP (bias=5e-4): z_eq ≈  5 µm
                                                          #          iPSC (bias=0):   z_eq =  0 µm (stays on substrate)
    "RG_SUBSTRATE_Z0": 0.0,    # [µm above COORD_BOUNDARY_Z_NEG]
                                                          #        z_rest = COORD_BOUNDARY_Z_NEG + RG_SUBSTRATE_Z0
                                                          #        = -75 + 75 = 0 µm (domain centre),
                                                          #        consistent with MONOLAYER_Z = 0.0
    "RG_APICAL_BIAS_RG": 8e-4,    # [µm/s] for RG type; prevents rapid z-detachment
    "RG_APICAL_BIAS_NEP": 5e-4,    # [µm/s] for NEP (neuroepithelial progenitor) type
    # Adhesion matrix: 3×3 flattened row-major, indexed as [self_type * 3 + nb_type]  [nN/µm]
    # Rows = self cell type; columns = neighbour cell type.
    # Biological rationale:
    #   iPSC (0) — few adhesion molecules; weak attraction to all types
    #   NEP (1)  — N-cadherin begins to be expressed; moderate homotypic adhesion
    #   RG  (2)  — N-cadherin / NCAM rich junctions; strong homotypic adhesion drives
    #              rosette assembly; further boosted by epithelialization_level (×RG_EPITHELIAL_ADHESION_BOOST)
    #              nb:  iPSC  NEP   RG
    #   self: iPSC  [  0.4,  0.4,  0.2 ]
    #         NEP   [  0.4,  0.8,  0.6 ]
    #         RG    [  0.2,  0.6,  1.5 ]   <- max with boost = 1.5 × 2.5 = 3.75 < repulsion 4.0
    #                                         gap maintained at all epithelialization levels
    "RG_ADHESION_MATRIX": [0.4, 0.4, 0.2,
                                 0.4, 0.8, 0.6,
                                 0.2, 0.6, 1.5],
    "RG_REPULSION_MATRIX": [4.0, 4.0, 4.0,
                               4.0, 4.0, 4.0,
                               4.0, 4.0, 4.0],  # [nN/µm] RG-RG repulsion = same as others
    "RG_EPITHELIAL_ADHESION_BOOST": 2.5,     # [-]  max RG-RG = 1.2×2.5=3.0
    "RG_COMMIT_NOISE": 7e-5,    # [1/s / sqrt(s)]  Ito noise on commitment ODE
                                       # sigma_total(24h) = 1e-4 * sqrt(86400) ~ 0.029
                                       # NPC timing spread ~ +/-0.029 / (5e-6 * 0.65) ~ +/-2.5h
    "RG_INTRINSIC_APICAL_Z": 2e-3,  # [-/step]  blend alpha toward (0,0,1) per step
                                       # For RG cells alpha = 2e-3 * commit (~1.4e-3 at commit=0.7)
                                       # -> half-life ~8h: aligns quickly after RG commitment.
                                       # For NPC cells alpha = 2e-3 * epi * commit (much slower;
                                       # at epi=0.1, commit=0.5: half-life ~115h)
    "RG_LUMEN_BIAS_STRENGTH": 4e-3,  # [-/step]  XY blend toward local RG-centroid lumen cue
    "RG_LUMEN_SEARCH_RADIUS": 84.0,  # [um]       neighbour radius for local lumen centroid (scaled 2× for r=10 µm)
    "RG_LUMEN_MIN_NEIGHBOURS": 2.0,  # [-]        minimum alive RG neighbours to enable lumen cue
    "RG_APICAL_NOISE_AMP": 1e-3,  # [-/step]  xy noise std dev for cells outside the morphogen gate
    "RG_XY_SPRING_K": 5e-6,    # [1/s]  xy substrate spring stiffness for NPC/RG;
                                       #        anchor slips at 20 µm so cells can aggregate
    "RG_XY_BOND_BREAK": 40.0,   # [µm]   bond-rupture distance: anchor slips to current
                                       #        position when cell has moved >40 µm from it
    "RG_COMMIT_DECAY_RATE": 1.0e-6,  # [1/s]  first-order decay of rg_commit_level.
                                       #          effective_decay = 2.5e-6 + 0.96e-6 = 3.46e-6
                                       #          No sp2:        x_eq = 5e-6/8.46e-6 = 0.591 -> fence holds
                                       #          sp2=0.14uM:    x_eq = 7.8e-6/11.26e-6 = 0.693 -> NPC
                                       #          sp2=0.17uM:    x_eq = 8.4e-6/11.86e-6 = 0.708 -> RG
                                       #        Fence holds at mean sp2; rosette grows where sp2 peaks.
    "RG_COMMUNITY_MIN_DENSITY": 4.0,   # [-]  minimum live spatial neighbours to fully gate
    "RG_SYMMETRIC_DIVISION_PROB": 0.25,
    "MIN_ROSETTE_SIZE": 12,
}

                                       #        the basal commit drive (community effect).
                                       #        community_gate = min(1, n_nbrs / RG_COMMUNITY_MIN_DENSITY)
                                       #        Isolated cells (< 4 neighbours within the
                                       #        spatial search radius) have proportionally
                                       #        reduced basal differentiation drive.



# ---------------------------------------------------------------------------
# configure_layers — full layer sequence with two inserted layers
# ---------------------------------------------------------------------------
def configure_layers(ctx):
    """Full RG schedule; division intentionally precedes metabolism."""
    model, config = ctx.model, ctx.config
    # --- Convenience flags (effective configuration) -----------------------------
    INCLUDE_DIFFUSION           = config.get("INCLUDE_DIFFUSION",          True)
    INCLUDE_CELLS               = config.get("INCLUDE_CELLS",              True)
    INCLUDE_CELL_CELL_INTERACTION = config.get("INCLUDE_CELL_CELL_INTERACTION", True)
    INCLUDE_CELL_CYCLE          = config.get("INCLUDE_CELL_CYCLE",         False)
    INCLUDE_VASCULARIZATION     = config.get("INCLUDE_VASCULARIZATION",    False)
    INCLUDE_FIBRE_NETWORK       = config.get("INCLUDE_FIBRE_NETWORK",      False)
    INCLUDE_FOCAL_ADHESIONS     = config.get("INCLUDE_FOCAL_ADHESIONS",    False)
    INCLUDE_LUMEN               = config.get("INCLUDE_LUMEN",              False)
    ORGANOID_ASSAY              = config.get("ORGANOID_ASSAY",             False)
    MOVING_BOUNDARIES           = config.get("MOVING_BOUNDARIES",          False)
    INCLUDE_VASCULAR_CELL_RECRUITMENT = config.get("INCLUDE_VASCULAR_CELL_RECRUITMENT", False)
    INCLUDE_CELL_FNODE_REPULSION = config.get("INCLUDE_CELL_FNODE_REPULSION", False)
    INCLUDE_NETWORK_REMODELING  = config.get("INCLUDE_NETWORK_REMODELING", False)
    HETEROGENEOUS_DIFFUSION     = config.get("HETEROGENEOUS_DIFFUSION",    False)

    # --- L0: VASC (skipped — INCLUDE_VASCULARIZATION = False) ---

    if config.get("MULTISCALE_DIFFUSION"):
        model.newLayer("L0_ECM_Diffusion_Boundary").addAgentFunction("ECM", "ecm_boundary_concentration_conditions")

    # --- L1: Agent locations ---
    model.newLayer("L1_Agent_Locations").addAgentFunction("BCORNER", "bcorner_output_location_data")
    # ECM messages carry mechanical state as well as concentrations.
    if INCLUDE_DIFFUSION or MOVING_BOUNDARIES:
        model.Layer("L1_Agent_Locations").addAgentFunction("ECM", "ecm_grid_location_data")
    if INCLUDE_CELLS:
        model.Layer("L1_Agent_Locations").addAgentFunction("CELL", "cell_spatial_location_data")

    # --- L2: Boundary interactions ---
    if INCLUDE_DIFFUSION and not config.get("MULTISCALE_DIFFUSION"):
        model.newLayer("L2_ECM_Boundary_Interactions").addAgentFunction("ECM", "ecm_boundary_concentration_conditions")

    # --- L2b: Cell cycle (override enabled; runs before metabolism so newly born
    #          cells are metabolised in the same step they are created) ---
    if INCLUDE_CELLS and INCLUDE_CELL_CYCLE:
        model.newLayer("L2b_Cell_Cycle").addAgentFunction("CELL", "cell_cycle")

    # --- L3: Metabolism ---
    aggregate = config.get("DIFFUSION_AGGREGATE_EXCHANGE", False)
    if INCLUDE_CELLS and INCLUDE_DIFFUSION and not aggregate:
        model.newLayer("L3_Metabolism").addAgentFunction("CELL", "cell_ecm_interaction_metabolism")

    # --- L3b: RG differentiation (NEW) ---
    if INCLUDE_CELLS and not aggregate:
        model.newLayer("L3b_RG_Differentiation").addAgentFunction("CELL", "cell_rg_differentiation")

    # --- L4-L6: ECM Csp update, diffusion, boundary ---
    if INCLUDE_DIFFUSION:
        model.newLayer("L4_ECM_Csp_Update").addAgentFunction("ECM", "ecm_Csp_update")
        if HETEROGENEOUS_DIFFUSION and INCLUDE_FIBRE_NETWORK:
            model.newLayer("L4_ECM_Dsp_Update").addAgentFunction("ECM", "ecm_Dsp_update")
    if INCLUDE_DIFFUSION or MOVING_BOUNDARIES:
        model.newLayer("L5_Diffusion").addAgentFunction("ECM", "ecm_ecm_interaction")
    if config.get("MULTISCALE_DIFFUSION"):
        ctx.add_multiscale_diffusion_layers()
    if INCLUDE_CELLS and aggregate:
        # Differentiation must see the final field, after CELL accounting.
        model.newLayer("L3b_RG_Differentiation").addAgentFunction("CELL", "cell_rg_differentiation")
    if INCLUDE_DIFFUSION:
        model.newLayer("L6_Diffusion_Boundary").addAgentFunction("ECM", "ecm_boundary_concentration_conditions")

    # --- L6b: RG polarity update (NEW) ---
    if INCLUDE_CELLS:
        model.newLayer("L6b_RG_Polarity_Update").addAgentFunction("CELL", "cell_rg_polarity_update")

    # --- L7: Cell-cell interaction and stress ---
    if INCLUDE_CELLS and INCLUDE_CELL_CELL_INTERACTION:
        model.newLayer("L7_CELL_CELL_Interaction").addAgentFunction("CELL", "cell_cell_interaction")
    if INCLUDE_CELLS:
        model.newLayer("L7_CELL_Stress_State_Update").addAgentFunction("CELL", "cell_stress_state_update")

    # --- L8: Movement ---
    if INCLUDE_CELLS:
        model.newLayer("L8_CELL_Movement").addAgentFunction("CELL", "cell_move")
    if MOVING_BOUNDARIES:
        model.newLayer("L8_BCORNER_Movement").addAgentFunction("BCORNER", "bcorner_move")
        model.newLayer("L8_ECM_Movement").addAgentFunction("ECM", "ecm_move")



def validate_config(config):
    """Reject combinations the RG kernels and explicit schedule do not support."""
    import math
    if not config["INCLUDE_CELLS"] or not config["INCLUDE_DIFFUSION"]:
        raise ValueError("radial_glia requires INCLUDE_CELLS and INCLUDE_DIFFUSION")
    if config["N_CELL_TYPES"] != 3 or config["N_SPECIES"] != 3:
        raise ValueError("radial_glia kernels require three cell types and three species")
    unsupported = [name for name in ("INCLUDE_FIBRE_NETWORK", "INCLUDE_FOCAL_ADHESIONS",
                   "INCLUDE_LUMEN", "INCLUDE_VASCULARIZATION") if config[name]]
    if unsupported:
        raise ValueError(f"radial_glia configure_layers does not schedule: {unsupported}")
    for name, default in PARAM_DEFAULTS.items():
        value = config[name]
        values = value if isinstance(value, (list, tuple)) else [value]
        if isinstance(default, list) and len(values) != len(default):
            raise ValueError(f"{name} must contain {len(default)} values")
        if any(not isinstance(v, (int, float)) or not math.isfinite(v) for v in values):
            raise ValueError(f"{name} must contain finite numeric values")
        if name != "RG_SUBSTRATE_Z0" and any(v < 0 for v in values):
            raise ValueError(f"{name} must be non-negative")
    if not 0 <= config["RG_SYMMETRIC_DIVISION_PROB"] <= 1:
        raise ValueError("RG_SYMMETRIC_DIVISION_PROB must be between zero and one")
    if not 0 <= config["RG_COMMIT_THRESHOLD_NEP"] <= config["RG_COMMIT_THRESHOLD_RG"] <= 1:
        raise ValueError("RG commitment thresholds must satisfy 0 <= NEP <= RG <= 1")
    if config["MIN_ROSETTE_SIZE"] < 1 or int(config["MIN_ROSETTE_SIZE"]) != config["MIN_ROSETTE_SIZE"]:
        raise ValueError("MIN_ROSETTE_SIZE must be a positive integer")


def declare_model(ctx):
    """Extend the existing CELL and its spatial message using native FLAMEGPU."""
    cell = ctx.agents["CELL"]
    cell.newVariableFloat("rg_commit_level",         0.0)  # [-] logistic commit state (0=iPSC, 1=RG)
    cell.newVariableFloat("epithelialization_level", 0.0)  # [-] junction coverage (0=unpolarised, 1=epithelial)
    cell.newVariableFloat("rosette_maturity",        0.0)  # [-] rosette formation index
    cell.newVariableFloat("apx", 0.0)  # apical polarity vector x
    cell.newVariableFloat("apy", 0.0)  # apical polarity vector y
    cell.newVariableFloat("apz", 0.0)  # apical polarity vector z
    cell.newVariableFloat("rg_neighbour_density", 0.0)  # normalised local RG-cell count
    cell.newVariableFloat("morphogen_local",      0.0)  # cached ECM morphogen concentration sample (sp2) at cell location
    cell.newVariableInt("rg_committed", 0)              # 0/1 irreversible commit flag
    cell.newVariableFloat("substrate_anchor_x", 0.0)   # xy substrate anchor position for bond-spring (NEP/RG)
    cell.newVariableFloat("substrate_anchor_y", 0.0)
    message = ctx.messages["cell_spatial_location_message"]
    message.newVariableFloat("rg_commit_level")
    message.newVariableFloat("epithelialization_level")
    message.newVariableFloat("apx")
    message.newVariableFloat("apy")
    message.newVariableFloat("apz")

    # All consumers must be covered; each kernel still applies its own cutoff.
    message.setRadius(max(ctx.config["MAX_SEARCH_RADIUS_CELL_CELL_INTERACTION"],
                          ctx.config["RG_LUMEN_SEARCH_RADIUS"]))
    env, config = ctx.env, ctx.config
    env.newPropertyFloat("RG_COMMIT_RATE", config["RG_COMMIT_RATE"])
    env.newPropertyFloat("RG_COMMIT_AUTOCRINE_RATE", config["RG_COMMIT_AUTOCRINE_RATE"])
    env.newPropertyFloat("RG_COMMIT_INHIBIT_RATE", config["RG_COMMIT_INHIBIT_RATE"])
    env.newPropertyFloat("RG_COMMIT_THRESHOLD_NEP", config["RG_COMMIT_THRESHOLD_NEP"])
    env.newPropertyFloat("RG_COMMIT_THRESHOLD_RG", config["RG_COMMIT_THRESHOLD_RG"])
    env.newPropertyFloat("RG_EPITHELIAL_RATE", config["RG_EPITHELIAL_RATE"])
    env.newPropertyFloat("RG_POLARITY_SP2_THRESHOLD", config["RG_POLARITY_SP2_THRESHOLD"])
    env.newPropertyFloat("RG_SUBSTRATE_K", config["RG_SUBSTRATE_K"])
    env.newPropertyFloat("RG_SUBSTRATE_Z0", config["RG_SUBSTRATE_Z0"])
    env.newPropertyFloat("RG_APICAL_BIAS_RG", config["RG_APICAL_BIAS_RG"])
    env.newPropertyFloat("RG_APICAL_BIAS_NEP", config["RG_APICAL_BIAS_NEP"])
    env.newPropertyFloat("RG_EPITHELIAL_ADHESION_BOOST", config["RG_EPITHELIAL_ADHESION_BOOST"])
    env.newPropertyFloat("RG_COMMIT_NOISE", config["RG_COMMIT_NOISE"])
    env.newPropertyFloat("RG_INTRINSIC_APICAL_Z", config["RG_INTRINSIC_APICAL_Z"])
    env.newPropertyFloat("RG_LUMEN_BIAS_STRENGTH", config["RG_LUMEN_BIAS_STRENGTH"])
    env.newPropertyFloat("RG_LUMEN_SEARCH_RADIUS", config["RG_LUMEN_SEARCH_RADIUS"])
    env.newPropertyFloat("RG_LUMEN_MIN_NEIGHBOURS", config["RG_LUMEN_MIN_NEIGHBOURS"])
    env.newPropertyFloat("RG_APICAL_NOISE_AMP", config["RG_APICAL_NOISE_AMP"])
    env.newPropertyFloat("RG_XY_SPRING_K", config["RG_XY_SPRING_K"])
    env.newPropertyFloat("RG_XY_BOND_BREAK", config["RG_XY_BOND_BREAK"])
    env.newPropertyFloat("RG_COMMIT_DECAY_RATE", config["RG_COMMIT_DECAY_RATE"])
    env.newPropertyFloat("RG_COMMUNITY_MIN_DENSITY", config["RG_COMMUNITY_MIN_DENSITY"])
    env.newPropertyFloat("RG_SYMMETRIC_DIVISION_PROB", config["RG_SYMMETRIC_DIVISION_PROB"])
    env.newPropertyArrayFloat("RG_ADHESION_MATRIX", config["RG_ADHESION_MATRIX"])
    env.newPropertyArrayFloat("RG_REPULSION_MATRIX", config["RG_REPULSION_MATRIX"])


def register_functions(ctx):
    cell = ctx.agents["CELL"]
    for name in ("cell_rg_differentiation", "cell_rg_polarity_update"):
        function = cell.newRTCFunctionFile(name, str(_HERE / f"{name}.cpp"))
        function.setMessageInput("cell_spatial_location_message")
        ctx.functions[f"CELL.{name}"] = function


def register_runtime(ctx):
    from .runtime import initialize_cell, CELL_VTK_EXTRA_SCALARS, CELL_VTK_EXTRA_VECTORS
    from .runtime import Metrics, DebugStats

    ctx.add_agent_initializer("CELL", initialize_cell)
    ctx.cell_vtk_scalars.extend(CELL_VTK_EXTRA_SCALARS)
    ctx.cell_vtk_vectors.extend(CELL_VTK_EXTRA_VECTORS)
    metrics = Metrics(ctx)
    ctx.add_init_function(metrics.initialize)
    if ctx.config["DEBUG_PRINT_INTERVAL"] > 0:
        ctx.add_step_function(DebugStats(ctx).run)
    if ctx.config["SAVE_PICKLE"]:
        ctx.add_step_function(metrics.run)
