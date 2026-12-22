"""Schedule extracellular transport and CELL metabolism on the ECM grid.

ECM agents are the diffusion nodes. Each node stores one concentration per
species in ``ECM.C_sp``. Mechanical links allow the grid to move between main
steps. FNODE agents represent fibres and can affect local diffusivity.

Integration with the main model
-------------------------------
``model.py`` creates DiffusionEngine after declaring the ECM and CELL agents.
``helper_module.plan_diffusion`` groups species with the same substep count and
early-exit policy. Each group has one ECM submodel, even for a single substep.
The diffusion stability bound and any requested maximum timestep determine
the number N of equal substeps in one main interval T = TIME_STEP.

TIME_STEP_DIFFUSION = None uses the stability bound alone. For T = 1 s and
TIME_STEP_DIFFUSION = [0.0025, 0.005, 1.0] in seconds, the planner assigns
[400, 200, 1] updates to species [0, 1, 2] if stability permits these durations.
With DIFFUSION_EARLY_EXIT = [True, False, False] and DIFFUSION_CHECK_INTERVAL
set to 100, only species 0 can stop early, after 100, 200 or 300 updates.

Data flow during one main step
------------------------------
1. Prepare the grid. Update local diffusivities when enabled, apply vascular
   floors and prescribed faces, then clear the exchange buffers if cells are
   present. Positions, transport coefficients and cell rates stay fixed while
   the submodels run.
2. Collect CELL rates once. For each species, multiscale_cell_exchange gives
   each live cell a net secretion rate a - b*C at extracellular concentration C.
   Dividing the voxel sums of a and b by its reference volume gives A and B.
   These coefficients stay fixed while the net exchange rate A - B*C varies
   with C. The term B includes both uptake and the decrease in secretion as C rises.
3. Advance each group. Each substep publishes the previous ECM field, then
   applies diffusion, decay and the combined exchange of all cells in a voxel.
   For h = T/N, the exchange update is (C_after_decay + h*A) / (1 + h*B).
   Vascular floors and prescribed faces are reapplied. On early exit the last
   field is held for the remaining time. No CELL functions run in this loop.
4. Publish the final field for all species. multiscale_cell_account integrates
   each cell's own exchange over T and applies its intracellular reactions once.
   Customize those equations in the marked block in multiscale_cell_account.cpp.

When C_SP_MACRO contains a concentration
---------------------------------------
The shared arrays are indexed by [species][grid_lin_id]. ECM.C_sp holds the
evolving concentration throughout. With cells enabled, C_SP_MACRO has two uses.

    Before L5_Diffusion_Prepare   Published concentration (initial or latest)
    L5_Diffusion_Prepare          Zero, ready to accumulate sources
    L5_Exchange_Rates and groups  A = sum(a) / voxel volume [concentration/s]
    After L5_Diffusion_Commit     Final concentration copied from ECM.C_sp

This reuse saves one float32 array of size N_SPECIES * ECM_POPULATION_SIZE.
C_SP_LOSS_MACRO holds B [1/s]. Where B is positive, EXCHANGE_OFFSET stores
the mean concentration over the substep endpoints minus the final value.
Without cells the solver skips rate collection and accounting. C_SP_MACRO
keeps the published concentration until the final commit.

Variants call ``ctx.add_multiscale_diffusion_layers()`` once after publishing
the grid and any source data. Place concentration readers such as chemotaxis
after that call to sample the completed field. During transport, read ECM.C_sp
or the substep message. See docs/auto/wiki/Tutorial-Multiscale-Diffusion.md.
"""

from dataclasses import dataclass

import pyflamegpu

from helper_module import DiffusionGroup, reject_trial


class CheckDiffusionStability(pyflamegpu.HostFunction):
    """Reject invalid geometry/data or an unsafe fixed diffusion timestep.

    The agent function sets a named error code. Checking before the next
    substep (or the final macro commit) prevents a failed update from being
    accepted or exported. This check never changes the planned timestep.
    """

    def run(self, api):
        error = api.agent("ECM").maxUInt("diffusion_error")
        if error == 1:
            reject_trial("Invalid concentration, diffusion coefficient or neighbor distance in ECM transport")
        if error == 2:
            reject_trial("Multiscale diffusion exceeded the fixed CFL bound. "
                         "Choose a smaller DIFFUSION_MIN_SPACING or TIME_STEP_DIFFUSION and restart.")


class DiffusionSubmodelDebug(pyflamegpu.HostFunction):
    """Report submodel calls and two ECM probes without logging every substep."""

    def __init__(self, group_index, group, phase, dimensions, interval, time_step, log_cell=False, condition=None):
        super().__init__()
        self.group_index = group_index
        self.group = group
        self.phase = phase
        self.interval = interval
        self.time_step = time_step
        self.log_cell = log_cell
        self.condition = condition
        center = tuple(n // 2 for n in dimensions)
        neighbor = (min(center[0] + 1, dimensions[0] - 1), center[1], center[2])
        self.probes = {center: "center", neighbor: "+x neighbor"}

    def run(self, api):
        step = api.getStepCounter() + 1
        if step != 1 and step % self.interval != 0:
            return
        count = str(self.group.substeps)
        if self.group.early_exit and self.condition is not None:
            count = f"{self.condition.last_count}/{self.group.substeps}"
        print(f"[DIFFUSION] main step {step} | t={(step - 1) * self.time_step:g}.."
              f"{step * self.time_step:g} s | submodel {self.group_index} {self.phase} | "
              f"species={list(self.group.species)} | {count} x {self.group.dt:g} s")
        for item in api.agent("ECM").getPopulationData():
            grid = tuple(item.getVariableUInt8(f"grid_{axis}") for axis in "ijk")
            if grid in self.probes:
                xyz = tuple(item.getVariableFloat(axis) for axis in "xyz")
                concentrations = ", ".join(f"{value:.6g}" for value in item.getVariableArrayFloat("C_sp"))
                print(f"  ECM {self.probes[grid]} grid={grid} xyz={xyz} C_sp=[{concentrations}]")
        if self.log_cell:
            for item in api.agent("CELL").getPopulationData():
                xyz = tuple(item.getVariableFloat(axis) for axis in "xyz")
                concentrations = ", ".join(f"{value:.6g}" for value in item.getVariableArrayFloat("C_sp"))
                print(f"  CELL id={item.getVariableInt('id')} xyz={xyz} C_sp=[{concentrations}]")
                break  # One representative cell is enough for a debug sample.


class CheckCellExchange(pyflamegpu.HostFunction):
    """Check CELL inputs after rate collection and results after intracellular reactions."""

    def run(self, api):
        error = api.agent("CELL").maxUInt8("exchange_error")
        if error:
            reasons = {1: "check radius, position and voxel geometry",
                       2: "check rates, saturation and intracellular amounts",
                       3: "non-finite transfer or overdrawn intracellular pool",
                       4: "invalid intracellular reaction result, check TIME_STEP * k_reaction"}
            reject_trial(f"Invalid aggregated CELL exchange: {reasons[error]}")


class ExitAfterDiffusionSubsteps(pyflamegpu.HostCondition):
    """Check stability every substep and early exit at group checkpoints.

    The ECM kernel flags any species whose projected drift or transfer
    balance fails the tolerance test. Continue if any node is pending and
    the field changed. Under fixed inputs, a repeated float32 field cannot
    advance further. Count such stops separately when the test still fails.
    """

    def __init__(self, substeps, check_interval=0):
        super().__init__()
        self.substeps = substeps
        self.check_interval = check_interval
        self.calls = self.executed = self.early_exits = self.last_count = 0
        self.roundoff_stops = 0
        self.stability_check = CheckDiffusionStability()

    def run(self, api):
        self.stability_check.run(api)
        # FLAMEGPU evaluates this before incrementing the local step counter.
        # The counter resets each time the parent invokes this submodel.
        completed_substeps = api.getStepCounter() + 1
        if completed_substeps < self.substeps:
            if not self.check_interval or completed_substeps % self.check_interval:
                return pyflamegpu.CONTINUE
            if api.agent("ECM").maxUInt8("diffusion_pending"):
                if api.agent("ECM").maxUInt8("diffusion_changed"):
                    return pyflamegpu.CONTINUE
                # All inputs except C are frozen. An identical float32 field
                # will repeat exactly, even if the analytic residual persists.
                self.roundoff_stops += 1
            self.early_exits += 1
        self.calls += 1
        self.last_count = completed_substeps
        self.executed += completed_substeps
        return pyflamegpu.EXIT


def _new_diffusion_message(model, size, dimensions, heterogeneous):
    """Declare the position/concentration message used within a diffusion model."""
    message = model.newMessageArray3D("multiscale_ecm_diffusion_message")
    message.setDimensions(*dimensions)
    for name in ("x", "y", "z"):
        message.newVariableFloat(name)
    message.newVariableArrayFloat("C_sp", size)
    if heterogeneous:
        message.newVariableArrayFloat("D_sp", size)


@dataclass
class _Clock:
    """Keep the FLAMEGPU model, binding and Python callbacks alive together."""

    group: DiffusionGroup
    model: pyflamegpu.ModelDescription
    binding: object
    condition: ExitAfterDiffusionSubsteps
    debug: tuple = ()


class DiffusionEngine:
    """Register ECM submodels and optional CELL exchange on a parent model.

    Construction defines the variables, messages, callbacks and bindings.
    The caller chooses where transport runs by calling ``add_layers()``.
    """

    def __init__(self, model, config):
        self.model = model
        self.config = config
        self.size = config["N_SPECIES"]
        self.dimensions = config["ECM_AGENTS_PER_DIR"]
        self.cells = config["INCLUDE_CELLS"]
        env = model.Environment()
        env.newPropertyUInt("INCLUDE_CELLS", int(self.cells))
        env.newPropertyFloat("DIFFUSION_CFL_SAFETY", config["DIFFUSION_CFL_SAFETY"])
        # Each species has six face values in +X, -X, +Y, -Y, +Z, -Z order.
        for name in ("BOUNDARY_CONC_INIT_MULTI", "BOUNDARY_CONC_FIXED_MULTI"):
            env.newPropertyArrayFloat(name, [value for row in config[name] for value in row])
        ecm = model.Agent("ECM")
        for name in ("diffusion_boundary", "diffusion_vascular_floor"):
            ecm.newVariableArrayFloat(name, self.size, [-1.0] * self.size)
        ecm.newRTCFunctionFile("multiscale_ecm_diffusion_prepare", "multiscale_ecm_diffusion_prepare.cpp")
        ecm.newRTCFunctionFile("multiscale_ecm_diffusion_commit", "multiscale_ecm_diffusion_commit.cpp")
        if self.cells:
            self._register_exchange()
        self.clocks = [self._new_clock(i, group) for i, group in enumerate(config["DIFFUSION_GROUPS"])]

    def _register_exchange(self):
        """Allocate shared voxel buffers and retain each cell's own transfer coefficients."""
        # model.py declares C_SP_MACRO. These two arrays have the same dimensions.
        for name in ("C_SP_LOSS_MACRO", "EXCHANGE_OFFSET"):
            self.model.Environment().newMacroPropertyFloat(name, self.size, self.config["ECM_POPULATION_SIZE"])
        cell = self.model.Agent("CELL")
        cell.newVariableUInt8("exchange_error", 0)
        cell.newVariableInt("exchange_voxel", -1)
        cell.newVariableArrayFloat("exchange_source", self.size)
        cell.newVariableArrayFloat("exchange_loss", self.size)
        cell.newRTCFunctionFile("multiscale_cell_exchange", "multiscale_cell_exchange.cpp").setMessageInput(
            "ecm_grid_location_message")
        cell.newRTCFunctionFile("multiscale_cell_account", "multiscale_cell_account.cpp")
        self.exchange_check = CheckCellExchange()

    def _new_clock(self, index, group):
        """Bind one species group to the parent ECM population and its shared arrays."""
        config = self.config
        name = f"multiscale_diffusion_group_{index}"
        sub = pyflamegpu.ModelDescription(name)
        env = sub.Environment()
        interval = config["DIFFUSION_CHECK_INTERVAL"] if group.early_exit else 0
        env.newPropertyUInt("DIFFUSION_SUBSTEPS", group.substeps)
        env.newPropertyFloat("TIME_STEP_DIFFUSION", group.dt)
        env.newPropertyArrayUInt("DIFFUSION_ACTIVE_SPECIES", [int(i in group.species) for i in range(self.size)])
        env.newPropertyUInt("DIFFUSION_CHECK_INTERVAL", interval)
        env.newPropertyFloat("DIFFUSION_REL_TOL", config["DIFFUSION_REL_TOL"])
        env.newPropertyFloat("DIFFUSION_ABS_TOL", config["DIFFUSION_ABS_TOL"])
        env.newPropertyUInt("INCLUDE_CELLS", int(self.cells))
        env.newPropertyArrayUInt("ECM_AGENTS_PER_DIR", self.dimensions)
        env.newPropertyArrayFloat("ECM_DEGRADATION_RATE_MULTI", config["ECM_DEGRADATION_RATE_MULTI"])
        env.newPropertyUInt("HETEROGENEOUS_DIFFUSION", config["HETEROGENEOUS_DIFFUSION"])
        env.newPropertyArrayFloat("DIFFUSION_COEFF_MULTI", config["DIFFUSION_COEFF_MULTI"])
        env.newPropertyFloat("DIFFUSION_CFL_SAFETY", config["DIFFUSION_CFL_SAFETY"])

        ecm = sub.newAgent("ECM")
        for axis in ("x", "y", "z"):
            ecm.newVariableFloat(axis)
        for grid_axis in ("grid_i", "grid_j", "grid_k"):
            ecm.newVariableUInt8(grid_axis)
        if config["HETEROGENEOUS_DIFFUSION"]:
            ecm.newVariableArrayFloat("D_sp", self.size)
        for field in ("C_sp", "diffusion_boundary", "diffusion_vascular_floor"):
            ecm.newVariableArrayFloat(field, self.size)
        ecm.newVariableUInt("diffusion_error", 0)
        if group.early_exit:
            ecm.newVariableUInt8("diffusion_pending", 0)
            ecm.newVariableUInt8("diffusion_changed", 0)
        buffers = ("C_SP_MACRO", "C_SP_LOSS_MACRO", "EXCHANGE_OFFSET") if self.cells else ()
        if self.cells:
            ecm.newVariableInt("grid_lin_id")
        for buffer in buffers:
            env.newMacroPropertyFloat(buffer, self.size, config["ECM_POPULATION_SIZE"])
        _new_diffusion_message(sub, self.size, self.dimensions, config["HETEROGENEOUS_DIFFUSION"])
        ecm.newRTCFunctionFile("multiscale_ecm_diffusion_output", "multiscale_ecm_diffusion_output.cpp").setMessageOutput(
            "multiscale_ecm_diffusion_message")
        ecm.newRTCFunctionFile("multiscale_ecm_diffusion_step", "multiscale_ecm_diffusion_step.cpp").setMessageInput(
            "multiscale_ecm_diffusion_message")
        sub.newLayer("Publish_Concentrations").addAgentFunction("ECM", "multiscale_ecm_diffusion_output")
        sub.newLayer("Diffusion_Step").addAgentFunction("ECM", "multiscale_ecm_diffusion_step")
        condition = ExitAfterDiffusionSubsteps(group.substeps, interval)
        sub.addExitCondition(condition)
        binding = self.model.newSubModel(name, sub)
        binding.bindAgent("ECM", "ECM", True, True)
        for buffer in buffers:
            binding.SubEnvironment().mapMacroProperty(buffer, buffer)
        for prop in ("ECM_AGENTS_PER_DIR", "ECM_DEGRADATION_RATE_MULTI", "HETEROGENEOUS_DIFFUSION",
                     "DIFFUSION_COEFF_MULTI", "DIFFUSION_CFL_SAFETY", "INCLUDE_CELLS"):
            binding.SubEnvironment().mapProperty(prop, prop)

        clock = _Clock(group, sub, binding, condition)
        debug_interval = config.get("DEBUG_PRINT_INTERVAL", 0)
        if config.get("DEBUG_PRINTING") and debug_interval > 0:
            clock.debug = (
                DiffusionSubmodelDebug(index, group, "START", self.dimensions, debug_interval,
                                       config["TIME_STEP"], log_cell=self.cells and index == 0),
                DiffusionSubmodelDebug(index, group, "END", self.dimensions, debug_interval,
                                       config["TIME_STEP"], condition=condition),
            )
        return clock

    def add_layers(self):
        """Insert one complete transport interval into the parent layer sequence.

        With cells enabled, ecm_grid_location_message must be available on
        entry. Schedule movement and other consumers of the updated field
        after the commit and CELL accounting layers.
        """
        layer = self.model.newLayer
        if self.config["HETEROGENEOUS_DIFFUSION"]:
            if self.config["INCLUDE_FIBRE_NETWORK"]:
                layer("L4_ECM_Dsp_Update").addAgentFunction("ECM", "ecm_Dsp_update")
            if self.cells and self.config["INCLUDE_LUMEN"]:
                layer("L4_ECM_Dsp_Lumen_Update").addAgentFunction("ECM", "ecm_Dsp_lumen_update")
        layer("L5_Diffusion_Prepare").addAgentFunction("ECM", "multiscale_ecm_diffusion_prepare")
        if self.cells:
            layer("L5_Exchange_Rates").addAgentFunction("CELL", "multiscale_cell_exchange")
            layer("L5_Check_Rates").addHostFunction(self.exchange_check)
        for index, clock in enumerate(self.clocks):
            if clock.debug:
                layer(f"L5_Diffusion_Debug_Start_{index}").addHostFunction(clock.debug[0])
            layer(f"L5_Diffusion_Group_{index}").addSubModel(clock.binding)
            if clock.debug:
                layer(f"L5_Diffusion_Debug_End_{index}").addHostFunction(clock.debug[1])
        layer("L5_Diffusion_Commit").addAgentFunction("ECM", "multiscale_ecm_diffusion_commit")
        if self.cells:
            layer("L5_Exchange_Account").addAgentFunction("CELL", "multiscale_cell_account")
            layer("L5_Check_Account").addHostFunction(self.exchange_check)

    def statistics(self):
        """Return cumulative planned and executed substeps and stop counts per group."""
        results = []
        for clock in self.clocks:
            group, run = clock.group, clock.condition
            planned = run.calls * group.substeps
            results.append(dict(species=list(group.species), planned=planned, executed=run.executed,
                                early_exits=run.early_exits, roundoff_stops=run.roundoff_stops))
            if group.early_exit:
                print(f"[DIFFUSION] species={list(group.species)} executed={run.executed}/{planned} "
                      f"early_exits={run.early_exits}/{run.calls} roundoff_stops={run.roundoff_stops}")
        return results
