# Tutorial: Multiscale Diffusion

Set `INCLUDE_DIFFUSION` to `true` to advance extracellular concentrations. CellFoundry computes a stable timestep for each species from the grid and diffusivity. Cells contribute production and consumption rates once per `TIME_STEP`. Each diffusion substep applies those rates to the current field.

In this tutorial you will:

1. Run a three-species example and view it in ParaView.
2. Choose a diffusion timestep for each species.
3. Add a stationary cell that consumes and secretes species.
4. Enable diagnostic output and optionally add vascular sources.
5. Compare saved concentrations with numerical reference solutions.

An **ECM agent** is a diffusion node. Mechanical links let this grid move with the domain. **FNODE agents** represent the fibre network that interacts mechanically with cells. A **substep** is one diffusion update. A **submodel** advances a group of species before control returns to the main model. Species indices start at zero.

For a short run on the checked-in grid, start with [shared voxel exchange](#shared-voxel-exchange). The small validation grids in section 8 also run without editing the model.

## 1. Before you start

Follow [Tutorial: First Steps](Tutorial-First-Steps) to set up an environment with CUDA-enabled `pyflamegpu`. Run commands from the repository root, where `model.py` is located. These command examples use PowerShell.

Check your active Python environment:

```powershell
python -c "import pyflamegpu; print('pyflamegpu OK')"
```

You will need ParaView to inspect the exported fields. The numerical comparison tools use NumPy, Matplotlib and SciPy.

### Choose a grid

The examples below use these structural settings in `model.py`:

```python
N = 11
N_SPECIES = 3
N_CELL_TYPES = 3
BOUNDARY_COORDS = [50.0, -50.0, 50.0, -50.0, 50.0, -50.0]
```

This gives a 100 × 100 × 100 µm domain containing 11 × 11 × 11 ECM agents, with 10 µm spacing. There is an ECM agent at the origin.

Grid dimensions and species counts affect array sizes in Python and C++. Set structural values in `model.py` before running an example. Grid counts are calculated before JSON overrides are applied; changing `N` only in a JSON file does not rebuild those counts. JSON overrides also do not resize C++ declarations.

After changing the grid, check the corresponding constants:

```powershell
python check_hard_coded_values.py --no-recursive --scan-root . --fail-on-mismatch
```

The checker reads literal settings in `model.py`. The command above checks the core files without changing them. Add `--scan-root variants/radial_glia` for a radial-glia run, for example. Keeping the scan nonrecursive avoids including small grids from test fixtures or previous benchmarks. The model checks the core and selected variant automatically at startup. JSON override runs and optimizer trials stop on mismatches. Use `--fix` in place of `--fail-on-mismatch` to update the selected C++ literals after reviewing the report.

If you change `N_SPECIES` or `N_CELL_TYPES`, follow [Tutorial: Useful Tools](Tutorial-Useful-Tools) to resize the related arrays as well.

## 2. Run your first diffusion example

Run the supplied example without cells or a fibre network:

```powershell
python model.py --overrides configs/multiscale_diffusion.json --result-dir result_files/multiscale_demo
```

`--overrides` loads a JSON file of parameter values. `--result-dir` chooses the output folder. See [Tutorial: Parameter Overriding](Tutorial-Parameter-Overriding) for the general configuration workflow.

This example runs **20 main steps of 2 seconds**, for 40 seconds of simulated time, and saves a VTK file after every main step.

| Species | Initial concentration | Boundary conditions | Expected behavior |
|---|---:|---|---|
| 0 | 0 | 1 at +X, 0 at −X; no flux through the other faces | Spreads inward from +X while undergoing degradation |
| 1 | 0 | 0 at +X, 1 at −X; no flux through the other faces | Spreads inward from −X |
| 2 | 1 | No flux through all faces | Remains spatially uniform and decays; its diffusivity is zero |

At startup, the model prints the timestep plan. The first run after enabling a feature can pause while GPU functions compile. Initialization and main-step output follow compilation; subsequent runs can reuse cached kernels.

### View the result in ParaView

1. Open the `ecm_data_t*.vtk` file series in `result_files/multiscale_demo` and click **Apply**.
2. Apply **Threshold** to retain points with `is_corner = 0`, removing the boundary-corner markers from the displayed field.
3. Color by `concentration_species_0`, `concentration_species_1` or `concentration_species_2`.
4. Use a **Slice** through the center, or **Plot Over Line** along X, to inspect the concentration profile.
5. Play the time series. Keep the color range fixed across frames so color changes represent concentration changes.

The filename suffix is the main-step number: `ecm_data_t00001.vtk` is the field after step 1, at 2 seconds in this example. Main-model files contain completed main steps, rather than every diffusion substep. ParaView's automatically assigned series times may be frame indices; multiply the main-step number by `TIME_STEP` to obtain seconds.

## 3. Understand the species clocks

The first example uses:

```json
{
  "INCLUDE_DIFFUSION": true,
  "TIME_STEP": 2.0,
  "TIME_STEP_DIFFUSION": [0.05, 0.3, 2.0],
  "DIFFUSION_COEFF_MULTI": [100.0, 5.0, 0.0],
  "ECM_DEGRADATION_RATE_MULTI": [0.01, 0.0, 0.2],
  "DIFFUSION_MIN_SPACING": null,
  "DIFFUSION_CFL_SAFETY": 0.9,
  "DIFFUSION_MAX_SUBSTEPS": 1000000
}
```

Leave `TIME_STEP_DIFFUSION` at `null` to use the stability bound alone. To resolve faster processes such as local uptake, supply a list with one maximum timestep in seconds per species. The solver rounds the substep count up to fit an integer number of steps into the main interval.

On the 10 µm grid, the plan is:

| Species | Requested maximum | Substeps per main step | Effective timestep |
|---|---:|---:|---:|
| 0 | 0.05 s | 40 | 0.05 s |
| 1 | 0.3 s | 7 | 2/7 ≈ 0.285714 s |
| 2 | 2 s | 1 | 2 s |

Seven steps of 0.3 seconds would exceed the 2-second interval. Seven steps of `2/7` seconds cover it exactly.

Species with the same substep count and stopping policy share one submodel, including groups that need only one step. The planner sets each group's budget and substep duration at startup. By default, groups with more than 100 substeps check for [early exit](#early-exit-and-cell-accounting) every 100 substeps.

Movement, intracellular reactions and vascular updates occur once per main step. Every substep includes extracellular production and uptake when cells are present.

### Parameter reference

| Parameter | Meaning |
|---|---|
| `INCLUDE_DIFFUSION` | Enables species transport. |
| `TIME_STEP` | Main interval in seconds; choose it to resolve metabolism, movement and other main-model processes. |
| `TIME_STEP_DIFFUSION` | Optional per-species maximum timesteps. Each must lie in `(0, TIME_STEP]`. The default `null` (`None` in Python) uses the CFL bound alone. |
| `DIFFUSION_COEFF_MULTI` | Nonnegative species diffusivities in µm²/s. |
| `ECM_DEGRADATION_RATE_MULTI` | Nonnegative first-order degradation rates in s⁻¹; zero disables degradation. |
| `HETEROGENEOUS_DIFFUSION` | Uses the local ECM agent values `D_sp` for spatially varying diffusivity. |
| `DIFFUSION_MIN_SPACING` | Three positive lower bounds on neighbor spacing in µm, or `null` to estimate them from the domain and prescribed boundary movement. |
| `DIFFUSION_CFL_SAFETY` | Safety factor for the explicit diffusion stability limit; strictly between 0 and 1. |
| `DIFFUSION_MAX_SUBSTEPS` | Maximum allowed substeps per group; planning fails if this is exceeded. |
| `DIFFUSION_EARLY_EXIT` | In JSON, `null` allows checks for every species with more substeps than the check interval. For three species, `[true, false, false]` allows only species 0 to stop early. Use `[false, false, false]` to run every planned substep. |
| `DIFFUSION_CHECK_INTERVAL` | Number of substeps between checks, default 100. A budget at or below this number incurs no checks. |
| `DIFFUSION_REL_TOL` | Relative tolerance on estimated remaining field drift, default `1e-5`. |
| `DIFFUSION_ABS_TOL` | Absolute tolerance in the concentration units of the fields, default `1e-8`. Choose it for the smallest relevant signal. |

A species with zero diffusivity can still undergo cellular exchange and degradation. Specify a small enough maximum timestep if you need to resolve the time course of uptake or secretion.

## 4. Set initial and boundary concentrations

`INIT_ECM_CONCENTRATION_VALS` specifies the initial concentration of every species throughout the ECM. Boundary arrays have one row per species and six columns in this order:

```text
+X, −X, +Y, −Y, +Z, −Z
```

For example, this row supplies concentration 1 at +X and concentration 0 at −X:

```json
[1.0, 0.0, -1.0, -1.0, -1.0, -1.0]
```

- A nonnegative entry prescribes a concentration on that face. In particular, **0 fixes the concentration to zero**.
- **−1 leaves the concentration unprescribed**. Missing grid neighbors then give zero flux through that face.
- `BOUNDARY_CONC_FIXED_MULTI` applies throughout the simulation.
- `BOUNDARY_CONC_INIT_MULTI` applies during the first main interval and is then released. Set all its entries to −1 if you only want the initial bulk field and fixed boundaries.
- At the intersection of prescribed faces, the greatest applicable concentration is used.

Boundary values are enforced throughout diffusion subcycling. They take precedence over a vascular concentration floor at the same ECM point.

## 5. Observe metabolism around one stationary cell

Create a copy of the first example:

```powershell
Copy-Item configs/multiscale_diffusion.json configs/multiscale_cell.json
```

In the copy, update or add the following entries, keeping the other settings from the first example:

```json
{
  "STEPS": 50,
  "TIME_STEP": 2.0,
  "TIME_STEP_DIFFUSION": [0.1, 0.5, 2.0],
  "DIFFUSION_COEFF_MULTI": [20.0, 10.0, 1.0],
  "ECM_DEGRADATION_RATE_MULTI": [0.0, 0.0, 0.0],
  "INIT_ECM_CONCENTRATION_VALS": [1.0, 0.0, 0.0],
  "INIT_ECM_SAT_CONCENTRATION_VALS": [1.0, 1.0, 1.0],
  "BOUNDARY_CONC_INIT_MULTI": [
    [-1, -1, -1, -1, -1, -1],
    [-1, -1, -1, -1, -1, -1],
    [-1, -1, -1, -1, -1, -1]
  ],
  "BOUNDARY_CONC_FIXED_MULTI": [
    [1, 1, 1, 1, 1, 1],
    [0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0]
  ],
  "INCLUDE_CELLS": true,
  "N_CELLS": 1,
  "CELL_RADIUS": [5.0, 5.0, 5.0],
  "CELL_SPEED_REF": [0.0, 0.0, 0.0],
  "BROWNIAN_MOTION_STRENGTH_FACTOR": [0.0, 0.0, 0.0],
  "ROTATIONAL_DIFFUSION_RATE": [0.0, 0.0, 0.0],
  "INCLUDE_CHEMOTAXIS": false,
  "INCLUDE_CHEMOKINESIS": false,
  "INCLUDE_DUROTAXIS": false,
  "INCLUDE_CELL_CELL_INTERACTION": false,
  "INIT_CELL_CONCENTRATION_VALS": [0.0, 0.0, 0.0],
  "INIT_CELL_CONSUMPTION_RATES": [2.0, 0.0, 0.0],
  "INIT_CELL_PRODUCTION_RATES": [0.0, 1.0, 0.1],
  "INIT_CELL_REACTION_RATES": [0.1, 0.0, 0.0],
  "DE_NOVO_PRODUCTION": [0, 1, 1],
  "CELL_CONSUMPTION_MULTIPLIER": [1.0, 1.0, 1.0],
  "CELL_PRODUCTION_MULTIPLIER": [1.0, 1.0, 1.0],
  "CELL_REACTION_MULTIPLIER": [1.0, 1.0, 1.0],
  "CELL_INIT_CONCENTRATION_MULTIPLIER": [1.0, 1.0, 1.0],
  "DEBUG_PRINTING": true,
  "DEBUG_PRINT_INTERVAL": 1
}
```

These entries belong inside the copied JSON object; do not append a second object. Inherited settings keep vascularization, cell division, fibre interactions and lumen disabled, and save every main step.

With `N_CELLS = 1`, the model initializes the cell at `(0, 0, 0)`. Zero motility and disabled mechanical interactions keep it there. The cell consumes species 0 and secretes species 1 and 2. `DE_NOVO_PRODUCTION = [0, 1, 1]` allows secretion of species 1 and 2 without drawing down their intracellular reservoirs. `INIT_ECM_SAT_CONCENTRATION_VALS` supplies the secretion target concentrations.

Run the 100-second example:

```powershell
python model.py --overrides configs/multiscale_cell.json --result-dir result_files/multiscale_cell
```

Species 0 uses 20 substeps of 0.1 seconds, species 1 uses 4 substeps of 0.5 seconds, and species 2 advances once per main step.

Inspect a ParaView slice at Z = 0. Expect a nutrient dip near the cell, a spreading species-1 signal, and a more localized species-2 signal. Useful fixed color ranges are `[0.75, 1]`, `[0, 0.3]` and `[0, 0.5]`, respectively. Open `cells_t*.vtk` to check the cell position. Cell files include anchor markers; `radius > 1` selects the cell body for this example.

For automatically generated `no_anchor_cells_t*.vtk` files, set both `SAVE_PICKLE` and `SAVE_NO_ANCHOR_CELL_FILES` to `true`, keeping `SAVE_DATA_TO_FILE` enabled.

### Plot concentration traces and profiles

For a quick check without ParaView, plot the ECM at the center and 20 µm along X:

```powershell
python postprocessing/plot_diffusion_results.py --results-dir result_files/multiscale_cell --config configs/multiscale_cell.json --datasets ecm --probe 0 0 0 --probe 20 0 0 --plots traces summary profiles --show
```

The script discovers all species and saves figures and CSVs in `result_files/multiscale_cell/diffusion_plots/`. Traces sample the nearest grid point at each saved step. Summary plots show the population mean with the minimum-to-maximum range shaded. Profiles compare the first and last saved steps along the nearest X grid line; both probes here select the same Y/Z line, so it is plotted once.

To compare intracellular and extracellular concentrations, use `--datasets ecm cells --subplot-mode by_dataset`. Vascular data is available with `--datasets vascular` for runs that save it. The plotter excludes cell anchors and ECM corner markers automatically. Use `--species 0 1` to narrow the selection, and `--help` for tracking and step-selection options.

For 2D concentration maps at selected times:

```powershell
python postprocessing/plot_diffusion_results.py --results-dir result_files/multiscale_cell --plots maps --planes z=0 --steps 1 10 25 50 --time-step 2 --show
```

Each species gets its own figure, with planes in rows and time in columns. Omit `--planes` for X=0, Y=0 and Z=0; omit `--steps` for all saved times, or use `--every 5` to read every fifth saved file. Select specific species with `--species 0 2`. Maps display one pixel per ECM agent by default; add `--smooth` for bilinear display interpolation. Color scales remain fixed across time. Long runs are paginated with six time columns per page; `--map-columns` sets that limit.

### Read the debug output

With `DEBUG_PRINTING = true` and `DEBUG_PRINT_INTERVAL = 1`, the model reports every submodel call:

```text
[DIFFUSION] main step 1 | t=0..2 s | submodel 0 START | species=[0] | 20 x 0.1 s
...
[DIFFUSION] main step 1 | t=0..2 s | submodel 0 END | species=[0] | 20 x 0.1 s
```

Accompanying lines show `C_sp` at the center ECM point and its +X neighbor. START follows concentration preparation. END follows that group's updates and shows executed/planned counts when early exit is enabled. The CELL sample at START precedes intracellular accounting.

Set `DEBUG_PRINT_INTERVAL` to 5 to report step 1 and every fifth main step. Set it to 0 to disable the submodel probes, or set `DEBUG_PRINTING` to `false` to disable them along with verbose GPU startup/progress messages. Probes copy agent data to the host, so reduce logging for performance measurements.

### Shared voxel exchange

Run the short example directly on the checked-in grid. It uses three 10-second main steps, a stationary cell, a supplied nutrient, a signal produced de novo and a marker secreted from a finite pool. All numbers are illustrative.

```powershell
python model.py --overrides configs/multiscale_diffusion_exchange.json --result-dir result_files/exchange
```

This example allows early exit for species 0 and integrates the full transient for species 1 and 2. To isolate the effect of early exit, set `DIFFUSION_EARLY_EXIT` to `[false, false, false]` in a copy and run it in a different result directory. Compare both ECM and CELL concentrations after each main step.

Consider a unit voxel containing one unit of substrate and two unit-volume cells with uptake rates of 1.5 per second. Over one second, separate backward Euler proposals each request 0.6 units from the same initial stock. Atomic additions preserve both requests and would leave −0.2. The joint update leaves 0.25 and credits 0.375 to each cell.

Once per main step, each live cell computes two coefficients per species and identifies its nearest ECM node. Let `V` be the cell volume, `V0` the reference voxel volume, `S` the local saturation concentration, `p` the effective production rate, `u` the consumption rate and `T` the main interval.

```text
a = V p S                     b = V (p + u)
A = sum(a) / V0               B = sum(b) / V0     (untracked cells)
C* = (C + h diffusion_rate) exp(-h decay_rate)
C_aggregate = (C* + h A) / (1 + h B)
```

Here `h` is the planned substep duration. Apply a vascular floor, then any prescribed boundary value. A fixed supply can replenish several voxel inventories during a main interval. Include the supply when checking mass. In a closed system with no decay, reaction or de novo production, compare `sum(V0 C) + sum(M_sp)` before and after the step.

### Choosing how to handle finite pools

`CELL_EXCHANGE_CORRECTION = True` keeps each cell's production and consumption rates. At nonnegative extracellular concentration the maximum net release is `a` amount units per second. A finite pool with `M_start >= T a` is therefore safe to aggregate for the entire main interval. The same sums cover uptake-only cells and de novo producers. With no other cells at this node, use `C_aggregate` directly.

**Local correction.** A finite pool with `M_start < T a` goes into its voxel's list. The ECM agent solves for one common concentration at every substep. Each tracked cell contributes a signed amount `q`. Negative values mean uptake.

```text
q_i = min(M_i, h (a_i − b_i C_next))
V0 (C_next − C*) = h V0 (A − B C_next) + sum(q_i)
M_i_next = M_i − q_i
```

With a single candidate the node can evaluate the free and stock-limited balances directly. With several, start with all rates unrestricted. If a cell would release more than it has, replace its entire net contribution by its available amount. Solve again using the same `C*`. The concentration can only decrease, so each pass fixes at least one additional transfer until all satisfy their bounds. Only this node repeats the exchange calculation. The neighbor stencil runs once per substep.

For example, consider two cells with unit volumes, both rates 1/s, saturation 1, initial amounts 0.05 and 0.09, and a unit voxel initially at 0.3. Over 1 s the free solution is 0.46, asking each cell for 0.08. Fixing the first at 0.05 gives 0.45, so the second would now release 0.10. Fixing it at 0.09 gives the final 0.44. The voxel gains 0.14 and both pools reach zero.

Stocks change only after a solution is accepted. Uptake is available for secretion in the very next substep. A vascular floor and then a prescribed concentration constrain every trial. When all tracked cells at a node produce a single species and their pools are empty, they exchange nothing while the imposed or computed concentration stays below all their `a/b` thresholds. The solver checks that condition each substep, including after diffusion brings in material.

**Aggregate approximation.** `CELL_EXCHANGE_CORRECTION = False` omits tracking. For a finite pool with positive saturation the model sets `p = min(k_production, M_start / (V S T))` for the whole interval. This protects the pool even at zero extracellular concentration. It can reduce net secretion or reverse its direction. Reducing the diffusion timestep alone leaves this cap unchanged.

For one cell with unit volumes, both rates 1/s, saturation 1, initial voxel concentration 0.3, amount 0.2 and one 1 s substep, enabling correction gives `C_next = 1.3 / 3 = 0.43333`. The cell releases 0.13333. Disabling correction gives `p = 0.2`, `C_next = 0.5 / 2.2 = 0.22727` and uptake of 0.07273. Both calculations conserve total amount. Compare the field and the cell pools as well as total mass when choosing the setting.

**Accounting.** After transport, each untracked cell receives `T (b C_mean − a)` units. For de novo production, only a positive net uptake increases the pool. Tracked cells read their own remaining amounts and account separately for any time skipped on early exit. Customize the intracellular reactions in `multiscale_cell_account.cpp`. They run once per main step before division in the default schedule. Dead cells contribute no rates.

### Early exit and cell accounting

The planned count `N` determines when convergence checks are worthwhile. A high count alone says nothing about equilibration. At each checkpoint `j < N`, every node of every active species in the group must satisfy the following test for a tolerance-based stop.

```text
drift = max(|C_next − C|, |discrete increment|)
(N − j) drift ≤ ABS_TOL + REL_TOL |C|
transfer = h |A − B C_next|
if transfer > 0, also require drift ≤ REL_TOL transfer
```

The discrete increment evaluates the same constrained step before rounding the new field, including diffusion, exponential decay, production and consumption. This guards against misleadingly small individual changes when `h` is tiny.

The second check tests the local balance of supply and demand. In a closed voxel with uptake alone, even a small change in concentration accounts for all the uptake. Holding the field fixed while continuing to credit the cell would create mass. A prescribed supply can instead keep the concentration constant as the cell consumes material. The two checks distinguish those cases. They give no general error guarantee for cell amounts or downstream decisions. Repeat representative runs with early exit disabled.

A field can repeat while a finite pool is running out. At a checkpoint the solver checks each tracked pool against the net release needed over the remaining time at the held concentration. Impending depletion vetoes both tolerance and roundoff stops. An already empty pool with no net uptake can remain empty. For a valid exit, `EXCHANGE_TAIL` records the remaining seconds separately for each species.

If the entire float32 field repeats exactly and the exchange law remains valid, the solver can hold the field. When the analytical increment still exceeds tolerance, the solver counts that exit separately in `roundoff_stops`. A repeat can indicate limited precision. It does not establish physical equilibrium. A changing group that fails the check continues at the original timestep, up to `N`. The CFL check still runs at every executed substep. The next main step starts a fresh solve with updated cells, geometry and sources.

For an exit after `j` substeps, hold the last field over the remaining duration. Use the same rule for cell accounting.

```text
C_mean = (C_1 + ... + C_j + (N − j) C_j) / N
offset_1 = 0
offset_j = offset_(j−1) + ((j−1)/N) (C_(j−1) − C_j)
C_mean = C_j + offset_j
```

The offset accumulates only at voxels with a concentration-dependent flux. It avoids keeping a concentration history or subtracting the initial concentration from a nearly depleted voxel. The final commit restores `C_SP_MACRO` before cells read the field. This quasi-steady approximation holds the latest field constant for the remainder of the main interval. It uses the same transient update throughout and performs no independent elliptic solve.

**Memory use**

CELL exchange temporarily reuses `C_SP_MACRO` for `A`. Two additional float32 arrays hold `B` and the offset. Together these require `8 × N_SPECIES × ECM_POPULATION_SIZE` bytes, about 1.40 MiB for 61,206 nodes and three species. Each CELL stores two floats per species, an index and an error flag. Runs without cells skip the exchange buffers. Each group eligible for early exit uses two one-byte flags per node. These counts exclude framework allocations and alignment.

When correction has positive capacity, each voxel has one 4-byte head and each cell has one 4-byte index. Each clock uses a one-byte species tag and a four-byte threshold per voxel. One shared slot stores a 4-byte link, a 4-byte species index, two 4-byte rates and an 8-byte amount. Cell size alone cannot determine occupancy. Several centers can map to one grid node, and a single large cell can still overdraw its own pool.

`CELL_EXCHANGE_CAPACITY = None` reserves `MAX_EXPECTED_N_CELLS` slots per finite species with a positive initial production rate. For one million expected cells and one such species, the records require about 22.9 MiB. `CELL_EXCHANGE_CAPACITY = 100000` reserves about 2.29 MiB for up to 100,000 simultaneous cell-species pairs across the grid. This setting also covers variants that enable production dynamically. An overflow rejects the run before transport. A candidate-free configuration with zero capacity allocates no list.

To compare both settings on matched, fixed-step simulations, run `python tools/benchmark_cell_exchange.py --output result_files/exchange.json`. The benchmark varies cell count and the fraction of cells starting with low stores. It uses a closed 50 × 40 × 25 grid, four 1 s main steps and eight substeps per step. The JSON includes timings, mass drift and errors against a float64 reference. Run `python manual_tests/validate_diffusion_exchange.py` for smaller checks of finite stocks, early exit and external supply.

Single-run output reports executed and planned substeps, early exits and the subset of roundoff stops for eligible groups. Saved model configurations include `DIFFUSION_STATISTICS` for every group. Ensemble runs do not report per-run counters.

## 6. Add vascular sources

Vascularization requires a network file whose coordinates fit the simulation domain. Generate one for the 100 µm cube:

```powershell
python tools/generate_vascular_network.py --bounds 50 -50 50 -50 50 -50 --diameter 1 --density 0.002 --resolution 4 --branching-probability 0.08 --nucleation-faces 1 1 1 1 1 1 --seed 1 --output vascular_network_demo.pickle
```

In a copy of the stationary-cell configuration, set:

```json
{
  "INCLUDE_VASCULARIZATION": true,
  "VASC_NETWORK_FILE": "vascular_network_demo.pickle",
  "INIT_VASCULARIZATION_CONCENTRATION_VALS": [1.0, 0.0, 0.0],
  "INCLUDE_VASCULAR_CELL_RECRUITMENT": false
}
```

Save it as `configs/multiscale_vascular.json` and run:

```powershell
python model.py --overrides configs/multiscale_vascular.json --result-dir result_files/multiscale_vascular
```

The network supplies nutrient without supplying the two secreted signals. Nearby ECM points receive a minimum concentration, called a **vascular floor**, within `MAX_SEARCH_RADIUS_VASCULARIZATION`. Diffusion reapplies that floor during each substep. Vascular state and source locations update once per main step; vascular agents do not run inside the diffusion submodels.

Open `vasc_data_t*.vtk` alongside the ECM series to locate the sources. Supplying high vascular concentrations for every species can obscure the cell's secretion pattern, so choose source values according to the experiment. Enabling vascularization can require an initial GPU compilation pass.

## 7. Choose stable timesteps and spacing bounds

For explicit diffusion, smaller spacing and larger diffusivity require smaller timesteps. For species `s`, the planner uses:

```text
stability_limit[s] = safety / (2 * D_max[s] * sum(1 / h_min[axis]^2))
substeps[s] = ceil(TIME_STEP / min(requested_dt[s], stability_limit[s]))
effective_dt[s] = TIME_STEP / substeps[s]
```

`D_max` is an upper bound on diffusivity and `h_min` contains the minimum expected spacing along each axis. If no maximum timestep is requested, `requested_dt[s]` equals `TIME_STEP`. Zero diffusivity removes the diffusion stability restriction. The bound also includes `LUMEN_DIFFUSION_COEFF_MULTI` when a lumen is enabled.

### Static and moving domains

With `DIFFUSION_MIN_SPACING = null`, the planner estimates spacing from domain dimensions, main-step duration and prescribed normal boundary speeds. For each axis:

```text
duration = STEPS * TIME_STEP
final_width = initial_width + (positive_face_speed - negative_face_speed) * duration
minimum_spacing = min(initial_width, final_width) / (nodes_on_axis - 1)
```

A static domain uses its initial spacing. Uniform compression uses the smaller expected spacing at the end of the run. Predicted boundary crossing is rejected.

For local deformation that could bring neighbors closer together, supply a conservative bound:

```json
{
  "DIFFUSION_MIN_SPACING": [5.0, 5.0, 5.0]
}
```

Entries must be positive and cannot exceed the initial spacing. In the first diffusion example, reducing the bound from 10 to 5 µm changes the planned counts from `[40, 7, 1]` to `[54, 7, 1]`.

The movement-based estimate assumes uniform compression. Local mechanics can violate that assumption, so the solver checks actual exchange rates during updates. If a fixed timestep becomes unsafe, the run stops with a diagnostic. Investigate the deformation and restart with a suitable spacing bound or timestep; the solver does not adjust its clock during a run.

Stability alone does not establish accuracy. Compare results at smaller diffusion timesteps. If cell behaviour changes rapidly, also reduce `TIME_STEP` because the solver freezes cell rates and positions throughout each main interval.

## 8. Run numerical validation

The exchange validator runs the GPU kernels on small grids. It checks shared uptake with 2 and 128 cells, depletion, heterogeneous diffusion, secretion, cell reactions, replenishment by fixed faces and vessel floors, early exit and invalid inputs. It also checks a closed voxel with deliberately loose field tolerance. With `--benchmark`, it compares two 600-second intervals against full subcycling and a separate float64 calculation. Three paired runs alternate execution order. Timings include in-step validation and exclude kernel compilation and initial population construction.

```powershell
python manual_tests/validate_diffusion_exchange.py --benchmark --output result_files/exchange_checks.json
```

In the benchmark, an 11 × 5 × 5 grid with 20 µm spacing starts at 0.2 with both X faces held at 1. A central 8 µm radius cell consumes at 1 s⁻¹. A diffusivity of 1,700 µm²/s gives 17,000 planned substeps per interval. This is a numerical test. Use your own geometry, rates, decision thresholds and output schedule when evaluating speed and accuracy for an assay.

Start with CPU clock and model-wiring checks:

```powershell
python -m unittest manual_tests.test_multiscale_diffusion manual_tests.test_model_initialization_and_layers
python manual_tests/validate_multiscale_diffusion.py
```

Without `--gpu`, the validation script runs NumPy reference and clock checks. To exercise the GPU kernels and export their small test grids:

```powershell
python manual_tests/validate_multiscale_diffusion.py --gpu --save-data-to-file --results-dir result_files/multiscale_validation --output result_files/multiscale_validation/report.json
```

Successful execution finishes with a JSON report. Failed numerical checks raise an error. The isolated grids use production diffusion functions with array dimensions adapted in memory; they do not resize the repository's C++ files.

| Case directory | What it checks |
|---|---|
| `three_species_cosine` | Independent species clocks and a known smooth diffusion/decay solution |
| `heterogeneous_no_flux` | Conservation with spatially varying diffusivity and an impermeable sheet |
| `fnode_crowding` | Fibre-node messages reduce local diffusivity and affect transport |
| `dirichlet_linear` | A fixed linear concentration profile stays stationary |
| `fixed_clock_contracted_grid` | A contracted grid remains stable with a prescribed source pulse once per main step |
| `automatic_single_step` | A CFL-only clock with one substep agrees with independent double-precision updates over 12 main steps |
| `small_main_step` | Fast-species agreement when the same diffusion updates run on a smaller main clock |
| `vascular_floor` | A supplied central concentration is maintained during diffusion and degradation |
| `initial_boundary_release` | Initial boundary concentrations are released after the first main interval |
| `temporal_dt_*`, `spatial_nodes_*` | Error decreases as timestep or grid spacing is refined |

Each exported case contains `diffusion.pvd`, `parameters.json` and `ecm_data_t*.vti`. The VTI series includes the initial field at step 0. Cosine and heterogeneous cases also include `comparison.vti` with reference fields and signed errors.

Open `diffusion.pvd` in ParaView for physical time in seconds. Numerical-test files use names `C_sp_0`, `C_sp_1`, etc., and `D_sp_0`, etc. Reference/error fields use names such as `reference_C_sp_0` and `error_C_sp_0`.

### Generate comparison plots

The plotting tool compares the planar example with an analytical solution, and numerical cases with analytical or matrix-exponential references. Create all required inputs in one directory tree:

```powershell
python model.py --overrides configs/multiscale_diffusion.json --result-dir result_files/multiscale_diffusion_review/full_model/diffusion
Copy-Item configs/multiscale_diffusion.json result_files/multiscale_diffusion_review/full_model/diffusion/parameters.json
python manual_tests/validate_multiscale_diffusion.py --gpu --save-data-to-file --results-dir result_files/multiscale_diffusion_review/numerical --output result_files/multiscale_diffusion_review/report.json
python tools/plot_multiscale_diffusion_validation.py --results-dir result_files/multiscale_diffusion_review
```

Use a fresh result directory when changing the case or its number of steps, so old frames are not mixed into the comparison. The copied `parameters.json` must describe the planar run being plotted. Its analytical reference assumes the unmodified `configs/multiscale_diffusion.json` concentration settings: uniform initial fields, fixed opposing X faces, and no cell or vascular sources.

The `plots/` folder contains PNG/PDF comparisons, signed-error plots, sampled-value CSVs and `comparison_report.json`. Full-model probes are selected near the +X face, domain center and an interior point; their actual coordinates are recorded in the report. Plot titles use domain dimensions read from the VTK output.

Interpret comparisons according to their reference:

- **Continuum analytical solution:** differences include spatial and temporal discretization error.
- **Matrix exponential:** integrates the same spatial diffusion graph in time, allowing you to inspect temporal error on that grid.
- **Exact discrete update:** checks agreement with the expected numerical algorithm.

For the smooth validation cases, halving the timestep approximately halves temporal error. Halving grid spacing while reducing the timestep proportionally to spacing squared approximately quarters spatial error. Read your run's report for measured values; these checks do not determine the accuracy of an arbitrary biological configuration.

## 9. How the solver fits into the model

This section is useful when reading the code or adding diffusion to a custom variant. For variant setup, see [Tutorial: Model Variants](Tutorial-Model-Variants).

Within each main step, the model updates diffusivity and boundary values, collects rates from live cells, advances the groups, restores the concentration buffer and credits each cell. Geometry and source constraints remain fixed during each submodel call.

| Source file | Role |
|---|---|
| `multiscale_cell_exchange.cpp` | Adds each cell's production and loss coefficients to its nearest voxel atomically |
| `multiscale_cell_account.cpp` | Credits each cell from the integrated exposure and performs the parent-step reaction |
| `multiscale_ecm_diffusion_prepare.cpp` | Caches prescribed concentrations and applies boundary/source constraints before transport |
| `multiscale_ecm_diffusion_output.cpp` | Publishes the concentration and diffusivity snapshot used by the next substep |
| `multiscale_ecm_diffusion_step.cpp` | Advances selected species and checks the diffusion stability limit |
| `multiscale_ecm_diffusion_commit.cpp` | Copies final agent concentrations into the shared buffer used by other processes |
| `multiscale_ecm_velocity_output.cpp` | Publishes ECM velocity for vascular movement when moving boundaries and vascularization are enabled |

`helper_module.py` validates parameters and plans timesteps. `multiscale_diffusion.py` builds the submodels and schedules all diffusion and exchange layers. `model.py` and the variants place this operation within the main step. See [C++ Function Reference](Function-Reference) for kernel inputs and outputs.

Each update exchanges concentration with six axial grid neighbors. A connection uses the harmonic mean of the two local diffusivities and the squared distance between points. Missing neighbors contribute zero flux. The solver applies exponential degradation, optional implicit cellular exchange, vascular floors and prescribed boundary concentrations in that order.

The combined scheme is first order in time. It uses equal reference voxel volumes; it does not model dilution from changing voxel volumes or provide a general finite-volume treatment of a deformed mesh. Strong deformation needs additional spatial-model validation. Separate species clocks apply to independent diffusion/decay equations; intracellular reactions run through cell metabolism on the main clock.

For a custom schedule, call `ctx.add_multiscale_diffusion_layers()` once before movement when `ctx.config["INCLUDE_DIFFUSION"]` is true. Publish grid and local diffusivity inputs first. Keep other readers of the final field outside the helper. The default schedule performs division after accounting. The radial-glia schedule places division before exchange and differentiation after accounting.

## 10. Troubleshooting

| Symptom | What to check |
|---|---|
| A pause after the Python setup message | GPU compilation/cache loading happens before agent initialization. Enable `DEBUG_PRINTING` for startup and progress messages. |
| No diffusion submodel runs | Check `INCLUDE_DIFFUSION` and the custom layer schedule. Even a single update runs in the shared scheduler. |
| No submodel probe output | Set `DEBUG_PRINTING = true` and `DEBUG_PRINT_INTERVAL` to a positive integer. |
| Predicted boundaries cross | Check boundary speeds and total duration; every domain width must stay positive. |
| Fixed diffusion stability bound exceeded | Investigate compression or increased diffusivity, then restart with a smaller timestep or spacing bound. |
| Invalid distance, coefficient or concentration | Inspect coincident ECM points, negative diffusivities and non-finite inputs. |
| Array-size errors after changing the grid/species count | Update structural settings in `model.py`, resize relevant arrays and run the checker. |
| Unexpectedly many substeps | Inspect diffusivity, minimum spacing and requested timesteps; the most restrictive value controls the plan. |
| No visible cell secretion | Check production rates, nonzero saturation targets, and either an intracellular reservoir or `DE_NOVO_PRODUCTION`. |
| Cell effects disappear after enabling vessels | Check vascular concentrations and source coverage; vascular floors can dominate local concentrations. |
| No VTK files | Enable `SAVE_DATA_TO_FILE`, check the save interval and result folder. Numerical-test exports also require `--gpu --save-data-to-file`. |
| Anchor-free cell files are missing | Enable `SAVE_PICKLE` as well as `SAVE_DATA_TO_FILE` and `SAVE_NO_ANCHOR_CELL_FILES`. |
