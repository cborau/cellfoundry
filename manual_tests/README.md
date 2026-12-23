# Manual validation

Run these commands from the repository root with Python assertions enabled.

| Command | What it checks |
|---|---|
| `python manual_tests/validate_multiscale_diffusion.py` | CPU checks for species clocks, diffusion and decay against NumPy and analytical solutions. |
| `python manual_tests/validate_multiscale_diffusion.py --gpu` | GPU transport on small grids, including grid contraction, boundary conditions and spatially varying diffusivity. |
| `python manual_tests/validate_diffusion_exchange.py` | Cellular uptake and secretion, finite intracellular stocks, mass balance and early exit. |
| `python manual_tests/validate_cell_anchors.py` | Cell division, nucleus mechanics and VTK output with focal adhesions enabled and disabled. |
| `python manual_tests/validate_cell_markers.py` | Marker lifetime, owner feedback, ECM exposure and exported results. |
| `python manual_tests/validate_variant_populations.py` | Population initialization, concurrent births, unique IDs and capacity limits. |
| `python manual_tests/validate_optimizer_instability.py` | Optuna prunes unstable trials and completes the next valid trial. |

Only the first command runs entirely on the CPU. The others require a CUDA device and pyflamegpu. The anchor, marker and optimizer checks also use Optuna. They write test models and results under `tmp/` by default. Use a separate output directory for each check, for example `python manual_tests/validate_cell_markers.py --output tmp/markers`.

The [diffusion tutorial](../docs/auto/wiki/Tutorial-Multiscale-Diffusion.md) describes the numerical references and ParaView exports. For timing comparisons across cell counts, use the [cell exchange benchmark](../tools/benchmark_cell_exchange.py).
