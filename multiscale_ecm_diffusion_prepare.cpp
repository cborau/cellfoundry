/**
 * multiscale_ecm_diffusion_prepare
 *
 * Purpose:
 *   Restore imposed concentrations and prepare the upcoming diffusion substeps.
 *
 * Inputs:
 *   - Agent x, y, z, C_sp and diffusion_vascular_floor
 *   - COORDS_BOUNDARIES and ECM_BOUNDARY_INTERACTION_RADIUS
 *   - BOUNDARY_CONC_INIT_MULTI and BOUNDARY_CONC_FIXED_MULTI, six face values per species
 *
 * Outputs:
 *   - Agent diffusion_boundary: prescribed concentration, or -1 if unconstrained
 *   - Agent C_sp with vascular floors and prescribed boundary values applied
 *   - Zeroed exchange buffers when INCLUDE_CELLS is enabled
 *
 * Notes:
 *   Boundary geometry and sources remain fixed during a diffusion submodel.
 *   Cache them once per main timestep. At intersecting faces the maximum
 *   prescribed concentration wins.
 */
FLAMEGPU_AGENT_FUNCTION(multiscale_ecm_diffusion_prepare, flamegpu::MessageNone, flamegpu::MessageNone) {
  // Agent array variables
  const uint8_t N_SPECIES = 3; // WARNING: this variable must be hard coded to have the same value as the one defined in the main python function.
  const uint32_t ECM_POPULATION_SIZE = 61206;
  const float x = FLAMEGPU->getVariable<float>("x");
  const float y = FLAMEGPU->getVariable<float>("y");
  const float z = FLAMEGPU->getVariable<float>("z");
  const float radius = FLAMEGPU->environment.getProperty<float>("ECM_BOUNDARY_INTERACTION_RADIUS");
  const float positions[6] = {x, x, y, y, z, z};
  bool on_face[6] = {};
  for (int face = 0; face < 6; face++) {
    const float boundary = FLAMEGPU->environment.getProperty<float>("COORDS_BOUNDARIES", face);
    on_face[face] = fabsf(positions[face] - boundary) < radius;
  }

  // This kernel runs on the parent clock. Initial values expire after one interval.
  const bool initial = FLAMEGPU->getStepCounter() == 0;
  for (int i = 0; i < N_SPECIES; i++) {
    float prescribed = -1.0f;
    for (int face = 0; face < 6; face++) {
      if (!on_face[face]) continue;
      const int index = 6 * i + face;
      if (initial) {
        prescribed = fmaxf(prescribed, FLAMEGPU->environment.getProperty<float>("BOUNDARY_CONC_INIT_MULTI", index));
      }
      prescribed = fmaxf(prescribed, FLAMEGPU->environment.getProperty<float>("BOUNDARY_CONC_FIXED_MULTI", index));
    }
    FLAMEGPU->setVariable<float, N_SPECIES>("diffusion_boundary", i, prescribed);
    const float floor = FLAMEGPU->getVariable<float, N_SPECIES>("diffusion_vascular_floor", i);
    const float concentration = FLAMEGPU->getVariable<float, N_SPECIES>("C_sp", i);
    // A prescribed face takes precedence over a vessel at the same node.
    const float value = prescribed >= 0.0f ? prescribed : fmaxf(concentration, floor);
    FLAMEGPU->setVariable<float, N_SPECIES>("C_sp", i, value);
  }

  if (FLAMEGPU->environment.getProperty<unsigned int>("INCLUDE_CELLS")) {
    // One owner per voxel. Reset before, never during, the CELL scatter.
    const int voxel = FLAMEGPU->getVariable<int>("grid_lin_id");
#if CELL_EXCHANGE_CAPACITY > 0
    // Discard the previous lists. CELL agents overwrite only the slots they reserve.
    auto head = FLAMEGPU->environment.getMacroProperty<uint32_t, ECM_POPULATION_SIZE>("EXCHANGE_HEAD");
    head[voxel].exchange(0u);
    if (voxel == 0) FLAMEGPU->environment.getMacroProperty<uint32_t>("EXCHANGE_COUNT").exchange(0u);
#endif
    auto source = FLAMEGPU->environment.getMacroProperty<float, N_SPECIES, ECM_POPULATION_SIZE>("C_SP_MACRO");
    auto loss = FLAMEGPU->environment.getMacroProperty<float, N_SPECIES, ECM_POPULATION_SIZE>("C_SP_LOSS_MACRO");
    auto offset = FLAMEGPU->environment.getMacroProperty<float, N_SPECIES, ECM_POPULATION_SIZE>("EXCHANGE_OFFSET");
    for (int i = 0; i < N_SPECIES; i++) {
      source[i][voxel].exchange(0.0f);
      loss[i][voxel].exchange(0.0f);
      offset[i][voxel].exchange(0.0f);
    }
  }
  return flamegpu::ALIVE;
}
