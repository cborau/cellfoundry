/**
 * multiscale_cell_exchange
 *
 * Purpose:
 *   Add each live cell's production and consumption coefficients to its nearest ECM node.
 *
 * Inputs:
 *   - CELL position, radius, dead flag, M_sp and metabolic rates
 *   - MessageArray3D with grid_lin_id and C_sp_sat
 *   - TIME_STEP, ECM_VOXEL_VOLUME, ECM_AGENTS_PER_DIR, COORDS_BOUNDARIES and DE_NOVO_PRODUCTION
 *
 * Outputs:
 *   - Atomic sums in C_SP_MACRO (source) and EXCHANGE_LOSS (linear loss)
 *   - CELL exchange_voxel, exchange_source, exchange_loss and exchange_error
 *
 * Notes:
 *   The same coefficients serve both the field update and per-cell accounting.
 */
FLAMEGPU_AGENT_FUNCTION(multiscale_cell_exchange, flamegpu::MessageArray3D, flamegpu::MessageNone) {
  const uint8_t N_SPECIES = 3;
  const uint32_t ECM_POPULATION_SIZE = 61206;
  FLAMEGPU->setVariable<uint8_t>("exchange_error", 0);
  FLAMEGPU->setVariable<int>("exchange_voxel", -1);
  if (FLAMEGPU->getVariable<int>("dead") == 1) {
    return flamegpu::ALIVE;
  }

  const float radius = FLAMEGPU->getVariable<float>("radius");
  const float volume = (4.0f / 3.0f) * 3.1415926f * radius * radius * radius;
  const float voxel_volume = FLAMEGPU->environment.getProperty<float>("ECM_VOXEL_VOLUME");
  const float dt = FLAMEGPU->environment.getProperty<float>("TIME_STEP");
  if (!isfinite(volume) || volume <= 0.0f || !isfinite(voxel_volume) || voxel_volume <= 0.0f) {
    FLAMEGPU->setVariable<uint8_t>("exchange_error", 1);
    return flamegpu::ALIVE;
  }

  // Map the cell to the nearest grid index within the current boundaries.
  const float xyz[3] = {FLAMEGPU->getVariable<float>("x"), FLAMEGPU->getVariable<float>("y"),
                        FLAMEGPU->getVariable<float>("z")};
  unsigned int grid[3] = {};
  for (int axis = 0; axis < 3; axis++) {
    const unsigned int n = FLAMEGPU->environment.getProperty<unsigned int>("ECM_AGENTS_PER_DIR", axis);
    const float hi = FLAMEGPU->environment.getProperty<float>("COORDS_BOUNDARIES", 2 * axis);
    const float lo = FLAMEGPU->environment.getProperty<float>("COORDS_BOUNDARIES", 2 * axis + 1);
    if (!isfinite(xyz[axis]) || !isfinite(hi - lo) || hi <= lo || n == 0) {
      FLAMEGPU->setVariable<uint8_t>("exchange_error", 1);
      return flamegpu::ALIVE;
    }
    const float fraction = (xyz[axis] - lo) / (hi - lo);
    grid[axis] = (unsigned int)roundf(fminf(1.0f, fmaxf(0.0f, fraction)) * (n - 1));
  }
  const auto message = FLAMEGPU->message_in.at(grid[0], grid[1], grid[2]);
  const int voxel = message.getVariable<int>("grid_lin_id");
  if (voxel < 0 || voxel >= (int)ECM_POPULATION_SIZE) {
    FLAMEGPU->setVariable<uint8_t>("exchange_error", 1);
    return flamegpu::ALIVE;
  }
  FLAMEGPU->setVariable<int>("exchange_voxel", voxel);
  auto source = FLAMEGPU->environment.getMacroProperty<float, N_SPECIES, ECM_POPULATION_SIZE>("C_SP_MACRO");
  auto loss = FLAMEGPU->environment.getMacroProperty<float, N_SPECIES, ECM_POPULATION_SIZE>("EXCHANGE_LOSS");
  for (int i = 0; i < N_SPECIES; i++) {
    const float sat = message.getVariable<float, N_SPECIES>("C_sp_sat", i);
    const float amount = FLAMEGPU->getVariable<float, N_SPECIES>("M_sp", i);
    const float uptake = FLAMEGPU->getVariable<float, N_SPECIES>("k_consumption", i);
    float production = FLAMEGPU->getVariable<float, N_SPECIES>("k_production", i);
    const float reaction = FLAMEGPU->getVariable<float, N_SPECIES>("k_reaction", i);
    if (!isfinite(sat) || sat < 0.0f || !isfinite(amount) || amount < 0.0f ||
        !isfinite(uptake) || uptake < 0.0f || !isfinite(production) || production < 0.0f ||
        !isfinite(reaction) || reaction < 0.0f) {
      FLAMEGPU->setVariable<uint8_t>("exchange_error", 2);
      return flamegpu::ALIVE;
    }
    const unsigned int de_novo = FLAMEGPU->environment.getProperty<unsigned int>("DE_NOVO_PRODUCTION", i);
    // Bound secretion by the starting pool even if the voxel stays empty.
    // Only production is capped. With simultaneous uptake, a low pool can
    // shift the balance from net secretion to net uptake.
    if (!de_novo && sat > 0.0f && production > 0.0f) {
      production = fminf(production, amount / (volume * sat * dt));
    }
    // At extracellular concentration C, net secretion is a - b*C [amount/s].
    // Divide by voxel volume to obtain this cell's contribution to dC/dt.
    const float a = volume * production * sat;
    const float b = volume * (production + uptake);
    if (!isfinite(a / voxel_volume) || !isfinite(b / voxel_volume)) {
      FLAMEGPU->setVariable<uint8_t>("exchange_error", 2);
      return flamegpu::ALIVE;
    }
    FLAMEGPU->setVariable<float, N_SPECIES>("exchange_source", i, a);
    FLAMEGPU->setVariable<float, N_SPECIES>("exchange_loss", i, b);
    if (a > 0.0f) source[i][voxel].addAtomic(a / voxel_volume);
    if (b > 0.0f) loss[i][voxel].addAtomic(b / voxel_volume);
  }
  return flamegpu::ALIVE;
}
