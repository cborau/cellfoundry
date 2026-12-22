/**
 * multiscale_cell_account
 *
 * Purpose:
 *   Integrate net uptake using the voxel's mean end-of-substep concentration.
 *
 * Inputs:
 *   - Committed C_SP_MACRO and EXCHANGE_OFFSET from the diffusion substeps
 *   - CELL exchange_voxel, exchange_source, exchange_loss, radius, M_sp and k_reaction
 *   - TIME_STEP and DE_NOVO_PRODUCTION
 *
 * Outputs:
 *   - Updated CELL amounts M_sp, concentrations C_sp and exchange_error
 *
 * Notes:
 *   Only the cell itself updates its pool. Intracellular reactions run once per main step.
 */
FLAMEGPU_AGENT_FUNCTION(multiscale_cell_account, flamegpu::MessageNone, flamegpu::MessageNone) {
  const uint8_t N_SPECIES = 3;
  const uint32_t ECM_POPULATION_SIZE = 61206;
  const int voxel = FLAMEGPU->getVariable<int>("exchange_voxel");
  if (voxel < 0) {
    return flamegpu::ALIVE; // Dead at scatter time.
  }
  const float radius = FLAMEGPU->getVariable<float>("radius");
  const float volume = (4.0f / 3.0f) * 3.1415926f * radius * radius * radius;
  const float dt = FLAMEGPU->environment.getProperty<float>("TIME_STEP");
  auto final_c = FLAMEGPU->environment.getMacroProperty<float, N_SPECIES, ECM_POPULATION_SIZE>("C_SP_MACRO");
  auto offset = FLAMEGPU->environment.getMacroProperty<float, N_SPECIES, ECM_POPULATION_SIZE>("EXCHANGE_OFFSET");
  float amount[N_SPECIES] = {};
  for (int i = 0; i < N_SPECIES; i++) {
    const float previous = FLAMEGPU->getVariable<float, N_SPECIES>("M_sp", i);
    const float a = FLAMEGPU->getVariable<float, N_SPECIES>("exchange_source", i);
    const float b = FLAMEGPU->getVariable<float, N_SPECIES>("exchange_loss", i);
    const unsigned int de_novo = FLAMEGPU->environment.getProperty<unsigned int>("DE_NOVO_PRODUCTION", i);
    // The mean includes the last concentration held over any skipped substeps.
    // Integrating b*C - a gives this cell's net uptake over the full main step.
    const float mean = (float)final_c[i][voxel] + (float)offset[i][voxel];
    const float delta = dt * (b * mean - a);
    amount[i] = previous + (de_novo && delta < 0.0f ? 0.0f : delta);
    if (!isfinite(delta) || amount[i] < -1.0e-6f * previous) {
      FLAMEGPU->setVariable<uint8_t>("exchange_error", 3);
      return flamegpu::ALIVE;
    }
    amount[i] = fmaxf(amount[i], 0.0f); // Roundoff at finite-pool exhaustion.
    // Once per main step, consume species 0 before computing production of
    // species 1 from the remaining amount of species 0.
    const float reaction = FLAMEGPU->getVariable<float, N_SPECIES>("k_reaction", i);
    if (i == 0) amount[i] -= dt * reaction * amount[0];
    if (i == 1) amount[i] += dt * reaction * amount[0];
    if (amount[i] < 0.0f || !isfinite(amount[i]) || !isfinite(amount[i] / volume)) {
      FLAMEGPU->setVariable<uint8_t>("exchange_error", 4);
      return flamegpu::ALIVE;
    }
  }
  for (int i = 0; i < N_SPECIES; i++) {
    FLAMEGPU->setVariable<float, N_SPECIES>("M_sp", i, amount[i]);
    FLAMEGPU->setVariable<float, N_SPECIES>("C_sp", i, amount[i] / volume);
  }
  return flamegpu::ALIVE;
}
