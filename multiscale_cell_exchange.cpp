/**
 * multiscale_cell_exchange
 *
 * Purpose:
 *   Once per main step, assign each live CELL to a voxel and describe its net
 *   secretion as `a - b*C`. The voxel solves one equation per species and
 *   substep, combining the aggregate rates and any finite pools at risk.
 *
 * Inputs:
 *   - CELL position, radius, dead flag and intracellular amount `M_sp[i]` for species i
 *   - CELL rate constants `k_production[i]`, `k_consumption[i]` and `k_reaction[i]` [1/s]
 *   - Grid message with voxel index `grid_lin_id` and secretion target `C_sp_sat[i]`
 *   - `ECM_AGENTS_PER_DIR`, `COORDS_BOUNDARIES`, `ECM_VOXEL_VOLUME`, `TIME_STEP` and `DE_NOVO_PRODUCTION[i]`
 *
 * Outputs:
 *   - CELL `exchange_voxel`, `exchange_source[i] = a` [amount/s] and `exchange_loss[i] = b` [volume/s]
 *   - Voxel `C_SP_MACRO[i][voxel] = A = sum(a) / ECM_VOXEL_VOLUME` [concentration/s]
 *   - Voxel `C_SP_LOSS_MACRO[i][voxel] = B = sum(b) / ECM_VOXEL_VOLUME` [1/s]
 *   - With correction enabled, `exchange_first` identifies this cell's contiguous records in species order.
 *   - `EXCHANGE_HEAD` and `EXCHANGE_NEXT` link the records at each voxel. Slot zero ends a list.
 *   - CELL `exchange_error` flags invalid inputs or insufficient capacity before diffusion starts.
 *
 * Notes:
 *   - For cell volume V, effective production rate p, uptake rate u and target S, `a = V*p*S` and `b = V*(p + u)`.
 *   - The sums A and B exclude individually tracked pools. Each contribution enters the voxel equation once.
 *   - Preparation clears the shared sums. Reusing `C_SP_MACRO` for A saves one float per species per voxel.
 *   - After all species finish, `multiscale_ecm_diffusion_commit` copies the final concentrations into `C_SP_MACRO`.
 *   - `multiscale_cell_account` reads each tracked pool directly and integrates other rates from mean exposure.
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

  // Use the nearest regular-grid index within the current boundaries.
  // The cell keeps this voxel for the entire main step, including accounting.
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

  // Between L5_Diffusion_Prepare and L5_Diffusion_Commit these arrays hold
  // the coefficients A and B. The ECM agent advances C from its own C_sp.
  auto source = FLAMEGPU->environment.getMacroProperty<float, N_SPECIES, ECM_POPULATION_SIZE>("C_SP_MACRO");
  auto loss = FLAMEGPU->environment.getMacroProperty<float, N_SPECIES, ECM_POPULATION_SIZE>("C_SP_LOSS_MACRO");
#if CELL_EXCHANGE_CAPACITY > 0
  uint32_t count = 0;
  FLAMEGPU->setVariable<uint32_t>("exchange_first", 0u);
#endif
  for (int i = 0; i < N_SPECIES; i++) {
    // sat is the concentration at which the production term vanishes.
    // The substep solver supplies the actual extracellular concentration C.
    const float sat = message.getVariable<float, N_SPECIES>("C_sp_sat", i);
    const float amount = FLAMEGPU->getVariable<float, N_SPECIES>("M_sp", i);
    const float uptake = FLAMEGPU->getVariable<float, N_SPECIES>("k_consumption", i);
    float production = FLAMEGPU->getVariable<float, N_SPECIES>("k_production", i);
    // Validate intracellular rates here. Only multiscale_cell_account applies them.
    const float reaction = FLAMEGPU->getVariable<float, N_SPECIES>("k_reaction", i);
    if (!isfinite(sat) || sat < 0.0f || !isfinite(amount) || amount < 0.0f ||
        !isfinite(uptake) || uptake < 0.0f || !isfinite(production) || production < 0.0f ||
        !isfinite(reaction) || reaction < 0.0f) {
      FLAMEGPU->setVariable<uint8_t>("exchange_error", 2);
      return flamegpu::ALIVE;
    }
    const unsigned int de_novo = FLAMEGPU->environment.getProperty<unsigned int>("DE_NOVO_PRODUCTION", i);
#if !CELL_EXCHANGE_CORRECTION
    // With aggregate exchange alone, bound production at C = 0 for all of T.
    // A small starting amount can then shift the balance towards uptake.
    if (!de_novo && sat > 0.0f && production > 0.0f) {
      production = fminf(production, amount / (volume * sat * dt));
    }
#endif
    // For a cell of volume V, positive flux delivers material to the voxel.
    //   V * (production * (sat - C) - uptake * C) = a - b*C
    // Both uptake and the fall in secretion as C rises contribute to b.
    const float a = volume * production * sat;
    const float b = volume * (production + uptake);
    if (!isfinite(a / voxel_volume) || !isfinite(b / voxel_volume)) {
      FLAMEGPU->setVariable<uint8_t>("exchange_error", 2);
      return flamegpu::ALIVE;
    }
    // Save the cell's share before dividing by the reference voxel volume.
    // Atomic additions combine cells sharing a voxel without a neighbor search.
    // Example with one cell, V = 1, voxel volume = 2, M = 1, sat = 1
    // and both rates = 1/s. The cell stores a = 1 and b = 2. The voxel
    // receives A = 0.5 and B = 1. In one 1 s substep with exchange alone,
    // C goes from 0.3 to (0.3 + 0.5) / (1 + 1) = 0.4. Commit publishes 0.4.
    FLAMEGPU->setVariable<float, N_SPECIES>("exchange_source", i, a);
    FLAMEGPU->setVariable<float, N_SPECIES>("exchange_loss", i, b);
#if CELL_EXCHANGE_CORRECTION
    // For C >= 0, secretion never exceeds a. M >= T*a therefore guarantees
    // this cell can supply its share throughout T, even in an empty voxel.
    if (!de_novo && amount < (double)dt * a) {
#if CELL_EXCHANGE_CAPACITY > 0
      ++count;
      continue;
#else
      FLAMEGPU->setVariable<uint8_t>("exchange_error", 5);
      return flamegpu::ALIVE;
#endif
    }
#endif
    if (a > 0.0f) source[i][voxel].addAtomic(a / voxel_volume);
    if (b > 0.0f) loss[i][voxel].addAtomic(b / voxel_volume);
  }
#if CELL_EXCHANGE_CAPACITY > 0
  if (count) {
    // Reserve one contiguous block per cell. addAtomic returns the new count.
    // The head exchange prepends this block to the voxel's list. No thread
    // traverses it until all cells have finished writing the records.
    const uint32_t end = FLAMEGPU->environment.getMacroProperty<uint32_t>("EXCHANGE_COUNT").addAtomic(count);
    if (end > CELL_EXCHANGE_CAPACITY || end < count) {
      FLAMEGPU->setVariable<uint8_t>("exchange_error", 5);
      return flamegpu::ALIVE;
    }
    uint32_t slot = end - count + 1;
    FLAMEGPU->setVariable<uint32_t>("exchange_first", slot);
    auto head = FLAMEGPU->environment.getMacroProperty<uint32_t, ECM_POPULATION_SIZE>("EXCHANGE_HEAD");
    const uint32_t previous = head[voxel].exchange(slot);
    auto next = FLAMEGPU->environment.getMacroProperty<uint32_t, CELL_EXCHANGE_CAPACITY + 1>("EXCHANGE_NEXT");
    auto species = FLAMEGPU->environment.getMacroProperty<uint32_t, CELL_EXCHANGE_CAPACITY + 1>("EXCHANGE_SPECIES");
    auto sources = FLAMEGPU->environment.getMacroProperty<float, CELL_EXCHANGE_CAPACITY + 1>("EXCHANGE_A");
    auto losses = FLAMEGPU->environment.getMacroProperty<float, CELL_EXCHANGE_CAPACITY + 1>("EXCHANGE_B");
    auto stock = FLAMEGPU->environment.getMacroProperty<double, CELL_EXCHANGE_CAPACITY + 1>("EXCHANGE_STOCK");
    for (int i = 0; i < N_SPECIES; ++i) {
      if (FLAMEGPU->environment.getProperty<unsigned int>("DE_NOVO_PRODUCTION", i)) continue;
      const float a = FLAMEGPU->getVariable<float, N_SPECIES>("exchange_source", i);
      const float amount = FLAMEGPU->getVariable<float, N_SPECIES>("M_sp", i);
      if (amount >= (double)dt * a) continue;
      next[slot].exchange(slot == end ? previous : slot + 1);
      species[slot].exchange(i);
      sources[slot].exchange(a);
      losses[slot].exchange(FLAMEGPU->getVariable<float, N_SPECIES>("exchange_loss", i));
      stock[slot].exchange(amount);
      ++slot;
    }
  }
#endif
  return flamegpu::ALIVE;
}
