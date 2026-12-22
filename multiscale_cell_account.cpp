/**
 * multiscale_cell_account
 *
 * Purpose:
 *   Once per main step, apply each live cell's share of extracellular exchange,
 *   evaluate its intracellular reactions and store the resulting amounts and
 *   concentrations. This kernel runs after `multiscale_ecm_diffusion_commit`.
 *
 * Inputs:
 *   - `C_SP_MACRO[i][voxel]` contains the final extracellular concentration for species i.
 *   - `EXCHANGE_OFFSET[i][voxel]` corrects that endpoint to the mean used for exchange.
 *   - CELL `exchange_voxel`, `exchange_source[i] = a` [amount/s] and `exchange_loss[i] = b` [volume/s]
 *   - CELL radius, starting amount `M_sp[i]` and reaction rate `k_reaction[i]` [1/s]
 *   - Main step duration `TIME_STEP` [s] and secretion policy `DE_NOVO_PRODUCTION[i]`
 *   - Tracked pools use `EXCHANGE_STOCK` [amount] and `EXCHANGE_TAIL` [s] for time held at the final field.
 *
 * Outputs:
 *   - CELL `M_sp[i]` is the final intracellular amount and `C_sp[i] = M_sp[i] / cell volume`.
 *   - CELL `exchange_error` flags an invalid transfer (3) or reaction result (4).
 *
 * Notes:
 *   - Customize the equations in the marked USER-DEFINED INTRACELLULAR REACTIONS block for your cell types.
 *   - In `model.py`, set `INIT_CELL_REACTION_RATES` by species and `CELL_REACTION_MULTIPLIER` by cell type.
 *   - For secretion and uptake kinetics, see `multiscale_cell_exchange` and `multiscale_ecm_diffusion_step`.
 */
FLAMEGPU_AGENT_FUNCTION(multiscale_cell_account, flamegpu::MessageNone, flamegpu::MessageNone) {
  const uint8_t N_SPECIES = 3;
  const uint32_t ECM_POPULATION_SIZE = 61206;
  const int voxel = FLAMEGPU->getVariable<int>("exchange_voxel");
  if (voxel < 0) {
    return flamegpu::ALIVE; // Dead cells contributed no rates and have no assigned voxel.
  }
  const float radius = FLAMEGPU->getVariable<float>("radius");
  const float volume = (4.0f / 3.0f) * 3.1415926f * radius * radius * radius;
  const float dt = FLAMEGPU->environment.getProperty<float>("TIME_STEP");
  // Commit has replaced the temporary source A in C_SP_MACRO with ECM.C_sp.
  // The field already includes this cell's exchange. Only the cell is updated here.
  auto final_c = FLAMEGPU->environment.getMacroProperty<float, N_SPECIES, ECM_POPULATION_SIZE>("C_SP_MACRO");
  auto offset = FLAMEGPU->environment.getMacroProperty<float, N_SPECIES, ECM_POPULATION_SIZE>("EXCHANGE_OFFSET");
#if CELL_EXCHANGE_CAPACITY > 0
  uint32_t slot = FLAMEGPU->getVariable<uint32_t>("exchange_first");
  auto stock = FLAMEGPU->environment.getMacroProperty<double, CELL_EXCHANGE_CAPACITY + 1>("EXCHANGE_STOCK");
  auto held = FLAMEGPU->environment.getMacroProperty<float, N_SPECIES + 1>("EXCHANGE_TAIL");
#endif
  float amount[N_SPECIES] = {};
  for (int i = 0; i < N_SPECIES; i++) {
    const float previous = FLAMEGPU->getVariable<float, N_SPECIES>("M_sp", i);
    const float a = FLAMEGPU->getVariable<float, N_SPECIES>("exchange_source", i);
    const float b = FLAMEGPU->getVariable<float, N_SPECIES>("exchange_loss", i);
    const unsigned int de_novo = FLAMEGPU->environment.getProperty<unsigned int>("DE_NOVO_PRODUCTION", i);
#if CELL_EXCHANGE_CAPACITY > 0
    // The same M < T*a test reserved consecutive slots in species order.
    // The voxel has already applied all executed substeps to these pools.
    // Only the time skipped after convergence remains to be accounted for.
    if (!de_novo && previous < (double)dt * a) {
      const double remaining = stock[slot];
      ++slot;
      const double rate = (double)a - (double)b * (float)final_c[i][voxel];
      const double debit = (double)(float)held[i] * rate;
      amount[i] = (float)(remaining - fmin(remaining, debit));
    } else
#endif
    {
      // Backward Euler uses the concentration at the end of each substep.
      // For N planned substeps and j executed, the last value C_j is held
      // for the remaining N-j substeps. With one substep the offset is zero.
      //   mean = (C_1 + ... + C_j + (N-j)*C_j) / N = C_j + offset
      const float mean = (float)final_c[i][voxel] + (float)offset[i][voxel];

      // The cell's net uptake rate b*C - a has the opposite sign to its net
      // secretion rate. For a finite pool, delta < 0 debits the cell. De novo
      // secretion leaves the pool intact. Positive delta credits either type.
      // In the multiscale_cell_exchange example, a = 1, b = 2 and mean = 0.4.
      // Over 1 s the cell loses 0.2 units from its finite pool. The voxel gains
      // 2 * (0.4 - 0.3) = 0.2 units.
      const float delta = dt * (b * mean - a);
      amount[i] = previous + (de_novo && delta < 0.0f ? 0.0f : delta);
      if (!isfinite(delta) || amount[i] < -1.0e-6f * previous) {
        FLAMEGPU->setVariable<uint8_t>("exchange_error", 3);
        return flamegpu::ALIVE;
      }
      amount[i] = fmaxf(amount[i], 0.0f); // Roundoff at finite-pool exhaustion.
    }

    // ========== BEGIN USER-DEFINED INTRACELLULAR REACTIONS ==========
    // Replace these equations with the biology of your model. Work in amounts
    // over dt = TIME_STEP [s]. Use FLAMEGPU->getVariable<int>("cell_type")
    // to select different reaction laws for different cell types.
    //
    // At index i, amount[i] includes exchange. Lower indices have already
    // reacted. Higher indices have not yet received their exchange updates.
    // If reactions need all post-exchange amounts together, finish the exchange
    // loop first, then evaluate reactions from a shared snapshot before writing.
    //
    // model.py scales rates at initialization. For example, species rates
    // [0.1, 0.2, 0] per second and type multipliers [1, 0.5, 0] give type 1
    // k_reaction = [0.05, 0.1, 0] per second.
    //
    // Example law for species 0 and 1. Consume 0 first, then produce 1 from
    // the remaining amount of 0. Other species undergo exchange only.
    // For type 0 with dt = 1 s, k_reaction = [0.1, 0.2, 0] and post-exchange
    // amounts [10, 0, 0], the final amounts are [9, 1.8, 0].
    const float reaction = FLAMEGPU->getVariable<float, N_SPECIES>("k_reaction", i);
    if (i == 0) amount[i] -= dt * reaction * amount[0];
    if (i == 1) amount[i] += dt * reaction * amount[0];
    // =========== END USER-DEFINED INTRACELLULAR REACTIONS ===========

    // Validate every reaction result before publishing either CELL array.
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
