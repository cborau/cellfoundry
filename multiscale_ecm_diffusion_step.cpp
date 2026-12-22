#if CELL_EXCHANGE_CAPACITY > 0
// A negative net release replenishes the pool for the next substep. Keep
// amounts in double precision so small debits accumulate over long clocks.
FLAMEGPU_DEVICE_FUNCTION double remaining_pool(double before, double a, double b,
                                             double h, double c, double tail, bool &pending) {
  const double remaining = fmax(0.0, before - h * (a - b * c));
  // A held field uses the stored float endpoint. Reject a stop if its
  // projected debit would exhaust a pool. An already empty producer can
  // stay empty at constant C without changing the voxel's source.
  if (tail > 0.0 && before > 0.0 && tail * (a - b * (float)c) > remaining) pending = true;
  return remaining;
}

// One ECM thread owns this entire list. Each slot contains an amount M, a source
// a [amount/s] and a loss b [volume/s]. Solve the local backward Euler balance
//   V*(C - C_after_decay) = h*V*(A - B*C) + sum min(M, h*(a - b*C)).
// Positive exchange debits a cell. A negative transfer replenishes its pool.
// The coefficients A and B initially contain only the untracked cells.
// Keep the list traversal out of the register allocation for the grid stencil.
__device__ __noinline__ void solve_finite_exchange(
    const flamegpu::DeviceEnvironment &env, uint32_t first, uint32_t species, double h,
    double after_decay, double floor, double boundary, double tail,
    bool single_species, float &idle_below, float &source, float &loss, float &next, bool &stock_pending) {
  const double volume = env.getProperty<float>("ECM_VOXEL_VOLUME");
  auto link = env.getMacroProperty<uint32_t, CELL_EXCHANGE_CAPACITY + 1>("EXCHANGE_NEXT");
  auto index = env.getMacroProperty<uint32_t, CELL_EXCHANGE_CAPACITY + 1>("EXCHANGE_SPECIES");
  auto sources = env.getMacroProperty<float, CELL_EXCHANGE_CAPACITY + 1>("EXCHANGE_A");
  auto losses = env.getMacroProperty<float, CELL_EXCHANGE_CAPACITY + 1>("EXCHANGE_B");
  auto stock = env.getMacroProperty<double, CELL_EXCHANGE_CAPACITY + 1>("EXCHANGE_STOCK");

  // Start with every cell free. A cell exhausts its stock if C falls below
  // (h*a - M)/(h*b). Fix its net transfer at M and remove both a and b from
  // the free sum. Each repeat lowers C and fixes at least one more cell.
  // Rebuilding from positive terms avoids cancellation in crowded voxels.
  double trial = -1.0;
  double empty_limit = 0.0;
  for (;;) {
    double supplied = h * volume * source;
    double uptake = h * volume * loss;
    double highest_limit = 0.0;
    uint32_t count = 0, last = 0;
    double a = 0.0, b = 0.0, available = 0.0;
    for (uint32_t slot = first; slot; slot = link[slot]) {
      if (!single_species && (uint32_t)index[slot] != species) continue;
      ++count;
      last = slot;
      a = (float)sources[slot];
      b = (float)losses[slot];
      const double ha = h * a;
      const double hb = h * b;
      // FLAMEGPU requires all accesses to a shared writable macro property
      // in one layer to be atomic. Adding zero returns the unchanged amount.
      available = stock[slot].addAtomic(0.0);
      const double limit = ha > available ? (ha - available) / hb : 0.0;
      if (trial >= 0.0 && trial < limit) {
        supplied += available;
      } else {
        supplied += ha;
        uptake += hb;
        highest_limit = fmax(highest_limit, limit);
      }
    }
    if (count == 0) return;
    const double free_c = (volume * after_decay + supplied) / (volume + uptake);
    if (!isfinite(free_c) || free_c < 0.0) {
      next = -1.0f;  // Report invalid transport data through the calling kernel.
      return;
    }
    // Cells see the imposed concentration. External reservoirs account for
    // any difference between this constrained result and the closed balance.
    trial = boundary >= 0.0 ? boundary : fmax(floor, free_c);
    if (count == 1) {
      // One candidate has just two possible balances. If its free solution
      // exceeds the stock, the cell contributes exactly M. Other cells in
      // this voxel still contribute their full aggregate rates.
      if (trial < highest_limit) {
        supplied = h * volume * source + available;
        uptake = h * volume * loss;
        const double capped = (volume * after_decay + supplied) / (volume + uptake);
        trial = boundary >= 0.0 ? boundary : fmax(floor, capped);
      }
      const double left = remaining_pool(available, a, b, h, trial, tail, stock_pending);
      stock[last].exchange(left);
      idle_below = left == 0.0 ? __double2float_rd(a / b) : 0.0f;
    }
    if (count == 1 || trial >= highest_limit) {
      next = (float)trial;
      // Use the accepted equation when estimating the remaining field drift.
      source = (float)(supplied / (h * volume));
      loss = (float)(uptake / (h * volume));
      if (count == 1) return;
      // An empty pool releases nothing up to C = a/b. Seed the minimum
      // with the last matched record, then intersect over the voxel.
      empty_limit = a / b;
      break;
    }
  }

  // Debit each pool exactly once. Discard the active set after this substep.
  // Even an empty cell can take up material and release it on a later substep.
  for (uint32_t slot = first; slot; slot = link[slot]) {
    if (!single_species && (uint32_t)index[slot] != species) continue;
    const double a = (float)sources[slot];
    const double b = (float)losses[slot];
    const double before = stock[slot].addAtomic(0.0);
    const double left = remaining_pool(before, a, b, h, trial, tail, stock_pending);
    stock[slot].exchange(left);
    empty_limit = left > 0.0 ? 0.0 : fmin(empty_limit, a / b);
  }
  idle_below = __double2float_rd(empty_limit);
}
#endif

/**
 * multiscale_ecm_diffusion_step
 *
 * Purpose:
 *   Advance the selected species by one fixed explicit diffusion timestep,
 *   followed by first-order degradation, optional implicit CELL exchange
 *   and prescribed concentration constraints.
 *
 * Inputs:
 *   - MessageArray3D: previous substep's ECM positions, C_sp and local D_sp on heterogeneous grids
 *   - Agent position, grid indices, C_sp, D_sp and cached concentration constraints
 *   - DIFFUSION_ACTIVE_SPECIES, TIME_STEP_DIFFUSION and ECM_AGENTS_PER_DIR
 *   - HETEROGENEOUS_DIFFUSION, DIFFUSION_COEFF_MULTI, ECM_DEGRADATION_RATE_MULTI
 *   - DIFFUSION_CFL_SAFETY
 *   - Aggregate source in C_SP_MACRO, linear loss in C_SP_LOSS_MACRO and optional finite pool records
 *   - Planned substeps, residual check interval and tolerances
 *
 * Outputs:
 *   - Updated agent C_sp for the active species only
 *   - diffusion_error: 0 = valid, 1 = invalid data, 2 = unsafe fixed timestep
 *   - EXCHANGE_OFFSET for aggregate accounting, remaining tracked amounts and flags for early exit
 *
 * Notes:
 *   A submodel advances all species on the same clock. Missing grid neighbors have
 *   zero flux. Symmetric pair coefficients conserve equal-reference-volume
 *   mass in the absence of exchange, degradation and imposed concentrations.
 *   For finite pools the node limits each cell's net transfer before publishing
 *   the new field. All local trials use the same post-diffusion concentration.
 */
FLAMEGPU_AGENT_FUNCTION(multiscale_ecm_diffusion_step, flamegpu::MessageArray3D, flamegpu::MessageNone) {
  // Agent array variables
  const uint8_t N_SPECIES = 3; // WARNING: this variable must be hard coded to have the same value as the one defined in the main python function.
  const uint32_t ECM_POPULATION_SIZE = 61206;
  const bool include_cells = FLAMEGPU->environment.getProperty<unsigned int>("INCLUDE_CELLS");
  const unsigned int steps = FLAMEGPU->environment.getProperty<unsigned int>("DIFFUSION_SUBSTEPS");
  const unsigned int step = FLAMEGPU->getStepCounter() + 1;
  const unsigned int interval = FLAMEGPU->environment.getProperty<unsigned int>("DIFFUSION_CHECK_INTERVAL");
  const bool check = interval && step < steps && step % interval == 0;
  uint8_t pending = 0;
  uint8_t changed = 0;
  bool stock_pending = false;
  const float h = FLAMEGPU->environment.getProperty<float>("TIME_STEP_DIFFUSION");
#if CELL_EXCHANGE_CAPACITY > 0
  const int owner = FLAMEGPU->getVariable<int>("grid_lin_id");
  const uint32_t first = FLAMEGPU->environment.getMacroProperty<uint32_t, ECM_POPULATION_SIZE>("EXCHANGE_HEAD")[owner];
  const float tail = check ? (steps - step) * h : 0.0f;
  // The list is immutable for a main interval. A single species can use
  // one cached bound per voxel. N_SPECIES denotes a mixed list.
  uint8_t only = N_SPECIES;
  float idle_below = 0.0f;
  if (first && step == 1) {
    auto index = FLAMEGPU->environment.getMacroProperty<uint32_t, CELL_EXCHANGE_CAPACITY + 1>("EXCHANGE_SPECIES");
    auto link = FLAMEGPU->environment.getMacroProperty<uint32_t, CELL_EXCHANGE_CAPACITY + 1>("EXCHANGE_NEXT");
    only = (uint32_t)index[first];
    for (uint32_t slot = link[first]; slot; slot = link[slot]) {
      if ((uint32_t)index[slot] != only) {
        only = N_SPECIES;
        break;
      }
    }
    FLAMEGPU->setVariable<uint8_t>("exchange_species", only);
  } else if (first) {
    only = FLAMEGPU->getVariable<uint8_t>("exchange_species");
    idle_below = FLAMEGPU->getVariable<float>("exchange_idle_below");
  }
#endif

  const float agent_x = FLAMEGPU->getVariable<float>("x");
  const float agent_y = FLAMEGPU->getVariable<float>("y");
  const float agent_z = FLAMEGPU->getVariable<float>("z");
  const int agent_grid[3] = {
    FLAMEGPU->getVariable<uint8_t>("grid_i"),
    FLAMEGPU->getVariable<uint8_t>("grid_j"),
    FLAMEGPU->getVariable<uint8_t>("grid_k")
  };
  unsigned int ECM_AGENTS_PER_DIR[3] = {};
  for (int axis = 0; axis < 3; axis++) {
    ECM_AGENTS_PER_DIR[axis] = FLAMEGPU->environment.getProperty<unsigned int>("ECM_AGENTS_PER_DIR", axis);
  }
  const unsigned int HETEROGENEOUS_DIFFUSION = FLAMEGPU->environment.getProperty<unsigned int>("HETEROGENEOUS_DIFFUSION");
  const float DIFFUSION_CFL_SAFETY = FLAMEGPU->environment.getProperty<float>("DIFFUSION_CFL_SAFETY");

  // The host checks this flag before another substep or any main-step output.
  const unsigned int DIFFUSION_INVALID_DATA = 1;
  const unsigned int DIFFUSION_UNSAFE_TIMESTEP = 2;
  FLAMEGPU->setVariable<unsigned int>("diffusion_error", 0);

  for (int i = 0; i < N_SPECIES; i++) {
    if (!FLAMEGPU->environment.getProperty<unsigned int>("DIFFUSION_ACTIVE_SPECIES", i)) continue;
    const float current = FLAMEGPU->getVariable<float, N_SPECIES>("C_sp", i);
    const float diffusivity = HETEROGENEOUS_DIFFUSION
        ? FLAMEGPU->getVariable<float, N_SPECIES>("D_sp", i)
        : FLAMEGPU->environment.getProperty<float>("DIFFUSION_COEFF_MULTI", i);
    if (!isfinite(diffusivity) || diffusivity < 0.0f || !isfinite(current) || current < 0.0f) {
      FLAMEGPU->setVariable<unsigned int>("diffusion_error", DIFFUSION_INVALID_DATA);
      return flamegpu::ALIVE;
    }

    float diffusion_rate = 0.0f; // Sum of D_face / distance^2, used for stability.
    float concentration_rate = 0.0f; // Sum of neighbor transfers, in concentration/s.
    // Visit left/right, back/front and down/up. No diagonal or wrapped neighbors.
    for (int axis = 0; axis < 3; axis++) {
      for (int direction = -1; direction <= 1; direction += 2) {
        int neighbor_grid[3] = {agent_grid[0], agent_grid[1], agent_grid[2]};
        neighbor_grid[axis] += direction;
        if (neighbor_grid[axis] < 0 || neighbor_grid[axis] >= (int)ECM_AGENTS_PER_DIR[axis]) {
          // Zero flux through a missing face.
          continue;
        }
        const auto message = FLAMEGPU->message_in.at(neighbor_grid[0], neighbor_grid[1], neighbor_grid[2]);
        const float dir_x = agent_x - message.getVariable<float>("x");
        const float dir_y = agent_y - message.getVariable<float>("y");
        const float dir_z = agent_z - message.getVariable<float>("z");
        const float distance_squared = dir_x * dir_x + dir_y * dir_y + dir_z * dir_z;
        const float neighbor_c = message.getVariable<float, N_SPECIES>("C_sp", i);
        const float neighbor_diffusivity = HETEROGENEOUS_DIFFUSION
            ? message.getVariable<float, N_SPECIES>("D_sp", i) : diffusivity;
        // Coincident agents cannot define a finite diffusion exchange rate.
        if (!isfinite(distance_squared) || distance_squared <= 0.0f ||
            !isfinite(neighbor_diffusivity) || neighbor_diffusivity < 0.0f || !isfinite(neighbor_c)) {
          FLAMEGPU->setVariable<unsigned int>("diffusion_error", DIFFUSION_INVALID_DATA);
          return flamegpu::ALIVE;
        }

        // Harmonic mean: 2*D_agent*D_neighbor/(D_agent+D_neighbor).
        // The equivalent ratio form avoids multiplying two large coefficients.
        // If either coefficient is zero, this pair is impermeable.
        float face_diffusivity = 0.0f;
        if (diffusivity > 0.0f && neighbor_diffusivity > 0.0f) {
          const float smaller_coefficient = fminf(diffusivity, neighbor_diffusivity);
          const float larger_coefficient = fmaxf(diffusivity, neighbor_diffusivity);
          face_diffusivity = smaller_coefficient * (2.0f / (1.0f + smaller_coefficient / larger_coefficient));
        }
        const float neighbor_rate = face_diffusivity / distance_squared;
        diffusion_rate += neighbor_rate;
        concentration_rate += neighbor_rate * (neighbor_c - current);
      }
    }

    // The timestep was fixed at startup using the minimum expected spacing.
    // Detect a broken bound instead of silently adapting the clock or clipping C.
    // The small tolerance only allows float32 roundoff at the configured margin.
    const float diffusion_cfl = h * diffusion_rate;
    if (!isfinite(diffusion_cfl) || diffusion_cfl > DIFFUSION_CFL_SAFETY * (1.0f + 1.0e-5f)) {
      FLAMEGPU->setVariable<unsigned int>("diffusion_error", DIFFUSION_UNSAFE_TIMESTEP);
      return flamegpu::ALIVE;
    }

    const float ECM_DEGRAD = FLAMEGPU->environment.getProperty<float>("ECM_DEGRADATION_RATE_MULTI", i);
    const float concentration_after_diffusion = current + h * concentration_rate;
    // Exact decay-only integration; the combined diffusion scheme is first order.
    const float decay = expf(-ECM_DEGRAD * h);
    const float after_decay = concentration_after_diffusion * decay;
    float next = after_decay;
    const float vascular_floor = FLAMEGPU->getVariable<float, N_SPECIES>("diffusion_vascular_floor", i);
    const float boundary_concentration = FLAMEGPU->getVariable<float, N_SPECIES>("diffusion_boundary", i);
    float source = 0.0f;
    float loss = 0.0f;
    if (include_cells) {
      const int voxel = FLAMEGPU->getVariable<int>("grid_lin_id");
      auto sources = FLAMEGPU->environment.getMacroProperty<float, N_SPECIES, ECM_POPULATION_SIZE>("C_SP_MACRO");
      auto losses = FLAMEGPU->environment.getMacroProperty<float, N_SPECIES, ECM_POPULATION_SIZE>("C_SP_LOSS_MACRO");
      source = sources[i][voxel];
      loss = losses[i][voxel];
      // For cells represented by their aggregate, dC/dt = source - loss*C.
      // Backward Euler gives C_new = (C_after_decay + h*source) / (1 + h*loss).
      // Use the increment form for weak sinks to avoid rounding 1+h*loss to 1,
      // and the quotient for stiff sinks to avoid subtracting almost all C.
      if (h * loss < 0.5f) {
        next += h * (source - loss * next) / (1.0f + h * loss);
      } else {
        next = (next + h * source) / (1.0f + h * loss);
      }
#if CELL_EXCHANGE_CAPACITY > 0
      if (first && (only == i || only == N_SPECIES)) {
        // If every tracked cell is empty and its net rate is nonnegative,
        // all tracked transfers vanish. Recheck after diffusion and imposed
        // concentrations on every substep so uptake resumes immediately.
        const float constrained = boundary_concentration >= 0.0f
            ? boundary_concentration : fmaxf(vascular_floor, next);
        if (only == N_SPECIES || constrained >= idle_below) {
          solve_finite_exchange(FLAMEGPU->environment, first, i, h, after_decay, vascular_floor,
                                boundary_concentration, tail, only == i, idle_below, source, loss,
                                next, stock_pending);
          if (only == i) FLAMEGPU->setVariable<float>("exchange_idle_below", idle_below);
        }
      }
      // All nodes on a clock have the same remaining time [s]. One writer
      // publishes it for CELL accounting on each possible final substep.
      if (owner == 0 && (check || step == steps)) {
        auto held = FLAMEGPU->environment.getMacroProperty<float, N_SPECIES + 1>("EXCHANGE_TAIL");
        held[i].exchange(tail);
      }
#endif
    }
    if (!isfinite(next) || !isfinite(h * loss) || next < 0.0f) {
      FLAMEGPU->setVariable<unsigned int>("diffusion_error", DIFFUSION_INVALID_DATA);
      return flamegpu::ALIVE;
    }
    if (vascular_floor >= 0.0f) {
      next = fmaxf(next, vascular_floor);
    }
    if (boundary_concentration >= 0.0f) {
      next = boundary_concentration;
    }
    if (check) {
      // Estimate remaining drift from the complete discrete update. Computing
      // the increment directly avoids declaring convergence just because h is
      // small enough that the rounded values of C_next and C are identical.
      float change = (h * concentration_rate * decay + current * expm1f(-ECM_DEGRAD * h)
                      + h * (source - loss * current)) / (1.0f + h * loss);
      if (vascular_floor >= 0.0f) change = fmaxf(change, vascular_floor - current);
      if (boundary_concentration >= 0.0f) change = boundary_concentration - current;
      const float rel = FLAMEGPU->environment.getProperty<float>("DIFFUSION_REL_TOL");
      const float tolerance = FLAMEGPU->environment.getProperty<float>("DIFFUSION_ABS_TOL") + rel * fabsf(current);
      const float measured = fabsf(next - current);
      const float drift = fmaxf(measured, fabsf(change));
      if (measured > 0.0f) changed = 1;
      if (!isfinite(change) || drift * (steps - step) > tolerance) pending = 1;
      // Holding C while crediting cells is safe only when their net transfer
      // is balanced. Even slow uptake in an isolated voxel depletes it.
      const float transfer = h * fabsf(source - loss * next);
      if (transfer > 0.0f && drift > rel * transfer) pending = 1;
    }

    if (loss > 0.0f && step > 1 && next != current) {
      // After step j, Cj + offset equals (sum(C1..Cj) + (N-j)*Cj)/N.
      // Starting at j=2 avoids subtracting C0 from a nearly depleted voxel.
      const int voxel = FLAMEGPU->getVariable<int>("grid_lin_id");
      auto offset = FLAMEGPU->environment.getMacroProperty<float, N_SPECIES, ECM_POPULATION_SIZE>("EXCHANGE_OFFSET");
      const float weight = (float)(step - 1) / steps;
      offset[i][voxel].addAtomic(weight * (current - next));
    }
    FLAMEGPU->setVariable<float, N_SPECIES>("C_sp", i, next);
  }
  if (check) {
    FLAMEGPU->setVariable<uint8_t>("diffusion_pending", stock_pending ? 2 : pending);
    FLAMEGPU->setVariable<uint8_t>("diffusion_changed", changed);
  }
  return flamegpu::ALIVE;
}
