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
 *   - Optional aggregate source in C_SP_MACRO and linear loss in C_SP_LOSS_MACRO
 *   - Planned substeps, residual check interval and tolerances
 *
 * Outputs:
 *   - Updated agent C_sp for the active species only
 *   - diffusion_error: 0 = valid, 1 = invalid data, 2 = unsafe fixed timestep
 *   - Optional EXCHANGE_OFFSET for cell accounting and flags for early exit
 *
 * Notes:
 *   A submodel advances all species on the same clock. Missing grid neighbors have
 *   zero flux. Symmetric pair coefficients conserve equal-reference-volume
 *   mass in the absence of exchange, degradation and imposed concentrations.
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
  const float h = FLAMEGPU->environment.getProperty<float>("TIME_STEP_DIFFUSION");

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
    float next = concentration_after_diffusion * decay;
    float source = 0.0f;
    float loss = 0.0f;
    if (include_cells) {
      const int voxel = FLAMEGPU->getVariable<int>("grid_lin_id");
      auto sources = FLAMEGPU->environment.getMacroProperty<float, N_SPECIES, ECM_POPULATION_SIZE>("C_SP_MACRO");
      auto losses = FLAMEGPU->environment.getMacroProperty<float, N_SPECIES, ECM_POPULATION_SIZE>("C_SP_LOSS_MACRO");
      source = sources[i][voxel];
      loss = losses[i][voxel];
      // For all cells sharing this voxel, dC/dt = source - loss*C.
      // Backward Euler gives C_new = (C_after_decay + h*source) / (1 + h*loss).
      // Use the increment form for weak sinks to avoid rounding 1+h*loss to 1,
      // and the quotient for stiff sinks to avoid subtracting almost all C.
      if (h * loss < 0.5f) {
        next += h * (source - loss * next) / (1.0f + h * loss);
      } else {
        next = (next + h * source) / (1.0f + h * loss);
      }
    }
    if (!isfinite(next) || !isfinite(h * loss) || next < 0.0f) {
      FLAMEGPU->setVariable<unsigned int>("diffusion_error", DIFFUSION_INVALID_DATA);
      return flamegpu::ALIVE;
    }
    const float vascular_floor = FLAMEGPU->getVariable<float, N_SPECIES>("diffusion_vascular_floor", i);
    if (vascular_floor >= 0.0f) {
      next = fmaxf(next, vascular_floor);
    }
    const float boundary_concentration = FLAMEGPU->getVariable<float, N_SPECIES>("diffusion_boundary", i);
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
    FLAMEGPU->setVariable<uint8_t>("diffusion_pending", pending);
    FLAMEGPU->setVariable<uint8_t>("diffusion_changed", changed);
  }
  return flamegpu::ALIVE;
}
