/**
 * ecm_grid_location_data
 *
 * Purpose:
 *   Publish ECM voxel-centered state into the Array3D message for neighborhood reads.
 *
 * Inputs:
 *   - ECM grid coordinates and linear index
 *   - Grid position, velocity, stiffness and saturation concentrations
 *
 * Outputs:
 *   - MessageArray3D entry indexed by (grid_i, grid_j, grid_k)
 */
FLAMEGPU_AGENT_FUNCTION(ecm_grid_location_data, flamegpu::MessageNone, flamegpu::MessageArray3D) {
  FLAMEGPU->message_out.setIndex(FLAMEGPU->getVariable<uint8_t>("grid_i"), FLAMEGPU->getVariable<uint8_t>("grid_j"), FLAMEGPU->getVariable<uint8_t>("grid_k"));
  FLAMEGPU->message_out.setVariable<float>("x", FLAMEGPU->getVariable<float>("x"));
  FLAMEGPU->message_out.setVariable<float>("y", FLAMEGPU->getVariable<float>("y"));
  FLAMEGPU->message_out.setVariable<float>("z", FLAMEGPU->getVariable<float>("z"));
  FLAMEGPU->message_out.setVariable<uint8_t>("grid_i", FLAMEGPU->getVariable<uint8_t>("grid_i"));
  FLAMEGPU->message_out.setVariable<uint8_t>("grid_j", FLAMEGPU->getVariable<uint8_t>("grid_j"));
  FLAMEGPU->message_out.setVariable<uint8_t>("grid_k", FLAMEGPU->getVariable<uint8_t>("grid_k"));
  FLAMEGPU->message_out.setVariable<int>("grid_lin_id", FLAMEGPU->getVariable<int>("grid_lin_id"));
  // Agent array variables
  const uint8_t N_SPECIES = 3; // WARNING: this variable must be hard coded to have the same value as the one defined in the main python function.

  for (int i = 0; i < N_SPECIES; i++) {
    FLAMEGPU->message_out.setVariable<float, N_SPECIES>("C_sp_sat", i,
        FLAMEGPU->getVariable<float, N_SPECIES>("C_sp_sat", i));
  }
  FLAMEGPU->message_out.setVariable<float>("k_elast", FLAMEGPU->getVariable<float>("k_elast"));
  FLAMEGPU->message_out.setVariable<float>("vx", FLAMEGPU->getVariable<float>("vx"));
  FLAMEGPU->message_out.setVariable<float>("vy", FLAMEGPU->getVariable<float>("vy"));
  FLAMEGPU->message_out.setVariable<float>("vz", FLAMEGPU->getVariable<float>("vz"));

  return flamegpu::ALIVE;
}
