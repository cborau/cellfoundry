/**
 * vec3CrossProd
 *
 * Purpose:
 *   Compute the cross product of two 3D vectors and store result in (x, y, z).
 *
 * Inputs:
 *   - x1, y1, z1: first vector
 *   - x2, y2, z2: second vector
 *
 * Outputs:
 *   - x, y, z: cross product result (modified)
 */
FLAMEGPU_DEVICE_FUNCTION void vec3CrossProd(float &x, float &y, float &z, float x1, float y1, float z1, float x2, float y2, float z2) {
  x = (y1 * z2 - z1 * y2);
  y = (z1 * x2 - x1 * z2);
  z = (x1 * y2 - y1 * x2);
}

/**
 * vec3Length
 *
 * Purpose:
 *   Compute the Euclidean length of a 3D vector (x, y, z).
 *
 * Inputs:
 *   - x, y, z: vector components
 *
 * Outputs:
 *   - Returns the magnitude of the vector
 */
FLAMEGPU_DEVICE_FUNCTION float vec3Length(const float x, const float y, const float z) {
  return sqrtf(x * x + y * y + z * z);
}

/**
 * getAngleBetweenVec
 *
 * Purpose:
 *   Compute the angle (in radians) between two 3D vectors.
 *
 * Inputs:
 *   - x1, y1, z1: first vector
 *   - x2, y2, z2: second vector
 *
 * Outputs:
 *   - Returns angle in radians
 */
FLAMEGPU_DEVICE_FUNCTION float getAngleBetweenVec(const float x1, const float y1, const float z1, const float x2, const float y2, const float z2) {
  // The angle is undefined if either vector has zero length.
  // Return zero explicitly for this degenerate case only.
  if ((x1 == 0.0f && y1 == 0.0f && z1 == 0.0f) ||
      (x2 == 0.0f && y2 == 0.0f && z2 == 0.0f)) {
    return 0.0f;
  }

  float dot_dir = x1 * x2 + y1 * y2 + z1 * z2;
  float cross_x_dir = 0.0;
  float cross_y_dir = 0.0;
  float cross_z_dir = 0.0;
  vec3CrossProd(cross_x_dir, cross_y_dir, cross_z_dir, x1, y1, z1, x2, y2, z2);
  float det_dir = vec3Length(cross_x_dir, cross_y_dir, cross_z_dir);

  // atan2f handles orthogonal (pi/2), parallel (0), and antiparallel (pi)
  // nonzero vectors without a special case for a near-zero dot product.
  return atan2f(det_dir, dot_dir); // in radians
}

/**
 * ecm_ecm_interaction
 *
 * Purpose:
 *   Apply spring and damping forces to the moving ECM grid once per main step.
 *
 * Inputs:
 *   - Array3D grid neighbors with positions, velocities and spring stiffness
 *   - Local damping and ECM_ECM_EQUILIBRIUM_DISTANCE
 *
 * Outputs:
 *   - ECM force components fx, fy and fz
 */
FLAMEGPU_AGENT_FUNCTION(ecm_ecm_interaction, flamegpu::MessageArray3D, flamegpu::MessageNone) {
  const uint8_t i = FLAMEGPU->getVariable<uint8_t>("grid_i");
  const uint8_t j = FLAMEGPU->getVariable<uint8_t>("grid_j");
  const uint8_t k = FLAMEGPU->getVariable<uint8_t>("grid_k");
  const float x = FLAMEGPU->getVariable<float>("x");
  const float y = FLAMEGPU->getVariable<float>("y");
  const float z = FLAMEGPU->getVariable<float>("z");
  const float vx = FLAMEGPU->getVariable<float>("vx");
  const float vy = FLAMEGPU->getVariable<float>("vy");
  const float vz = FLAMEGPU->getVariable<float>("vz");
  const float stiffness = FLAMEGPU->getVariable<float>("k_elast");
  const float damping = FLAMEGPU->getVariable<float>("d_dumping");
  const float spacing = FLAMEGPU->environment.getProperty<float>("ECM_ECM_EQUILIBRIUM_DISTANCE");
  float fx = 0.0f, fy = 0.0f, fz = 0.0f;

  for (const auto &message : FLAMEGPU->message_in(i, j, k)) {
    // Exclude the center and any neighbors wrapped across the opposite face.
    const int di = abs(i - message.getVariable<uint8_t>("grid_i"));
    const int dj = abs(j - message.getVariable<uint8_t>("grid_j"));
    const int dk = abs(k - message.getVariable<uint8_t>("grid_k"));
    const int axes = di + dj + dk;
    if (axes == 0 || di > 1 || dj > 1 || dk > 1) continue;

    const float dx = x - message.getVariable<float>("x");
    const float dy = y - message.getVariable<float>("y");
    const float dz = z - message.getVariable<float>("z");
    const float distance = vec3Length(dx, dy, dz);
    const float rest = sqrtf((float)axes) * spacing;
    const float other = message.getVariable<float>("k_elast");
    const float series = stiffness * other / (stiffness + other);
    const float ux = message.getVariable<float>("vx");
    const float uy = message.getVariable<float>("vy");
    const float uz = message.getVariable<float>("vz");
    const float speed = vec3Length(vx, vy, vz) * cosf(getAngleBetweenVec(vx, vy, vz, dx, dy, dz))
                      - vec3Length(ux, uy, uz) * cosf(getAngleBetweenVec(ux, uy, uz, dx, dy, dz));
    const float force = series * (distance - rest) + damping * speed;
    fx -= force * (dx / distance);
    fy -= force * (dy / distance);
    fz -= force * (dz / distance);
  }
  FLAMEGPU->setVariable<float>("fx", fx);
  FLAMEGPU->setVariable<float>("fy", fy);
  FLAMEGPU->setVariable<float>("fz", fz);
  return flamegpu::ALIVE;
}
