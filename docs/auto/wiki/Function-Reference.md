# C++ Function Reference

Generated automatically from Doxygen-style docblocks in `.cpp` files.

**Legend:** 🔸 Purpose  |  ⬇️ Inputs  |  ⬆️ Outputs  |  📝 Notes  |  🔗 Click function names to open source

## 📄 bcorner_move.cpp

### 🔹 [bcorner_move](https://github.com/cborau/cellfoundry/blob/master/bcorner_move.cpp)
**Type:** `agent`  
**Source:** [Open bcorner_move.cpp](https://github.com/cborau/cellfoundry/blob/master/bcorner_move.cpp)

- 🔸 **Purpose:** Synchronize each BCORNER agent position with the current domain boundary coordinates.
- ⬇️ **Inputs:**
  - Agent variable: id
  - Environment properties: COORDS_BOUNDARIES[6]
- ⬆️ **Outputs:**
  - Updated BCORNER position (x, y, z)
- 📝 **Notes:**
  - BCORNER ids 1..8 map to the eight corners of the simulation box.
- - -

## 📄 bcorner_output_location_data.cpp

### 🔹 [bcorner_output_location_data](https://github.com/cborau/cellfoundry/blob/master/bcorner_output_location_data.cpp)
**Type:** `agent`  
**Source:** [Open bcorner_output_location_data.cpp](https://github.com/cborau/cellfoundry/blob/master/bcorner_output_location_data.cpp)

- 🔸 **Purpose:** Publish BCORNER identifiers and coordinates to spatial messages.
- ⬇️ **Inputs:**
  - Agent variables: id, x, y, z
- ⬆️ **Outputs:**
  - MessageSpatial3D payload for downstream consumers
- - -

## 📄 cell_MaxID_update.cpp

### 🔹 [cell_MaxID_update](https://github.com/cborau/cellfoundry/blob/master/cell_MaxID_update.cpp)
**Type:** `agent`  
**Source:** [Open cell_MaxID_update.cpp](https://github.com/cborau/cellfoundry/blob/master/cell_MaxID_update.cpp)

- 🔸 **Purpose:** Synchronize the agent's max_global_cell_id variable with the environment macro property.
- ⬇️ **Inputs:**
  - Environment macro property: MACRO_MAX_GLOBAL_CELL_ID
- ⬆️ **Outputs:**
  - Updated agent variable: max_global_cell_id
- - -

## 📄 cell_bucket_location_data.cpp

### 🔹 [cell_bucket_location_data](https://github.com/cborau/cellfoundry/blob/master/cell_bucket_location_data.cpp)
**Type:** `agent`  
**Source:** [Open cell_bucket_location_data.cpp](https://github.com/cborau/cellfoundry/blob/master/cell_bucket_location_data.cpp)

- 🔸 **Purpose:** Export CELL state required by bucket-based readers (e.g., focal adhesion updates).
- ⬇️ **Inputs:**
  - CELL variables: id, position, orientation, anchor arrays
- ⬆️ **Outputs:**
  - MessageBucket keyed by CELL id containing anchor geometry and pose
- - -

## 📄 cell_cell_interaction.cpp

### 🔹 [cc_clampf](https://github.com/cborau/cellfoundry/blob/master/cell_cell_interaction.cpp)
**Type:** `helper`  
**Source:** [Open cell_cell_interaction.cpp](https://github.com/cborau/cellfoundry/blob/master/cell_cell_interaction.cpp)

- 🔸 **Purpose:** Clamp a scalar to the closed interval [lo, hi].
- ⬇️ **Inputs:**
  - x: value to clamp
  - lo: lower bound
  - hi: upper bound
- ⬆️ **Outputs:**
  - Returns clamped value
- - -

### 🔹 [cc_normalize3](https://github.com/cborau/cellfoundry/blob/master/cell_cell_interaction.cpp)
**Type:** `helper`  
**Source:** [Open cell_cell_interaction.cpp](https://github.com/cborau/cellfoundry/blob/master/cell_cell_interaction.cpp)

- 🔸 **Purpose:** Normalize a 3D vector in-place; if near-zero, sets a default unit vector.
- ⬇️ **Inputs:**
  - x, y, z: vector components (modified)
- ⬆️ **Outputs:**
  - x, y, z: normalized vector components
- - -

### 🔹 [cell_cell_interaction](https://github.com/cborau/cellfoundry/blob/master/cell_cell_interaction.cpp)
**Type:** `agent`  
**Source:** [Open cell_cell_interaction.cpp](https://github.com/cborau/cellfoundry/blob/master/cell_cell_interaction.cpp)

- 🔸 **Purpose:** Compute short-range CELL-CELL mechanics with strong contact repulsion and weak finite-range adhesion shell (soft cohesion) to promote aggregate compactness while allowing escape under other motility cues.
- ⬇️ **Inputs:**
  - cell_spatial_location_message (spatial neighbors)
  - Environment interaction parameters
- ⬆️ **Outputs:**
  - Per-cell interaction velocity contribution (cc_dv*) [um/s]
- - -

## 📄 cell_contact_stress_update.cpp

### 🔹 [ccs_clampf](https://github.com/cborau/cellfoundry/blob/master/cell_contact_stress_update.cpp)
**Type:** `helper`  
**Source:** [Open cell_contact_stress_update.cpp](https://github.com/cborau/cellfoundry/blob/master/cell_contact_stress_update.cpp)

- 🔸 **Purpose:** Clamps a scalar to the closed interval [lo, hi].
- - -

### 🔹 [ccs_safeInv](https://github.com/cborau/cellfoundry/blob/master/cell_contact_stress_update.cpp)
**Type:** `helper`  
**Source:** [Open cell_contact_stress_update.cpp](https://github.com/cborau/cellfoundry/blob/master/cell_contact_stress_update.cpp)

- 🔸 **Purpose:** Returns 1/x when |x| > eps, otherwise returns 0.
- - -

### 🔹 [ccs_normalize3](https://github.com/cborau/cellfoundry/blob/master/cell_contact_stress_update.cpp)
**Type:** `helper`  
**Source:** [Open cell_contact_stress_update.cpp](https://github.com/cborau/cellfoundry/blob/master/cell_contact_stress_update.cpp)

- 🔸 **Purpose:** Normalizes a 3D vector in-place; if near-zero, sets a default unit vector.
- - -

### 🔹 [ccs_swapf](https://github.com/cborau/cellfoundry/blob/master/cell_contact_stress_update.cpp)
**Type:** `helper`  
**Source:** [Open cell_contact_stress_update.cpp](https://github.com/cborau/cellfoundry/blob/master/cell_contact_stress_update.cpp)

- 🔸 **Purpose:** Swaps two floats by reference.
- - -

### 🔹 [ccs_swap_col3](https://github.com/cborau/cellfoundry/blob/master/cell_contact_stress_update.cpp)
**Type:** `helper`  
**Source:** [Open cell_contact_stress_update.cpp](https://github.com/cborau/cellfoundry/blob/master/cell_contact_stress_update.cpp)

- 🔸 **Purpose:** Swaps two columns of a 3x3 matrix (used for eigenvector column reordering).
- - -

### 🔹 [ccs_eig_sym_3x3](https://github.com/cborau/cellfoundry/blob/master/cell_contact_stress_update.cpp)
**Type:** `helper`  
**Source:** [Open cell_contact_stress_update.cpp](https://github.com/cborau/cellfoundry/blob/master/cell_contact_stress_update.cpp)

- 🔸 **Purpose:** Jacobi eigendecomposition for a real symmetric 3x3 matrix.
- - -

### 🔹 [cell_contact_stress_update](https://github.com/cborau/cellfoundry/blob/master/cell_contact_stress_update.cpp)
**Type:** `agent`  
**Source:** [Open cell_contact_stress_update.cpp](https://github.com/cborau/cellfoundry/blob/master/cell_contact_stress_update.cpp)

- 🔸 **Purpose:** Computes nucleus stress from contact-derived stresslet accumulators
- ⬇️ **Inputs:**
  - cc_S_*, cf_S_*, cl_S_*  (agent variables, written each step)
  - eps_*                   (persistent viscoelastic strain state)
  - nucleus_radius, cell_type, orx/y/z
  - Environment: NUCLEUS_E, NUCLEUS_NU, NUCLEUS_TAU, NUCLEUS_EPS_CLAMP,
- ⬆️ **Outputs:**
  - sig_*        (stress tensor, fresh each step)
  - eps_*        (viscoelastic strain, evolved each step)
  - sig_eig_*    (principal stresses + eigenvectors)
  - eps_eig_*    (principal strains + eigenvectors)
  - orx/y/z      (cell orientation, updated when INCLUDE_ORIENTATION_ALIGN)
- - -

## 📄 cell_cycle.cpp

### 🔹 [vec3Div](https://github.com/cborau/cellfoundry/blob/master/cell_cycle.cpp)
**Type:** `helper`  
**Source:** [Open cell_cycle.cpp](https://github.com/cborau/cellfoundry/blob/master/cell_cycle.cpp)

- 🔸 **Purpose:** Divide a 3D vector (x, y, z) by a scalar divisor in-place.
- ⬇️ **Inputs:**
  - x, y, z: vector components (modified)
  - divisor: scalar value
- ⬆️ **Outputs:**
  - x, y, z: scaled vector components
- - -

### 🔹 [vec3Length](https://github.com/cborau/cellfoundry/blob/master/cell_cycle.cpp)
**Type:** `helper`  
**Source:** [Open cell_cycle.cpp](https://github.com/cborau/cellfoundry/blob/master/cell_cycle.cpp)

- 🔸 **Purpose:** Compute the Euclidean length of a 3D vector (x, y, z).
- ⬇️ **Inputs:**
  - x, y, z: vector components
- ⬆️ **Outputs:**
  - Returns the magnitude of the vector
- - -

### 🔹 [cell_cycle](https://github.com/cborau/cellfoundry/blob/master/cell_cycle.cpp)
**Type:** `agent`  
**Source:** [Open cell_cycle.cpp](https://github.com/cborau/cellfoundry/blob/master/cell_cycle.cpp)

- 🔸 **Purpose:** Agent function for cell cycle progression, division, and death. Handles cell phase transitions, damage accumulation, and division logic.
- ⬇️ **Inputs:**
  - CELL agent variables: id, cell_type, position, orientation, metabolic rates, anchor arrays, etc.
  - Environment properties: cell cycle timings, thresholds, rates
- ⬆️ **Outputs:**
  - Updated cell state variables (phase, clock, damage, division, daughter creation)
- 📝 **Notes:**
  - Dead cells may remain ALIVE for agent purposes if DEAD_CELLS_DISAPPEAR is set.
  - Division logic includes randomization and mass/anchor inheritance.
- - -

## 📄 cell_fnode_remodel.cpp

### 🔹 [cell_fnode_remodel](https://github.com/cborau/cellfoundry/blob/master/cell_fnode_remodel.cpp)
**Type:** `agent`  
**Source:** [Open cell_fnode_remodel.cpp](https://github.com/cborau/cellfoundry/blob/master/cell_fnode_remodel.cpp)

- 🔸 **Purpose:** Probabilistically create a single FNODE around a CELL and request reciprocal parent-link update through environment macros.
- ⬇️ **Inputs:**
  - Nearby FNODE spatial messages (id, x, y, z, connectivity_count)
  - CELL state (position, stress proxy, concentration, dead)
  - Remodeling environment properties and macro properties
- ⬆️ **Outputs:**
  - Optional newborn FNODE via agent output (max 1 per CELL per step)
  - Updated CELL cooldown variable `fnode_birth_cooldown`
- - -

## 📄 cell_fnode_repulsion.cpp

### 🔹 [cell_fnode_repulsion](https://github.com/cborau/cellfoundry/blob/master/cell_fnode_repulsion.cpp)
**Type:** `agent`  
**Source:** [Open cell_fnode_repulsion.cpp](https://github.com/cborau/cellfoundry/blob/master/cell_fnode_repulsion.cpp)

- 🔸 **Purpose:** Prevent CELL centers from approaching FNODE points closer than an exclusion distance by adding a short-range repulsive velocity component.
- ⬇️ **Inputs:**
  - fnode_spatial_location_message (spatial neighbors)
  - Environment interaction parameters
- ⬆️ **Outputs:**
  - Per-cell FNODE interaction velocity contribution (cf_dv*) [um/s]
- - -

## 📄 cell_focad_update.cpp

### 🔹 [cell_focad_update](https://github.com/cborau/cellfoundry/blob/master/cell_focad_update.cpp)
**Type:** `agent`  
**Source:** [Open cell_focad_update.cpp](https://github.com/cborau/cellfoundry/blob/master/cell_focad_update.cpp)

- 🔸 **Purpose:** Accumulates the FOCAD stresslet tensor from focal adhesion anchor forces
- - -

## 📄 cell_lumen_interaction.cpp

### 🔹 [cl_normalize3](https://github.com/cborau/cellfoundry/blob/master/cell_lumen_interaction.cpp)
**Type:** `helper`  
**Source:** [Open cell_lumen_interaction.cpp](https://github.com/cborau/cellfoundry/blob/master/cell_lumen_interaction.cpp)

- 🔸 **Purpose:** Normalize a 3D vector in-place; if near-zero, sets a default unit vector.
- - -

### 🔹 [cell_lumen_interaction](https://github.com/cborau/cellfoundry/blob/master/cell_lumen_interaction.cpp)
**Type:** `agent`  
**Source:** [Open cell_lumen_interaction.cpp](https://github.com/cborau/cellfoundry/blob/master/cell_lumen_interaction.cpp)

- 🔸 **Purpose:** Compute CELL-LUMEN repulsion (Newton's 3rd law pair of lumen_cell_interaction). When a LUMEN droplet overlaps with a cell, the cell is pushed away from the lumen (simulating hydrostatic pressure from the lumen cavity pushing the surrounding cells outward).
- ⬇️ **Inputs:**
  - lumen_spatial_location_message (spatial neighbors)
  - Environment parameters: LUMEN_K_LUMEN_CELL_REPULSION, CELL_D_DUMPING,
- ⬆️ **Outputs:**
  - Per-CELL interaction velocity contribution (cl_dv*) [um/s]
- - -

## 📄 cell_lumen_secretion.cpp

### 🔹 [cls_normalize3](https://github.com/cborau/cellfoundry/blob/master/cell_lumen_secretion.cpp)
**Type:** `helper`  
**Source:** [Open cell_lumen_secretion.cpp](https://github.com/cborau/cellfoundry/blob/master/cell_lumen_secretion.cpp)

- 🔸 **Purpose:** Normalize a 3D vector in-place; if near-zero, sets a default unit vector.
- - -

### 🔹 [cell_lumen_secretion](https://github.com/cborau/cellfoundry/blob/master/cell_lumen_secretion.cpp)
**Type:** `agent`  
**Source:** [Open cell_lumen_secretion.cpp](https://github.com/cborau/cellfoundry/blob/master/cell_lumen_secretion.cpp)

- 🔸 **Purpose:** Each CELL agent stochastically secretes a LUMEN droplet in the direction opposite to its orientation vector (apical side = anti-orientation). The new LUMEN droplet is placed at one contact distance (cell_radius + LUMEN_RADIUS) behind the cell. A per-cell cooldown timer prevents continuous secretion.
- ⬇️ **Inputs:**
  - CELL variables: x, y, z, orx, ory, orz, radius, lumen_secretion_cooldown, dead
  - Environment: TIME_STEP, LUMEN_RADIUS, LUMEN_SECRETION_RATE,
  - MACRO_MAX_GLOBAL_LUMEN_ID for unique id assignment
- ⬆️ **Outputs:**
  - New LUMEN agent (if secretion fires), updated lumen_secretion_cooldown
- - -

## 📄 cell_move.cpp

### 🔹 [cell_move](https://github.com/cborau/cellfoundry/blob/master/cell_move.cpp)
**Type:** `agent`  
**Source:** [Open cell_move.cpp](https://github.com/cborau/cellfoundry/blob/master/cell_move.cpp)

- 🔸 **Purpose:** Update CELL velocity/orientation-driven migration by combining Brownian, chemotactic, chemokinetic and durotactic components, then advance position.
- ⬇️ **Inputs:**
  - CELL kinematic state, stress/strain eigensystem, chemotaxis sensitivities
  - Environment controls for chemotaxis/durotaxis and timestep
- ⬆️ **Outputs:**
  - Updated CELL position, velocity, orientation-aligned motion state
- - -

## 📄 cell_spatial_location_data.cpp

### 🔹 [cell_spatial_location_data](https://github.com/cborau/cellfoundry/blob/master/cell_spatial_location_data.cpp)
**Type:** `agent`  
**Source:** [Open cell_spatial_location_data.cpp](https://github.com/cborau/cellfoundry/blob/master/cell_spatial_location_data.cpp)

- 🔸 **Purpose:** Broadcast CELL kinematics and metabolic parameters over a spatial message list.
- ⬇️ **Inputs:**
  - CELL variables: id, x,y,z, vx,vy,vz
  - Species arrays: k_consumption, k_production, k_reaction, C_sp, M_sp
- ⬆️ **Outputs:**
  - MessageSpatial3D record for nearby agent queries
- - -

## 📄 cell_stress_state_update.cpp

### 🔹 [ccs_clampf](https://github.com/cborau/cellfoundry/blob/master/cell_stress_state_update.cpp)
**Type:** `helper`  
**Source:** [Open cell_stress_state_update.cpp](https://github.com/cborau/cellfoundry/blob/master/cell_stress_state_update.cpp)

- 🔸 **Purpose:** Clamps a scalar to the closed interval [lo, hi].
- - -

### 🔹 [ccs_safeInv](https://github.com/cborau/cellfoundry/blob/master/cell_stress_state_update.cpp)
**Type:** `helper`  
**Source:** [Open cell_stress_state_update.cpp](https://github.com/cborau/cellfoundry/blob/master/cell_stress_state_update.cpp)

- 🔸 **Purpose:** Returns 1/x when |x| > eps, otherwise returns 0.
- - -

### 🔹 [ccs_normalize3](https://github.com/cborau/cellfoundry/blob/master/cell_stress_state_update.cpp)
**Type:** `helper`  
**Source:** [Open cell_stress_state_update.cpp](https://github.com/cborau/cellfoundry/blob/master/cell_stress_state_update.cpp)

- 🔸 **Purpose:** Normalizes a 3D vector in-place; if near-zero, sets a default unit vector.
- - -

### 🔹 [ccs_swapf](https://github.com/cborau/cellfoundry/blob/master/cell_stress_state_update.cpp)
**Type:** `helper`  
**Source:** [Open cell_stress_state_update.cpp](https://github.com/cborau/cellfoundry/blob/master/cell_stress_state_update.cpp)

- 🔸 **Purpose:** Swaps two floats by reference.
- - -

### 🔹 [ccs_swap_col3](https://github.com/cborau/cellfoundry/blob/master/cell_stress_state_update.cpp)
**Type:** `helper`  
**Source:** [Open cell_stress_state_update.cpp](https://github.com/cborau/cellfoundry/blob/master/cell_stress_state_update.cpp)

- 🔸 **Purpose:** Swaps two columns of a 3x3 matrix (used for eigenvector column reordering).
- - -

### 🔹 [ccs_eig_sym_3x3](https://github.com/cborau/cellfoundry/blob/master/cell_stress_state_update.cpp)
**Type:** `helper`  
**Source:** [Open cell_stress_state_update.cpp](https://github.com/cborau/cellfoundry/blob/master/cell_stress_state_update.cpp)

- 🔸 **Purpose:** Jacobi eigendecomposition for a real symmetric 3x3 matrix.
- - -

### 🔹 [cell_stress_state_update](https://github.com/cborau/cellfoundry/blob/master/cell_stress_state_update.cpp)
**Type:** `agent`  
**Source:** [Open cell_stress_state_update.cpp](https://github.com/cborau/cellfoundry/blob/master/cell_stress_state_update.cpp)

- 🔸 **Purpose:** Unified constitutive pipeline for ALL nucleus stress sources.
- ⬇️ **Inputs:**
  - focad_S_*, cc_S_*, cf_S_*, cl_S_*   (agent stresslet accumulators)
  - eps_*                                (persistent viscoelastic strain)
  - nucleus_radius, x, y, z, cell_type, orx/y/z
  - u_ref_x_i/y_i/z_i                   (reference anchor directions, if FA)
  - Environment: NUCLEUS_E, NUCLEUS_NU, NUCLEUS_TAU, NUCLEUS_EPS_CLAMP,
- ⬆️ **Outputs:**
  - sig_*         (stress tensor)
  - eps_*         (updated viscoelastic strain)
  - sig_eig_*     (principal stresses + eigenvectors)
  - eps_eig_*     (principal strains + eigenvectors)
  - orx/y/z       (updated orientation when INCLUDE_ORIENTATION_ALIGN)
  - x_i/y_i/z_i  (anchor positions, when INCLUDE_FOCAL_ADHESIONS)
- - -

## 📄 ecm_Dsp_lumen_update.cpp

### 🔹 [vec3Length_dsp_lumen](https://github.com/cborau/cellfoundry/blob/master/ecm_Dsp_lumen_update.cpp)
**Type:** `helper`  
**Source:** [Open ecm_Dsp_lumen_update.cpp](https://github.com/cborau/cellfoundry/blob/master/ecm_Dsp_lumen_update.cpp)

- 🔸 **Purpose:** vec3Length_dsp_lumen (local helper, avoids name collision)
- - -

### 🔹 [ecm_Dsp_lumen_update](https://github.com/cborau/cellfoundry/blob/master/ecm_Dsp_lumen_update.cpp)
**Type:** `agent`  
**Source:** [Open ecm_Dsp_lumen_update.cpp](https://github.com/cborau/cellfoundry/blob/master/ecm_Dsp_lumen_update.cpp)

- 🔸 **Purpose:** Override the D_sp diffusion coefficient of ECM voxels that contain at least one LUMEN agent. LUMEN represents a liquid void with free diffusion, so if any LUMEN droplet is found within the voxel's equilibrium distance, D_sp is overwritten with LUMEN_DIFFUSION_COEFF_MULTI (the lumen-specific diffusion coefficient) for all species. This runs after ecm_Dsp_update (the fibre-crowding reduction step), replacing its value where lumen is present. Only called when INCLUDE_LUMEN is True.
- ⬇️ **Inputs:**
  - lumen_spatial_location_message (broadcast radius >= ECM_ECM_EQUILIBRIUM_DISTANCE)
  - Environment: ECM_ECM_EQUILIBRIUM_DISTANCE, LUMEN_DIFFUSION_COEFF_MULTI
- ⬆️ **Outputs:**
  - Updated D_sp array per ECM agent (overwritten to lumen value when lumen present)
- - -

## 📄 ecm_Dsp_update.cpp

### 🔹 [vec3CrossProd](https://github.com/cborau/cellfoundry/blob/master/ecm_Dsp_update.cpp)
**Type:** `helper`  
**Source:** [Open ecm_Dsp_update.cpp](https://github.com/cborau/cellfoundry/blob/master/ecm_Dsp_update.cpp)

- 🔸 **Purpose:** Compute the cross product of two 3D vectors and store result in (x, y, z).
- ⬇️ **Inputs:**
  - x1, y1, z1: first vector
  - x2, y2, z2: second vector
- ⬆️ **Outputs:**
  - x, y, z: cross product result (modified)
- - -

### 🔹 [vec3Div](https://github.com/cborau/cellfoundry/blob/master/ecm_Dsp_update.cpp)
**Type:** `helper`  
**Source:** [Open ecm_Dsp_update.cpp](https://github.com/cborau/cellfoundry/blob/master/ecm_Dsp_update.cpp)

- 🔸 **Purpose:** Divide a 3D vector (x, y, z) by a scalar divisor in-place.
- ⬇️ **Inputs:**
  - x, y, z: vector components (modified)
  - divisor: scalar value
- ⬆️ **Outputs:**
  - x, y, z: scaled vector components
- - -

### 🔹 [vec3Length](https://github.com/cborau/cellfoundry/blob/master/ecm_Dsp_update.cpp)
**Type:** `helper`  
**Source:** [Open ecm_Dsp_update.cpp](https://github.com/cborau/cellfoundry/blob/master/ecm_Dsp_update.cpp)

- 🔸 **Purpose:** Compute the Euclidean length of a 3D vector (x, y, z).
- ⬇️ **Inputs:**
  - x, y, z: vector components
- ⬆️ **Outputs:**
  - Returns the magnitude of the vector
- - -

### 🔹 [vec3Normalize](https://github.com/cborau/cellfoundry/blob/master/ecm_Dsp_update.cpp)
**Type:** `helper`  
**Source:** [Open ecm_Dsp_update.cpp](https://github.com/cborau/cellfoundry/blob/master/ecm_Dsp_update.cpp)

- 🔸 **Purpose:** Normalize a 3D vector in-place using its length.
- ⬇️ **Inputs:**
  - x, y, z: vector components (modified)
- ⬆️ **Outputs:**
  - x, y, z: normalized vector components
- - -

### 🔹 [ecm_Dsp_update](https://github.com/cborau/cellfoundry/blob/master/ecm_Dsp_update.cpp)
**Type:** `agent`  
**Source:** [Open ecm_Dsp_update.cpp](https://github.com/cborau/cellfoundry/blob/master/ecm_Dsp_update.cpp)

- 🔸 **Purpose:** Compute local FNODE crowding around each ECM voxel and downscale diffusion coefficients to represent heterogeneous transport in dense regions. Only called if HETEROGENEOUS_DIFFUSION is true in the model config.
- ⬇️ **Inputs:**
  - Spatial FNODE messages around each ECM position
  - Environment controls: equilibrium distance, average voxel density
- ⬆️ **Outputs:**
  - Updated D_sp array per ECM agent
- - -

## 📄 ecm_ecm_interaction.cpp

### 🔹 [vec3CrossProd](https://github.com/cborau/cellfoundry/blob/master/ecm_ecm_interaction.cpp)
**Type:** `helper`  
**Source:** [Open ecm_ecm_interaction.cpp](https://github.com/cborau/cellfoundry/blob/master/ecm_ecm_interaction.cpp)

- 🔸 **Purpose:** Compute the cross product of two 3D vectors and store result in (x, y, z).
- ⬇️ **Inputs:**
  - x1, y1, z1: first vector
  - x2, y2, z2: second vector
- ⬆️ **Outputs:**
  - x, y, z: cross product result (modified)
- - -

### 🔹 [vec3Length](https://github.com/cborau/cellfoundry/blob/master/ecm_ecm_interaction.cpp)
**Type:** `helper`  
**Source:** [Open ecm_ecm_interaction.cpp](https://github.com/cborau/cellfoundry/blob/master/ecm_ecm_interaction.cpp)

- 🔸 **Purpose:** Compute the Euclidean length of a 3D vector (x, y, z).
- ⬇️ **Inputs:**
  - x, y, z: vector components
- ⬆️ **Outputs:**
  - Returns the magnitude of the vector
- - -

### 🔹 [getAngleBetweenVec](https://github.com/cborau/cellfoundry/blob/master/ecm_ecm_interaction.cpp)
**Type:** `helper`  
**Source:** [Open ecm_ecm_interaction.cpp](https://github.com/cborau/cellfoundry/blob/master/ecm_ecm_interaction.cpp)

- 🔸 **Purpose:** Compute the angle (in radians) between two 3D vectors.
- ⬇️ **Inputs:**
  - x1, y1, z1: first vector
  - x2, y2, z2: second vector
- ⬆️ **Outputs:**
  - Returns angle in radians
- - -

### 🔹 [ecm_ecm_interaction](https://github.com/cborau/cellfoundry/blob/master/ecm_ecm_interaction.cpp)
**Type:** `agent`  
**Source:** [Open ecm_ecm_interaction.cpp](https://github.com/cborau/cellfoundry/blob/master/ecm_ecm_interaction.cpp)

- 🔸 **Purpose:** Apply spring and damping forces to the moving ECM grid once per main step.
- ⬇️ **Inputs:**
  - Array3D grid neighbors with positions, velocities and spring stiffness
  - Local damping and ECM_ECM_EQUILIBRIUM_DISTANCE
- ⬆️ **Outputs:**
  - ECM force components fx, fy and fz
- - -

## 📄 ecm_grid_location_data.cpp

### 🔹 [ecm_grid_location_data](https://github.com/cborau/cellfoundry/blob/master/ecm_grid_location_data.cpp)
**Type:** `agent`  
**Source:** [Open ecm_grid_location_data.cpp](https://github.com/cborau/cellfoundry/blob/master/ecm_grid_location_data.cpp)

- 🔸 **Purpose:** Publish ECM voxel-centered state into the Array3D message for neighborhood reads.
- ⬇️ **Inputs:**
  - ECM grid coordinates and linear index
  - Grid position, velocity, stiffness and saturation concentrations
- ⬆️ **Outputs:**
  - MessageArray3D entry indexed by (grid_i, grid_j, grid_k)
- - -

## 📄 ecm_move.cpp

### 🔹 [boundPosition](https://github.com/cborau/cellfoundry/blob/master/ecm_move.cpp)
**Type:** `helper`  
**Source:** [Open ecm_move.cpp](https://github.com/cborau/cellfoundry/blob/master/ecm_move.cpp)

- 🔸 **Purpose:** Clamp ECM agent coordinates against moving boundaries and update per-axis clamp flags when contact conditions are met.
- - -

### 🔹 [ecm_move](https://github.com/cborau/cellfoundry/blob/master/ecm_move.cpp)
**Type:** `agent`  
**Source:** [Open ecm_move.cpp](https://github.com/cborau/cellfoundry/blob/master/ecm_move.cpp)

- 🔸 **Purpose:** Advance ECM agent motion from accumulated forces, then enforce boundary clamping/sliding rules and boundary-driven kinematics.
- ⬇️ **Inputs:**
  - ECM force, velocity, clamp state, and boundary/environment parameters
- ⬆️ **Outputs:**
  - Updated position, velocity, clamp flags, and boundary force channels
- - -

## 📄 ecm_vasc_Csp_update.cpp

### 🔹 [ecm_vasc_Csp_update](https://github.com/cborau/cellfoundry/blob/master/ecm_vasc_Csp_update.cpp)
**Type:** `agent`  
**Source:** [Open ecm_vasc_Csp_update.cpp](https://github.com/cborau/cellfoundry/blob/master/ecm_vasc_Csp_update.cpp)

- 🔸 **Purpose:** For each ECM voxel, find nearby alive VASC nodes (via MessageSpatial3D) and impose a concentration floor: if any VASC neighbour carries a higher per-species concentration than the current ECM value, that value is adopted. This ensures the vascular network acts as a sustained source that diffusion cannot erode below the vessel-supplied level.
- ⬇️ **Inputs:**
  - Agent variables: x, y, z, grid_lin_id, C_sp[N_SPECIES]
  - MessageSpatial3D: vasc_spatial_location_message (dead flag + C_sp per VASC node)
  - Environment macro property: C_SP_MACRO (shared concentration buffer)
- ⬆️ **Outputs:**
  - Updated agent C_sp[N_SPECIES] and cached floors for active diffusion
  - Updated C_SP_MACRO[species][grid_lin_id] (for vascular recruitment)
- 📝 **Notes:**
  - Must run after vasc_spatial_location_data before recruitment and transport.
  - Each ECM agent writes only to its own grid_lin_id slot, so no write conflicts.
- - -

## 📄 fnode_apply_remodel_updates.cpp

### 🔹 [fnode_apply_remodel_updates](https://github.com/cborau/cellfoundry/blob/master/fnode_apply_remodel_updates.cpp)
**Type:** `agent`  
**Source:** [Open fnode_apply_remodel_updates.cpp](https://github.com/cborau/cellfoundry/blob/master/fnode_apply_remodel_updates.cpp)

- 🔸 **Purpose:** Apply remodeling topology updates and optionally remove terminally degraded nodes.
- ⬇️ **Inputs:**
  - FNODE connectivity arrays
  - Spatial FNODE messages (id, x,y,z, closest_fnode_id, second_closest_fnode_id)
- ⬆️ **Outputs:**
  - Updated `linked_nodes` / `equilibrium_distance`
  - Updated `connectivity_count`
  - Returns DEAD when `marked_for_removal` is set
- - -

## 📄 fnode_boundary_interaction.cpp

### 🔹 [fnode_boundary_interaction](https://github.com/cborau/cellfoundry/blob/master/fnode_boundary_interaction.cpp)
**Type:** `agent`  
**Source:** [Open fnode_boundary_interaction.cpp](https://github.com/cborau/cellfoundry/blob/master/fnode_boundary_interaction.cpp)

- 🔸 **Purpose:** Compute boundary reaction forces on FNODE agents near domain boundaries, including optional elastic and damping contributions per face.
- ⬇️ **Inputs:**
  - FNODE position/velocity
  - Boundary coordinates, stiffness/damping, and movement settings
- ⬆️ **Outputs:**
  - boundary_fx, boundary_fy, boundary_fz stored on each FNODE
- - -

## 📄 fnode_bucket_location_data.cpp

### 🔹 [fnode_bucket_location_data](https://github.com/cborau/cellfoundry/blob/master/fnode_bucket_location_data.cpp)
**Type:** `agent`  
**Source:** [Open fnode_bucket_location_data.cpp](https://github.com/cborau/cellfoundry/blob/master/fnode_bucket_location_data.cpp)

- 🔸 **Purpose:** Export FNODE state and connectivity arrays into a bucket message keyed by node id.
- ⬇️ **Inputs:**
  - FNODE kinematics and material parameters
  - Connectivity arrays: linked_nodes, equilibrium_distance
- ⬆️ **Outputs:**
  - MessageBucket record for direct id-based neighbor access
- - -

## 📄 fnode_bucket_location_data_postmove.cpp

### 🔹 [fnode_bucket_location_data_postmove](https://github.com/cborau/cellfoundry/blob/master/fnode_bucket_location_data_postmove.cpp)
**Type:** `agent`  
**Source:** [Open fnode_bucket_location_data_postmove.cpp](https://github.com/cborau/cellfoundry/blob/master/fnode_bucket_location_data_postmove.cpp)

- 🔸 **Purpose:** Broadcast FNODE post-move positions into a dedicated bucket message list. This runs after fnode_move in L8 so that focad_move can read the current-step FNODE position instead of the stale L1 pre-move data.
- 📝 **Notes:**
  - This is a lightweight version of fnode_bucket_location_data that only
  - carries the variables needed by focad_move (position and velocity).
- - -

## 📄 fnode_cell_repulsion.cpp

### 🔹 [fnode_cell_repulsion](https://github.com/cborau/cellfoundry/blob/master/fnode_cell_repulsion.cpp)
**Type:** `agent`  
**Source:** [Open fnode_cell_repulsion.cpp](https://github.com/cborau/cellfoundry/blob/master/fnode_cell_repulsion.cpp)

- 🔸 **Purpose:** Prevent FNODE points from being pushed into CELL centers by adding a short-range repulsive force (Newton-3 counterpart of cell_fnode_repulsion).
- ⬇️ **Inputs:**
  - cell_spatial_location_message (spatial neighbors)
  - Environment interaction parameters (same as cell_fnode_repulsion)
- ⬆️ **Outputs:**
  - Updated FNODE force components (fx, fy, fz) with repulsive contributions added
- - -

## 📄 fnode_fnode_bucket_interaction.cpp

### 🔹 [fnode_fnode_bucket_interaction](https://github.com/cborau/cellfoundry/blob/master/fnode_fnode_bucket_interaction.cpp)
**Type:** `agent`  
**Source:** [Open fnode_fnode_bucket_interaction.cpp](https://github.com/cborau/cellfoundry/blob/master/fnode_fnode_bucket_interaction.cpp)

- 🔸 **Purpose:** Compute spring-damper forces along explicit FNODE connectivity links and accumulate network mechanical metrics (extension/compression/elastic energy).
- ⬇️ **Inputs:**
  - Bucket messages keyed by linked node ids
  - Connectivity arrays and per-link equilibrium distances
- ⬆️ **Outputs:**
  - Updated FNODE force components and mechanical summary variables
- - -

## 📄 fnode_fnode_spatial_interaction.cpp

### 🔹 [fnode_fnode_spatial_interaction](https://github.com/cborau/cellfoundry/blob/master/fnode_fnode_spatial_interaction.cpp)
**Type:** `agent`  
**Source:** [Open fnode_fnode_spatial_interaction.cpp](https://github.com/cborau/cellfoundry/blob/master/fnode_fnode_spatial_interaction.cpp)

- 🔸 **Purpose:** Apply short-range repulsion between nearby FNODE agents to prevent overlap.
- ⬇️ **Inputs:**
  - Spatial FNODE neighbor messages
  - Environment parameters: MAX_SEARCH_RADIUS_FNODES, FIBRE_NODE_REPULSION_K
- ⬆️ **Outputs:**
  - Updated repulsive force components (fx, fy, fz) on each FNODE
- - -

## 📄 fnode_focad_interaction.cpp

### 🔹 [fnode_focad_interaction](https://github.com/cborau/cellfoundry/blob/master/fnode_focad_interaction.cpp)
**Type:** `agent`  
**Source:** [Open fnode_focad_interaction.cpp](https://github.com/cborau/cellfoundry/blob/master/fnode_focad_interaction.cpp)

- 🔸 **Purpose:** Transfer precomputed FOCAD traction forces onto the corresponding FNODE.
- ⬇️ **Inputs:**
  - Spatial FOCAD messages containing force and attachment status
  - FNODE id/position/force state
- ⬆️ **Outputs:**
  - Updated FNODE force components (fx, fy, fz)
- 📝 **Notes:**
  - This function is scheduled after focad_fnode_interaction, which computes
  - and stores the adhesion force on each FOCAD agent.
- - -

## 📄 fnode_move.cpp

### 🔹 [boundPosition](https://github.com/cborau/cellfoundry/blob/master/fnode_move.cpp)
**Type:** `helper`  
**Source:** [Open fnode_move.cpp](https://github.com/cborau/cellfoundry/blob/master/fnode_move.cpp)

- 🔸 **Purpose:** Clamp FNODE coordinates near boundaries and update clamp state flags based on contact and configuration flags.
- - -

### 🔹 [fnode_move](https://github.com/cborau/cellfoundry/blob/master/fnode_move.cpp)
**Type:** `agent`  
**Source:** [Open fnode_move.cpp](https://github.com/cborau/cellfoundry/blob/master/fnode_move.cpp)

- 🔸 **Purpose:** Update FNODE positions/velocities under internal, boundary, and transmitted forces while enforcing clamp and sliding boundary behavior.
- ⬇️ **Inputs:**
  - FNODE force channels (network + boundary), current kinematics, clamp flags
  - Boundary movement/clamping parameters from the environment
- ⬆️ **Outputs:**
  - Updated node kinematics, clamp state, and boundary force contributions
- - -

## 📄 fnode_remodel.cpp

### 🔹 [fnode_remodel](https://github.com/cborau/cellfoundry/blob/master/fnode_remodel.cpp)
**Type:** `agent`  
**Source:** [Open fnode_remodel.cpp](https://github.com/cborau/cellfoundry/blob/master/fnode_remodel.cpp)

- 🔸 **Purpose:** Update FNODE degradation/reinforcement state from nearby CELLs and register removal requests when net degradation reaches 1.
- ⬇️ **Inputs:**
  - CELL spatial messages (x, y, z, dead)
  - FNODE state (degradation, reinforcement, id)
  - Remodeling environment properties and removal macro buffers
- ⬆️ **Outputs:**
  - Updated FNODE `degradation`, `reinforcement`, `marked_for_removal`
- - -

## 📄 fnode_spatial_location_data.cpp

### 🔹 [fnode_spatial_location_data](https://github.com/cborau/cellfoundry/blob/master/fnode_spatial_location_data.cpp)
**Type:** `agent`  
**Source:** [Open fnode_spatial_location_data.cpp](https://github.com/cborau/cellfoundry/blob/master/fnode_spatial_location_data.cpp)

- 🔸 **Purpose:** Broadcast FNODE position for spatial proximity queries.
- ⬇️ **Inputs:**
  - FNODE variables: id, x, y, z
- ⬆️ **Outputs:**
  - MessageSpatial3D payload used by FNODE/FOCAD interaction kernels
- - -

## 📄 fnode_update_links.cpp

### 🔹 [fnode_update_links](https://github.com/cborau/cellfoundry/blob/master/fnode_update_links.cpp)
**Type:** `agent`  
**Source:** [Open fnode_update_links.cpp](https://github.com/cborau/cellfoundry/blob/master/fnode_update_links.cpp)

- 🔸 **Purpose:** Update FNODE link list using bucket messages keyed by linked node id. If a linked node has no bucket message (e.g., removed), clear that link.
- ⬇️ **Inputs:**
  - FNODE bucket messages keyed by id
  - FNODE linked_nodes / equilibrium_distance
- ⬆️ **Outputs:**
  - Updated linked_nodes
  - Updated connectivity_count
- - -

## 📄 focad_anchor_update.cpp

### 🔹 [focad_anchor_update](https://github.com/cborau/cellfoundry/blob/master/focad_anchor_update.cpp)
**Type:** `agent`  
**Source:** [Open focad_anchor_update.cpp](https://github.com/cborau/cellfoundry/blob/master/focad_anchor_update.cpp)

- 🔸 **Purpose:** Re-anchor each FOCAD agent to a CELL nucleus anchor point read from bucket messages keyed by cell_id.
- ⬇️ **Inputs:**
  - MessageBucket from CELL containing nucleus pose and anchor arrays
  - Current FOCAD position and cell association
- ⬆️ **Outputs:**
  - Updated FOCAD nucleus center/orientation and selected anchor (x_i,y_i,z_i)
- 📝 **Notes:**
  - If no fixed anchor_id exists, the closest anchor point is selected each step.
- - -

## 📄 focad_bucket_location_data.cpp

### 🔹 [focad_bucket_location_data](https://github.com/cborau/cellfoundry/blob/master/focad_bucket_location_data.cpp)
**Type:** `agent`  
**Source:** [Open focad_bucket_location_data.cpp](https://github.com/cborau/cellfoundry/blob/master/focad_bucket_location_data.cpp)

- 🔸 **Purpose:** Publish full FOCAD state for bucket-keyed readers (mainly CELL/FOCAD coupling steps).
- ⬇️ **Inputs:**
  - FOCAD identifiers, kinematics, mechanics, lifecycle flags and timers
- ⬆️ **Outputs:**
  - MessageBucket keyed by cell_id with adhesion state and force data
- - -

## 📄 focad_fnode_interaction.cpp

### 🔹 [focad_fnode_interaction](https://github.com/cborau/cellfoundry/blob/master/focad_fnode_interaction.cpp)
**Type:** `agent`  
**Source:** [Open focad_fnode_interaction.cpp](https://github.com/cborau/cellfoundry/blob/master/focad_fnode_interaction.cpp)

- 🔸 **Purpose:** Manage FOCAD-FNODE attachment dynamics and compute traction forces stored on FOCAD for subsequent FNODE-side force transfer.
- ⬇️ **Inputs:**
  - Spatial FNODE messages near each FOCAD
  - FOCAD mechanics/lifecycle state and environment kinetics parameters
- ⬆️ **Outputs:**
  - Updated adhesion attachment state, lifecycle timers/state, and force
- 📝 **Notes:**
  - Scheduled before fnode_focad_interaction so computed traction can be read
  - and applied to the linked FNODE.
- - -

## 📄 focad_move.cpp

### 🔹 [focad_move](https://github.com/cborau/cellfoundry/blob/master/focad_move.cpp)
**Type:** `agent`  
**Source:** [Open focad_move.cpp](https://github.com/cborau/cellfoundry/blob/master/focad_move.cpp)

- 🔸 **Purpose:** Update focal adhesion positions by either following attached FNODEs or executing bounded exploratory motion when detached/inactive.
- ⬇️ **Inputs:**
  - FOCAD state: attachment flags, anchor position, velocity, fnode_id
  - FNODE bucket messages (for attached movement)
  - Domain and adhesion motion constraints from environment
- ⬆️ **Outputs:**
  - Updated FOCAD position/velocity within boundary limits
- - -

## 📄 focad_post_cycle_update.cpp

### 🔹 [focad_post_cycle_update](https://github.com/cborau/cellfoundry/blob/master/focad_post_cycle_update.cpp)
**Type:** `agent`  
**Source:** [Open focad_post_cycle_update.cpp](https://github.com/cborau/cellfoundry/blob/master/focad_post_cycle_update.cpp)

- 🔸 **Purpose:** Update FOCAD anchor association after cell division, switching anchor points between parent and daughter cells. Ensures spatial and orientation variables are updated for correct cell association.
- ⬇️ **Inputs:**
  - FOCAD agent variables: cell_id, anchor_id, spatial coordinates
  - MessageBucket: parent cell state
  - Environment: N_ANCHOR_POINTS
- ⬆️ **Outputs:**
  - Updated anchor_id, spatial variables, cell association
- 📝 **Notes:**
  - Uses a two-pass loop to select the correct target message, avoiding duplicated anchor update code.
  - Pass 0: For parent cell, require just_divided message (ensures correct anchor after division).
  - Pass 1: Fallback, accept any available message if none found in pass 0.
- - -

## 📄 focad_spatial_location_data.cpp

### 🔹 [focad_spatial_location_data](https://github.com/cborau/cellfoundry/blob/master/focad_spatial_location_data.cpp)
**Type:** `agent`  
**Source:** [Open focad_spatial_location_data.cpp](https://github.com/cborau/cellfoundry/blob/master/focad_spatial_location_data.cpp)

- 🔸 **Purpose:** Broadcast active adhesion position/force state for local spatial interaction queries.
- ⬇️ **Inputs:**
  - FOCAD variables: id, x,y,z, fx,fy,fz, fnode_id, attached, active
- ⬆️ **Outputs:**
  - MessageSpatial3D payload consumed by FNODE-side force transfer
- - -

## 📄 handy_device_functions_template.cpp

### 🔹 [vec3CrossProd](https://github.com/cborau/cellfoundry/blob/master/handy_device_functions_template.cpp)
**Type:** `helper`  
**Source:** [Open handy_device_functions_template.cpp](https://github.com/cborau/cellfoundry/blob/master/handy_device_functions_template.cpp)

- 🔸 **Purpose:** Provide reusable device-side vector algebra helpers for interaction kernels.
- 📝 **Notes:**
  - This file is a template/reference module and is intended for copy-paste use
  - inside runtime-compiled FLAMEGPU agent function files.
  - vec3CrossProd: compute cross product (x1,y1,z1) x (x2,y2,z2).
- - -

## 📄 lumen_cell_interaction.cpp

### 🔹 [lc_normalize3](https://github.com/cborau/cellfoundry/blob/master/lumen_cell_interaction.cpp)
**Type:** `helper`  
**Source:** [Open lumen_cell_interaction.cpp](https://github.com/cborau/cellfoundry/blob/master/lumen_cell_interaction.cpp)

- 🔸 **Purpose:** Normalize a 3D vector in-place; if near-zero, sets a default unit vector.
- - -

### 🔹 [lumen_cell_interaction](https://github.com/cborau/cellfoundry/blob/master/lumen_cell_interaction.cpp)
**Type:** `agent`  
**Source:** [Open lumen_cell_interaction.cpp](https://github.com/cborau/cellfoundry/blob/master/lumen_cell_interaction.cpp)

- 🔸 **Purpose:** Compute LUMEN-CELL repulsion (hydrostatic pressure effect). When a LUMEN droplet overlaps with a cell, it is pushed away. This is the LUMEN-side reaction; the corresponding CELL-side reaction is handled in cell_lumen_interaction.cpp.
- ⬇️ **Inputs:**
  - cell_spatial_location_message (spatial neighbors)
  - Environment parameters: LUMEN_K_LUMEN_CELL_REPULSION, LUMEN_ETA,
- ⬆️ **Outputs:**
  - Per-LUMEN interaction velocity contribution (lc_dv*) [um/s]
- - -

## 📄 lumen_lumen_interaction.cpp

### 🔹 [ll_normalize3](https://github.com/cborau/cellfoundry/blob/master/lumen_lumen_interaction.cpp)
**Type:** `helper`  
**Source:** [Open lumen_lumen_interaction.cpp](https://github.com/cborau/cellfoundry/blob/master/lumen_lumen_interaction.cpp)

- 🔸 **Purpose:** Normalize a 3D vector in-place; if near-zero, sets a default unit vector.
- - -

### 🔹 [lumen_lumen_interaction](https://github.com/cborau/cellfoundry/blob/master/lumen_lumen_interaction.cpp)
**Type:** `agent`  
**Source:** [Open lumen_lumen_interaction.cpp](https://github.com/cborau/cellfoundry/blob/master/lumen_lumen_interaction.cpp)

- 🔸 **Purpose:** Compute short-range LUMEN-LUMEN mechanics: volume exclusion repulsion at contact and a cohesive adhesion shell beyond contact (surface-tension analogue). This keeps LUMEN droplets together as a coherent liquid mass while preventing overlap.
- ⬇️ **Inputs:**
  - lumen_spatial_location_message (spatial neighbors)
  - Environment parameters: LUMEN_K_LUMEN_LUMEN_REPULSION, LUMEN_K_LUMEN_LUMEN_ADHESION,
- ⬆️ **Outputs:**
  - Per-LUMEN interaction velocity contribution (ll_dv*) [um/s]
- - -

## 📄 lumen_move.cpp

### 🔹 [lumen_move](https://github.com/cborau/cellfoundry/blob/master/lumen_move.cpp)
**Type:** `agent`  
**Source:** [Open lumen_move.cpp](https://github.com/cborau/cellfoundry/blob/master/lumen_move.cpp)

- 🔸 **Purpose:** Advance LUMEN agent position using overdamped dynamics. Combines all interaction velocity contributions (LUMEN-LUMEN and LUMEN-CELL) and integrates position with a forward-Euler step. Resets per-step velocity accumulators to zero after applying them.
- ⬇️ **Inputs:**
  - LUMEN kinematic state, ll_dv*, lc_dv* contributions
  - Environment: TIME_STEP, domain boundary coordinates
- ⬆️ **Outputs:**
  - Updated LUMEN position, velocity; reset interaction velocity accumulators
- - -

## 📄 lumen_spatial_location_data.cpp

### 🔹 [lumen_spatial_location_data](https://github.com/cborau/cellfoundry/blob/master/lumen_spatial_location_data.cpp)
**Type:** `agent`  
**Source:** [Open lumen_spatial_location_data.cpp](https://github.com/cborau/cellfoundry/blob/master/lumen_spatial_location_data.cpp)

- 🔸 **Purpose:** Broadcast LUMEN agent position and radius over a spatial message list so that other agents (LUMEN, CELL, ECM) can query nearby LUMEN droplets.
- ⬇️ **Inputs:**
  - LUMEN variables: id, x, y, z, radius
- ⬆️ **Outputs:**
  - MessageSpatial3D record for nearby agent queries
- - -

## 📄 multiscale_cell_account.cpp

### 🔹 [multiscale_cell_account](https://github.com/cborau/cellfoundry/blob/master/multiscale_cell_account.cpp)
**Type:** `agent`  
**Source:** [Open multiscale_cell_account.cpp](https://github.com/cborau/cellfoundry/blob/master/multiscale_cell_account.cpp)

- 🔸 **Purpose:** Once per main step, apply each live cell's share of extracellular exchange, evaluate its intracellular reactions and store the resulting amounts and concentrations. This kernel runs after `multiscale_ecm_diffusion_commit`.
- ⬇️ **Inputs:**
  - `C_SP_MACRO[i][voxel]` contains the final extracellular concentration for species i.
  - `EXCHANGE_OFFSET[i][voxel]` corrects that endpoint to the mean used for exchange.
  - CELL `exchange_voxel`, `exchange_source[i] = a` [amount/s] and `exchange_loss[i] = b` [volume/s]
  - CELL radius, starting amount `M_sp[i]` and reaction rate `k_reaction[i]` [1/s]
  - Main step duration `TIME_STEP` [s] and secretion policy `DE_NOVO_PRODUCTION[i]`
  - Tracked pools use `EXCHANGE_STOCK` [amount] and `EXCHANGE_TAIL` [s] for time held at the final field.
- ⬆️ **Outputs:**
  - CELL `M_sp[i]` is the final intracellular amount and `C_sp[i] = M_sp[i] / cell volume`.
  - CELL `exchange_error` flags an invalid transfer (3) or reaction result (4).
- 📝 **Notes:**
  - Customize the equations in the marked USER-DEFINED INTRACELLULAR REACTIONS block for your cell types.
  - In `model.py`, set `INIT_CELL_REACTION_RATES` by species and `CELL_REACTION_MULTIPLIER` by cell type.
  - For secretion and uptake kinetics, see `multiscale_cell_exchange` and `multiscale_ecm_diffusion_step`.
- - -

## 📄 multiscale_cell_exchange.cpp

### 🔹 [multiscale_cell_exchange](https://github.com/cborau/cellfoundry/blob/master/multiscale_cell_exchange.cpp)
**Type:** `agent`  
**Source:** [Open multiscale_cell_exchange.cpp](https://github.com/cborau/cellfoundry/blob/master/multiscale_cell_exchange.cpp)

- 🔸 **Purpose:** Once per main step, assign each live CELL to a voxel and describe its net secretion as `a - b*C`. The voxel solves one equation per species and substep, combining the aggregate rates and any finite pools at risk.
- ⬇️ **Inputs:**
  - CELL position, radius, dead flag and intracellular amount `M_sp[i]` for species i
  - CELL rate constants `k_production[i]`, `k_consumption[i]` and `k_reaction[i]` [1/s]
  - Grid message with voxel index `grid_lin_id` and secretion target `C_sp_sat[i]`
  - `ECM_AGENTS_PER_DIR`, `COORDS_BOUNDARIES`, `ECM_VOXEL_VOLUME`, `TIME_STEP` and `DE_NOVO_PRODUCTION[i]`
- ⬆️ **Outputs:**
  - CELL `exchange_voxel`, `exchange_source[i] = a` [amount/s] and `exchange_loss[i] = b` [volume/s]
  - Voxel `C_SP_MACRO[i][voxel] = A = sum(a) / ECM_VOXEL_VOLUME` [concentration/s]
  - Voxel `C_SP_LOSS_MACRO[i][voxel] = B = sum(b) / ECM_VOXEL_VOLUME` [1/s]
  - With correction enabled, `exchange_first` identifies this cell's contiguous records in species order.
  - `EXCHANGE_HEAD` and `EXCHANGE_NEXT` link the records at each voxel. Slot zero ends a list.
  - CELL `exchange_error` flags invalid inputs or insufficient capacity before diffusion starts.
- 📝 **Notes:**
  - For cell volume V, effective production rate p, uptake rate u and target S, `a = V*p*S` and `b = V*(p + u)`.
  - The sums A and B exclude individually tracked pools. Each contribution enters the voxel equation once.
  - Preparation clears the shared sums. Reusing `C_SP_MACRO` for A saves one float per species per voxel.
  - After all species finish, `multiscale_ecm_diffusion_commit` copies the final concentrations into `C_SP_MACRO`.
  - `multiscale_cell_account` reads each tracked pool directly and integrates other rates from mean exposure.
- - -

## 📄 multiscale_ecm_diffusion_commit.cpp

### 🔹 [multiscale_ecm_diffusion_commit](https://github.com/cborau/cellfoundry/blob/master/multiscale_ecm_diffusion_commit.cpp)
**Type:** `agent`  
**Source:** [Open multiscale_ecm_diffusion_commit.cpp](https://github.com/cborau/cellfoundry/blob/master/multiscale_ecm_diffusion_commit.cpp)

- 🔸 **Purpose:** Copy final subcycled ECM concentrations into the shared macro property.
- ⬇️ **Inputs:**
  - Agent grid_lin_id and C_sp after every diffusion group has finished
- ⬆️ **Outputs:**
  - C_SP_MACRO updated for every species at this agent's grid position
- 📝 **Notes:**
  - Runs once per main timestep and restores the concentration buffer before CELL accounting.
- - -

## 📄 multiscale_ecm_diffusion_output.cpp

### 🔹 [multiscale_ecm_diffusion_output](https://github.com/cborau/cellfoundry/blob/master/multiscale_ecm_diffusion_output.cpp)
**Type:** `agent`  
**Source:** [Open multiscale_ecm_diffusion_output.cpp](https://github.com/cborau/cellfoundry/blob/master/multiscale_ecm_diffusion_output.cpp)

- 🔸 **Purpose:** Publish the ECM state needed by the next explicit diffusion substep.
- ⬇️ **Inputs:**
  - Agent grid_i, grid_j, grid_k and spatial position x, y, z
  - Agent concentration C_sp and local diffusion coefficient D_sp
- ⬆️ **Outputs:**
  - One MessageArray3D entry per node for active species, with D_sp only on heterogeneous grids
- 📝 **Notes:**
  - Run before each diffusion update so all agents read the same previous
  - concentration snapshot. Mechanical variables are published separately
  - by ecm_grid_location_data on the main simulation clock.
- - -

## 📄 multiscale_ecm_diffusion_prepare.cpp

### 🔹 [multiscale_ecm_diffusion_prepare](https://github.com/cborau/cellfoundry/blob/master/multiscale_ecm_diffusion_prepare.cpp)
**Type:** `agent`  
**Source:** [Open multiscale_ecm_diffusion_prepare.cpp](https://github.com/cborau/cellfoundry/blob/master/multiscale_ecm_diffusion_prepare.cpp)

- 🔸 **Purpose:** Restore imposed concentrations and prepare the upcoming diffusion substeps.
- ⬇️ **Inputs:**
  - Agent x, y, z, C_sp and diffusion_vascular_floor
  - COORDS_BOUNDARIES and ECM_BOUNDARY_INTERACTION_RADIUS
  - BOUNDARY_CONC_INIT_MULTI and BOUNDARY_CONC_FIXED_MULTI, six face values per species
- ⬆️ **Outputs:**
  - Agent diffusion_boundary: prescribed concentration, or -1 if unconstrained
  - Agent C_sp with vascular floors and prescribed boundary values applied
  - Zeroed exchange buffers when INCLUDE_CELLS is enabled
- 📝 **Notes:**
  - Boundary geometry and sources remain fixed during a diffusion submodel.
  - Cache them once per main timestep. At intersecting faces the maximum
  - prescribed concentration wins.
- - -

## 📄 multiscale_ecm_diffusion_step.cpp

### 🔹 [multiscale_ecm_diffusion_step](https://github.com/cborau/cellfoundry/blob/master/multiscale_ecm_diffusion_step.cpp)
**Type:** `agent`  
**Source:** [Open multiscale_ecm_diffusion_step.cpp](https://github.com/cborau/cellfoundry/blob/master/multiscale_ecm_diffusion_step.cpp)

- 🔸 **Purpose:** Advance the selected species by one fixed explicit diffusion timestep, followed by first-order degradation, optional implicit CELL exchange and prescribed concentration constraints.
- ⬇️ **Inputs:**
  - MessageArray3D: previous substep's ECM positions, C_sp and local D_sp on heterogeneous grids
  - Agent position, grid indices, C_sp, D_sp and cached concentration constraints
  - DIFFUSION_ACTIVE_SPECIES, TIME_STEP_DIFFUSION and ECM_AGENTS_PER_DIR
  - HETEROGENEOUS_DIFFUSION, DIFFUSION_COEFF_MULTI, ECM_DEGRADATION_RATE_MULTI
  - DIFFUSION_CFL_SAFETY
  - Aggregate source in C_SP_MACRO, linear loss in C_SP_LOSS_MACRO and optional finite pool records
  - Planned substeps, residual check interval and tolerances
- ⬆️ **Outputs:**
  - Updated agent C_sp for the active species only
  - diffusion_error: 0 = valid, 1 = invalid data, 2 = unsafe fixed timestep
  - EXCHANGE_OFFSET for aggregate accounting, remaining tracked amounts and flags for early exit
- 📝 **Notes:**
  - A submodel advances all species on the same clock. Missing grid neighbors have
  - zero flux. Symmetric pair coefficients conserve equal-reference-volume
  - mass in the absence of exchange, degradation and imposed concentrations.
  - For finite pools the node limits each cell's net transfer before publishing
  - the new field. All local trials use the same post-diffusion concentration.
- - -

## 📄 multiscale_ecm_velocity_output.cpp

### 🔹 [multiscale_ecm_velocity_output](https://github.com/cborau/cellfoundry/blob/master/multiscale_ecm_velocity_output.cpp)
**Type:** `agent`  
**Source:** [Open multiscale_ecm_velocity_output.cpp](https://github.com/cborau/cellfoundry/blob/master/multiscale_ecm_velocity_output.cpp)

- 🔸 **Purpose:** Publish updated ECM velocities for vascular advection after ECM movement.
- ⬇️ **Inputs:**
  - Agent grid_i, grid_j, grid_k and velocity vx, vy, vz
- ⬆️ **Outputs:**
  - MessageArray3D entry containing vx, vy and vz for vasc_move
- 📝 **Notes:**
  - Runs once per main timestep, outside diffusion submodels. The separate
  - message list avoids writing twice to the original ECM array message in
  - one step, which raises ArrayMessageWriteConflict in the installed rc.5.
- - -

## 📄 vasc_Csp_update.cpp

### 🔹 [vasc_Csp_update](https://github.com/cborau/cellfoundry/blob/master/vasc_Csp_update.cpp)
**Type:** `agent`  
**Source:** [Open vasc_Csp_update.cpp](https://github.com/cborau/cellfoundry/blob/master/vasc_Csp_update.cpp)

- 🔸 **Purpose:** Propagate species concentrations along the vascular tree. Each non-source VASC node looks up all its parents (parent_ids array). As long as at least one parent is alive it inherits the maximum concentration across the live parents per species.  If ALL parents are dead or absent the node is marked dead (dead=1) and its concentration falls to zero, simulating vessel regression when fully disconnected from the source. Source nodes (all parent_ids entries < 0) act as Dirichlet boundaries and keep their initial INIT_VASCULARIZATION_CONCENTRATION_VALS unchanged.
- ⬇️ **Inputs:**
  - Agent variables: dead, parent_ids[MAX_VASC_CONNECTIVITY], C_sp[N_SPECIES]
  - MessageBucket: vasc_bucket_location_message (keyed by global VASC id)
- ⬆️ **Outputs:**
  - Updated agent C_sp[N_SPECIES]
  - Updated agent dead (set to 1 if all parents are dead/absent)
- 📝 **Notes:**
  - Must run after vasc_bucket_location_data so all parent messages are committed.
  - Always returns flamegpu::ALIVE; death is signalled via the dead variable.
- - -

## 📄 vasc_bucket_location_data.cpp

### 🔹 [vasc_bucket_location_data](https://github.com/cborau/cellfoundry/blob/master/vasc_bucket_location_data.cpp)
**Type:** `agent`  
**Source:** [Open vasc_bucket_location_data.cpp](https://github.com/cborau/cellfoundry/blob/master/vasc_bucket_location_data.cpp)

- 🔸 **Purpose:** Broadcast full VASC node state into a MessageBucket keyed by the node's own id.
- ⬇️ **Inputs:**
  - Agent variables: id, x, y, z, parent_ids[MAX_VASC_CONNECTIVITY], dead, C_sp[N_SPECIES], children_ids[MAX_VASC_CONNECTIVITY]
- ⬆️ **Outputs:**
  - MessageBucket entry keyed by id carrying all agent state for peer lookup
- 📝 **Notes:**
  - Must run before vasc_Csp_update so parent messages are available for reading.
- - -

## 📄 vasc_ecm_cell_spawn.cpp

### 🔹 [vasc_ecm_cell_spawn](https://github.com/cborau/cellfoundry/blob/master/vasc_ecm_cell_spawn.cpp)
**Type:** `agent`  
**Source:** [Open vasc_ecm_cell_spawn.cpp](https://github.com/cborau/cellfoundry/blob/master/vasc_ecm_cell_spawn.cpp)

- 🔸 **Purpose:** Template function for VASC-driven cell spawning. Each alive VASC node reads the local ECM species concentration from the shared macro buffer (C_SP_MACRO) and, when a user-defined condition is met, spawns a single new CELL agent at the VASC node position. Spawning rules are currently unknown and are left as clearly marked TODO sections. The template demonstrates how to:
- ⬇️ **Inputs:**
  - Agent variables: dead, x, y, z, id
  - Environment macro property: C_SP_MACRO (shared ECM concentration buffer)
  - Environment properties: ECM_AGENTS_PER_DIR, COORDS_BOUNDARIES, CELL_RADIUS,
- ⬆️ **Outputs:**
  - Optional new CELL agent via agent_out (at most one per VASC node per step)
- 📝 **Notes:**
  - FLAMEGPU2 permits at most one agent_out output per function execution.
  - Use early-exit after the first successful spawn to guarantee this.
  - All TODO markers must be replaced with real rules before production use.
  - To add more cell types, duplicate the corresponding TODO block and adjust
  - the condition and cell_type value.
- - -

## 📄 vasc_move.cpp

### 🔹 [vasc_move](https://github.com/cborau/cellfoundry/blob/master/vasc_move.cpp)
**Type:** `agent`  
**Source:** [Open vasc_move.cpp](https://github.com/cborau/cellfoundry/blob/master/vasc_move.cpp)

- 🔸 **Purpose:** Advect each alive VASC node with the local ECM grid velocity so the vascular network deforms coherently when the simulation boundaries move.
- ⬇️ **Inputs:**
  - Agent variables: dead, x, y, z
  - MessageArray3D: ecm_grid_location_message (vx, vy, vz per grid voxel)
  - Environment properties: TIME_STEP, ECM_AGENTS_PER_DIR[3], COORDS_BOUNDARIES[6]
- ⬆️ **Outputs:**
  - Updated agent x, y, z (new position after advection)
  - Updated agent vx, vy, vz (local ECM velocity, cached for output)
- 📝 **Notes:**
  - Only registered in the model when MOVING_BOUNDARIES is True.
- - -

## 📄 vasc_spatial_location_data.cpp

### 🔹 [vasc_spatial_location_data](https://github.com/cborau/cellfoundry/blob/master/vasc_spatial_location_data.cpp)
**Type:** `agent`  
**Source:** [Open vasc_spatial_location_data.cpp](https://github.com/cborau/cellfoundry/blob/master/vasc_spatial_location_data.cpp)

- 🔸 **Purpose:** Broadcast VASC node position, liveness, and current species concentrations into a MessageSpatial3D, allowing nearby ECM agents to find and read VASC state within a configurable search radius.
- ⬇️ **Inputs:**
  - Agent variables: x, y, z, id, dead, C_sp[N_SPECIES]
- ⬆️ **Outputs:**
  - MessageSpatial3D entry (vasc_spatial_location_message) carrying x, y, z, id, dead, C_sp
- 📝 **Notes:**
  - Must run before ecm_vasc_Csp_update so ECM agents see updated VASC concentrations.
- - -
