# Computer-Stablized-Ground-Effect-Vehicle-UAV

**Author:** Aaban Ahmed

A 9-DOF flight simulation, CAD, state estimator, and control law for a small Wing-in-Ground (WIG) UAV cruising at low altitude over water (`U0 = 15 m/s`, `h0 = 0.25 m`, `wingspan = 1.064 m`). Estimation and control law are implemented in C++17 (`Eigen`) and exposed to Python via `pybind11` for Monte Carlo testing under MIL-HDBK-1797 Dryden wind turbulence.

## Overview
* **9-State Nonlinear Model:** `[u, v, w, p, q, r, phi, theta, h]`
* **Aerodynamics:** aerodynamic and mass inertia coefficents from Fusion 360 CAD and SimScale CFD (`CD0 = 0.0734`, `CL0 = 0.3186`, `Iyy = 0.0422 kg·m²`).
* **Ground Effect Coupling:** Models inverse-height (`h0 / h`) lift cushion stiffness (`Zh`) and pitch-down coupling (`Mh`) close to the water surface, and dynamic pressure scaling `(V_air / U0)^2`.
* **Actuators:** Throttle (`[0, 1]`), differential/symmetric split tailerons (`±25°`), and dual vertical tail rudders (`±25°`).

### Extended Kalman Filter: src/ekf.h
* 9 state
  * 100Hz IMU (p, q, r)
  * 50Hz pitot tube
  * 20Hz sonar
  * Uses the Joseph form covariance update for numerical stability.

### 3. Flight Controllers (`src/lqr.h`, `src/pid.h`, `src/smc.h`)
* **Gain-Scheduled LQR + Integral Action (`lqr.h`):** Solves the Discrete-time Algebraic Riccati Equation (DARE) offline across a `4×4` speed (`10–25 m/s`) and height (`0.15–1.00 m`) grid, bilinearly interpolating feedback gains `K` and trim throttle in real time with clamped altitude/roll integrators.
* **Cascaded PID (`pid.h`):** Outer altitude loop generating pitch commands for the inner symmetric taileron loop, paired with a speed PI throttle loop, differential taileron roll PID, and roll-rate-damped rudder coordination.
* **Sliding Mode Control (`smc.h`):** Nonlinear equivalent control + `tanh` boundary-layer switching across throttle, coupled heave-pitch tailerons, roll tailerons, and yaw-roll rudder channels.

---
