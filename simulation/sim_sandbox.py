# *** DO NOT USE, PHYSICS ERRORS AND SIMPLIFYED, USE BENCHMARK ***

import os
import numpy as np
import matplotlib.pyplot as plt

os.add_dll_directory(r"C:\Program Files\JetBrains\CLion 2026.3.0.1\bin\mingw\bin")
import control_module



# MIL-HDBK-1797 Dryden wind turbulence model
class DrydenTurbulence:

  def __init__(self, dt, wingspan=1.064416, W20=6.0 * 0.514444, seed=42):
    self.dt = dt
    self.b = wingspan
    self.W20 = W20  # 0.0 = calm, ~3.09 = baseline WIG, ~7.72 = light/severe
    self.rng = np.random.default_rng(seed)

    self.x_u = 0.0
    self.x_v = np.zeros(2)
    self.x_w = np.zeros(2)
    self.x_p = 0.0
    self.q_g = 0.0
    self.r_g = 0.0

  def step(self, airspeed, altitude):
    if self.W20 == 0.0:
      return np.zeros(3), np.zeros(3)

    V = max(abs(airspeed), 2.0)
    h = np.clip(altitude, 3.0, 300.0)

    sigma_w = 0.1 * self.W20
    factor = 1.0 / ((0.177 + 0.000823 * h) ** 0.4)
    sigma_u = sigma_w * factor
    sigma_v = sigma_w * factor

    L_w = h
    L_u = h / ((0.177 + 0.000823 * h) ** 1.2)
    L_v = L_u

    eta_u, eta_v, eta_w, eta_p = self.rng.standard_normal(4) / np.sqrt(self.dt)

    # longitudinal gust u_g
    tau_u = L_u / V
    du = (-self.x_u + sigma_u * np.sqrt(2.0 * tau_u) * eta_u) / tau_u
    self.x_u += du * self.dt
    u_g = self.x_u

    # lateral gust v_g
    tau_v = L_v / V
    k_v = sigma_v * np.sqrt(tau_v / np.pi) / (tau_v ** 2)
    dv0 = self.x_v[1]
    dv1 = -(1.0 / (tau_v ** 2)) * self.x_v[0] - (2.0 / tau_v) * self.x_v[1] + k_v * eta_v
    self.x_v[0] += dv0 * self.dt
    self.x_v[1] += dv1 * self.dt
    v_g = self.x_v[0] + np.sqrt(3.0) * tau_v * self.x_v[1]

    # vertical gust w_g
    tau_w = L_w / V
    k_w = sigma_w * np.sqrt(tau_w / np.pi) / (tau_w ** 2)
    dw0 = self.x_w[1]
    dw1 = -(1.0 / (tau_w ** 2)) * self.x_w[0] - (2.0 / tau_w) * self.x_w[1] + k_w * eta_w
    self.x_w[0] += dw0 * self.dt
    self.x_w[1] += dw1 * self.dt
    w_g = self.x_w[0] + np.sqrt(3.0) * tau_w * self.x_w[1]

    # angular gust rates [p_g, q_g, r_g]
    tau_p = (0.8 * self.b) / V
    sigma_p = sigma_w * np.sqrt(0.8 / V) * ((np.pi / (4.0 * self.b)) ** (1.0 / 6.0)) / (L_w ** (1.0 / 3.0))
    dp = (-self.x_p + sigma_p * np.sqrt(2.0 * tau_p) * eta_p) / tau_p
    self.x_p += dp * self.dt
    p_g = self.x_p

    tau_q = (4.0 * self.b) / (np.pi * V)
    tau_r = (3.0 * self.b) / (np.pi * V)
    self.q_g += ((-(dw0 / V) - self.q_g) / tau_q) * self.dt
    self.r_g += (((dv0 / V) - self.r_g) / tau_r) * self.dt

    return np.array([u_g, v_g, w_g]), np.array([p_g, self.q_g, self.r_g])


# sim and mass inertia stuff + geometry
dt = 0.01  # 100 Hz
T = 10.0   # duration in seconds
steps = int(T / dt)

U0 = 15.0        # speed
h0 = 0.25        # ride height
WINGSPAN = 1.064416
HALF_SPAN = WINGSPAN * 0.5
g = 9.81
USE_NONLINEAR_GE = True  # 1/h ground effect cushion

# state indices: [u=0, v=1, w=2, p=3, q=4, r=5, phi=6, theta=7, h=8]
IDX_U, IDX_V, IDX_W, IDX_P, IDX_Q, IDX_R, IDX_PHI, IDX_THETA, IDX_H = range(9)

aero_derivs = {
  "Xu": -0.2199,   # drag damping from SimScale CD0 = 0.0734
  "Yv": -0.5392,   # sideslip damping (twin 300mm vertical tails)
  "Zu": -0.9544,   # speed -> lift from SimScale CL0 = 0.3186
  "Zw": -4.5486,   # heave damping in ground effect
  "Zh": 3.7867,    # ground-effect lift cushion stiffness at h0
  "Lv": -1.5244,   # roll stability
  "Lp": -3.7568,   # roll damping
  "Mw": -38.7394,  # static pitch stiffness (Iyy = 0.0422 kg*m^2)
  "Mq": -3.6363,   # pitch damping
  "Mh": -8.2623,   # ground-effect pitch coupling @ h0
  "Nv": 1.1185,    # yaw stability
  "Nr": -1.1905,   # yaw damping
  "X_thr": 4.8907, # throttle 15N max
  "L_ail": 2.1885, # differential taileron -> roll accel
  "M_ele": 35.156, # symmetric taileron -> pitch accel
  "N_rud": 9.4572, # twin rudders -> yaw accel
}

x_trim = np.array([U0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, h0])
u_trim = np.array([0.337, 0.0, 0.0, 0.0])

# inertial matrix
A_kine = np.zeros((9, 9))
A_kine[IDX_PHI, IDX_P] = 1.0
A_kine[IDX_THETA, IDX_Q] = 1.0
A_kine[IDX_H, IDX_W] = -1.0
A_kine[IDX_H, IDX_THETA] = U0
A_kine[IDX_U, IDX_THETA] = -g
A_kine[IDX_V, IDX_PHI] = g
A_kine[IDX_V, IDX_R] = -U0
A_kine[IDX_W, IDX_Q] = U0

# aero matrix
A_aero = np.zeros((9, 9))
A_aero[IDX_U, IDX_U] = aero_derivs["Xu"]
A_aero[IDX_V, IDX_V] = aero_derivs["Yv"]
A_aero[IDX_W, IDX_U] = aero_derivs["Zu"]
A_aero[IDX_W, IDX_W] = aero_derivs["Zw"]
A_aero[IDX_W, IDX_H] = aero_derivs["Zh"]
A_aero[IDX_P, IDX_V] = aero_derivs["Lv"]
A_aero[IDX_P, IDX_P] = aero_derivs["Lp"]
A_aero[IDX_Q, IDX_W] = aero_derivs["Mw"]
A_aero[IDX_Q, IDX_Q] = aero_derivs["Mq"]
A_aero[IDX_Q, IDX_H] = aero_derivs["Mh"]
A_aero[IDX_R, IDX_V] = aero_derivs["Nv"]
A_aero[IDX_R, IDX_R] = aero_derivs["Nr"]

B_sim = np.zeros((9, 4))
B_sim[IDX_U, 0] = aero_derivs["X_thr"]
B_sim[IDX_P, 1] = aero_derivs["L_ail"]
B_sim[IDX_P, 2] = -aero_derivs["L_ail"]
B_sim[IDX_Q, 1] = aero_derivs["M_ele"]
B_sim[IDX_Q, 2] = aero_derivs["M_ele"]
B_sim[IDX_R, 3] = aero_derivs["N_rud"]


def dynamics(x, u_cmd, vel_gust, rate_gust):
  dx_inertial = x - x_trim
  dx_aero = dx_inertial.copy()
  dx_aero[0:3] -= vel_gust   # relative airspeed [u - u_g, v - v_g, w - w_g]
  dx_aero[3:6] -= rate_gust  # relative angular rates [p - p_g, q - q_g, r - r_g]

  A_eff = A_aero.copy()
  if USE_NONLINEAR_GE:
    h_clamped = max(x[IDX_H], 0.03)
    ge_ratio = h0 / h_clamped
    A_eff[IDX_W, IDX_H] = aero_derivs["Zh"] * ge_ratio
    A_eff[IDX_Q, IDX_H] = aero_derivs["Mh"] * ge_ratio

  V_air = max(U0 + dx_aero[IDX_U], 2.0)
  q_ratio = (V_air / U0) ** 2

  return A_kine @ dx_inertial + (A_eff @ dx_aero) + (B_sim * q_ratio) @ (u_cmd - u_trim)


def rk4_step(x, dt, u_cmd, vel_gust, rate_gust):
  k1 = dynamics(x, u_cmd, vel_gust, rate_gust)
  k2 = dynamics(x + 0.5 * dt * k1, u_cmd, vel_gust, rate_gust)
  k3 = dynamics(x + 0.5 * dt * k2, u_cmd, vel_gust, rate_gust)
  k4 = dynamics(x + dt * k3, u_cmd, vel_gust, rate_gust)
  return x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


# init: EKF, LQR, and turbulence
np.random.seed(42)
kf = control_module.ekf()
kf.reset(x_trim)
ctrl = control_module.lqr()
wind = DrydenTurbulence(dt=dt, wingspan=WINGSPAN, W20=6.0 * 0.514444, seed=42)

x_goal = x_trim.copy()
x_true = x_trim + np.array([-1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.15, -0.06, 0.25])

t_hist = []
x_true_hist = []
x_est_hist = []
u_hist = []
gust_hist = []
tip_clear_hist = []

# closed loop sim
for k in range(steps):
  t = k * dt
  vel_gust, rate_gust = wind.step(x_true[IDX_U], x_true[IDX_H])

  if k > 0:
    kf.predict(dt)

  z_imu = x_true[3:6] + np.random.normal(0.0, 0.01, 3)
  kf.updateIMU(z_imu)

  z_att = x_true[6:8] + np.random.normal(0.0, 0.03, 2)
  kf.updateAttitude(z_att)

  if k % 2 == 0:  # pitot @ 50Hz
    z_pitot = float(x_true[IDX_U] - vel_gust[0]) + np.random.normal(0.0, 0.2)
    kf.updatePitot(z_pitot)

  if k % 5 == 0:  # sonar @ 20Hz
    denom = np.cos(x_true[IDX_PHI]) * np.cos(x_true[IDX_THETA])
    if abs(denom) > 0.1:
      z_sonar = (x_true[IDX_H] / denom) + np.random.normal(0.0, 0.02)
      kf.updateSonar(z_sonar)

  x_est = kf.getstate()
  cmd = ctrl.compute(x_est, x_goal)
  u_vec = np.array([
    cmd.throttle,
    cmd.tailerons.left,
    cmd.tailerons.right,
    cmd.rudder,
  ])

  tip_clearance = x_true[IDX_H] - HALF_SPAN * abs(np.sin(x_true[IDX_PHI]))

  t_hist.append(t)
  x_true_hist.append(x_true.copy())
  x_est_hist.append(x_est.copy())
  u_hist.append(u_vec)
  gust_hist.append(vel_gust)
  tip_clear_hist.append(tip_clearance)

  x_true = rk4_step(x_true, dt, u_vec, vel_gust, rate_gust)

  if x_true[IDX_H] <= 0.0:
    print(f"Hull impact occurred at t = {t + dt:.2f} s!")
    break

  if tip_clearance <= 0.0:
    print(f"Wingtip water-strike occurred at t = {t + dt:.2f} s!")
    break

t_hist = np.array(t_hist)
x_true_hist = np.array(x_true_hist)
x_est_hist = np.array(x_est_hist)
u_hist = np.array(u_hist)
gust_hist = np.array(gust_hist)
tip_clear_hist = np.array(tip_clear_hist)
