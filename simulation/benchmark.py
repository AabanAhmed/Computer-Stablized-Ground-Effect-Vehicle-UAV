# Aaban Ahmed
# Benchmark python scipy simulation that tests lqr, smc and pid controller over 720 trials total

import os
import time
import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

os.add_dll_directory(r"C:\Program Files\JetBrains\CLion 2026.3.0.1\bin\mingw\bin")
import control_module

# Low-altitude MIL-HDBK-1797 discrete Dryden wind turbulence model.
class DrydenTurbulence:

    def __init__(self, dt: float, wingspan: float = 1.064416, severity: str = "calm_wig", seed: int | None = 42):
        self.dt = dt
        self.b = max(wingspan, 0.5)
        self.rng = np.random.default_rng(seed)

        severity_map = {
            "none": 0.0,
            "calm_wig": 6.0 * 0.514444,   #baseline but still severe
            "light": 15.0 * 0.514444,     #severe
            "moderate": 30.0 * 0.514444,  #NOT USED
        }
        if severity not in severity_map:
            raise ValueError(f"Unknown severity '{severity}'. Choose from {list(severity_map.keys())}.")
        self.W20 = severity_map[severity]

        self.x_u = 0.0
        self.x_v0 = 0.0
        self.x_v1 = 0.0
        self.x_w0 = 0.0
        self.x_w1 = 0.0
        self.x_p = 0.0
        self.q_g = 0.0
        self.r_g = 0.0

    def step(self, airspeed: float, altitude: float) -> tuple[np.ndarray, np.ndarray]:
        if self.W20 == 0.0:
            return np.zeros(3), np.zeros(3)

        V = max(abs(float(airspeed)), 2.0)
        h = np.clip(float(altitude), 3.0, 300.0)

        sigma_w = 0.1 * self.W20
        factor = 1.0 / ((0.177 + 0.000823 * h) ** 0.4)
        sigma_u = sigma_w * factor
        sigma_v = sigma_w * factor

        L_w = h
        L_u = h / ((0.177 + 0.000823 * h) ** 1.2)
        L_v = L_u

        eta_u, eta_v, eta_w, eta_p = self.rng.standard_normal(4) / np.sqrt(self.dt)

        #longitudinal gust u_g
        tau_u = L_u / V
        du = (-self.x_u + sigma_u * np.sqrt(2.0 * tau_u) * eta_u) / tau_u
        self.x_u += du * self.dt
        u_g = self.x_u

        #lateral gust v_g
        tau_v = L_v / V
        k_v = sigma_v * np.sqrt(2.0 / (np.pi * tau_v))
        dv0 = self.x_v1
        dv1 = -(1.0 / (tau_v ** 2)) * self.x_v0 - (2.0 / tau_v) * self.x_v1 + k_v * eta_v
        self.x_v0 += dv0 * self.dt
        self.x_v1 += dv1 * self.dt
        v_g = self.x_v0 + np.sqrt(3.0) * tau_v * self.x_v1

        #vertical gust w_g
        tau_w = L_w / V
        k_w = sigma_w * np.sqrt(2.0 / (np.pi * tau_w))
        dw0 = self.x_w1
        dw1 = -(1.0 / (tau_w ** 2)) * self.x_w0 - (2.0 / tau_w) * self.x_w1 + k_w * eta_w
        self.x_w0 += dw0 * self.dt
        self.x_w1 += dw1 * self.dt
        w_g = self.x_w0 + np.sqrt(3.0) * tau_w * self.x_w1

        #angular gust rates [p_g, q_g, r_g]
        tau_p = (0.8 * self.b) / V
        sigma_p = sigma_w * np.sqrt(0.8 / V) * ((np.pi / (4.0 * self.b)) ** (1.0 / 6.0)) / (L_w ** (1.0 / 3.0))
        dp = (-self.x_p + sigma_p * np.sqrt(2.0 * tau_p) * eta_p) / tau_p
        self.x_p += dp * self.dt
        p_g = self.x_p

        tau_q = (4.0 * self.b) / (np.pi * V)
        tau_r = (3.0 * self.b) / (np.pi * V)
        q_target = -(dw0 / V)
        r_target = (dv0 / V)
        self.q_g += ((q_target - self.q_g) / tau_q) * self.dt
        self.r_g += ((r_target - self.r_g) / tau_r) * self.dt

        return np.array([u_g, v_g, w_g]), np.array([p_g, self.q_g, self.r_g])

#plant & actuator Configuration
dt = 0.01  #100 Hz
T = 10.0   #duration (s)
steps = int(T / dt)

U0 = 15.0        #cruise spd (m/s)
h0 = 0.25        #ride height (m)
WINGSPAN = 1.064416
HALF_SPAN = WINGSPAN * 0.5
g = 9.81
USE_NONLINEAR_GE = True

#actuator bounds
ACTUATOR_LIMITS = {
    "throttle": (0.0, 1.0),         #normalized PWM [0, 1]
    "taileron_rad": (-0.35, 0.35),  #+/- 0.35 rad
    "rudder_rad": (-0.35, 0.35),    #+/- 0.35 rad
}

MC_TRIALS = 120          #120 paired seeds per controller per turbulence regime
MC_BASE_SEED = 10_000
PROGRESS_EVERY = 20
REGIMES = ["calm_wig", "light"]

IDX_U, IDX_V, IDX_W, IDX_P, IDX_Q, IDX_R, IDX_PHI, IDX_THETA, IDX_H = range(9)

aero_derivs = {
    "Xu": -0.2199,
    "Yv": -0.5392,
    "Zu": -0.9544,
    "Zw": -4.5486,
    "Zh": 3.7867,
    "Lv": -1.5244,
    "Lp": -3.7568,
    "Mw": -38.7394,
    "Mq": -3.6363,
    "Mh": -8.2623,
    "Nv": 1.1185,
    "Nr": -1.1905,
    "X_thr": 4.8907,
    "L_ail": 2.1885,
    "M_ele": 35.156,
    "N_rud": 9.4572,
}

x_trim = np.array([U0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, h0])
u_trim = np.array([0.337, 0.0, 0.0, 0.0])

A_kine = np.zeros((9, 9))
A_kine[IDX_PHI, IDX_P] = 1.0
A_kine[IDX_THETA, IDX_Q] = 1.0
A_kine[IDX_H, IDX_W] = -1.0
A_kine[IDX_H, IDX_THETA] = U0
A_kine[IDX_U, IDX_THETA] = -g
A_kine[IDX_V, IDX_PHI] = g
A_kine[IDX_V, IDX_R] = -U0
A_kine[IDX_W, IDX_Q] = U0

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


def dynamics(t, x, u_cmd, vel_gust, rate_gust):
    dx_inertial = x - x_trim
    dx_aero = dx_inertial.copy()
    dx_aero[0:3] -= vel_gust
    dx_aero[3:6] -= rate_gust

    A_eff = A_aero.copy()
    if USE_NONLINEAR_GE:
        h_clamped = max(x[IDX_H], 0.03)
        ge_ratio = h0 / h_clamped
        A_eff[IDX_W, IDX_H] = aero_derivs["Zh"] * ge_ratio
        A_eff[IDX_Q, IDX_H] = aero_derivs["Mh"] * ge_ratio

    V_air = max(U0 + dx_aero[IDX_U], 2.0)
    q_ratio = (V_air / U0) ** 2

    return A_kine @ dx_inertial + (A_eff @ dx_aero) + (B_sim * q_ratio) @ (u_cmd - u_trim)


def make_controllers() -> list[tuple[str, object]]:
    return [
        ("Gain-Scheduled LQR", control_module.lqr()),
        ("Cascaded PID", control_module.pid(dt=dt, u_trim=u_trim.item(0))),
        ("Sliding Mode (SMC)", control_module.smc(U0=U0, u_trim=u_trim.item(0))),
    ]


#impact check
def run_trial(name: str, ctrl, severity: str, seed: int) -> dict:
    sensor_rng = np.random.default_rng(seed)
    wind = DrydenTurbulence(dt=dt, wingspan=WINGSPAN, severity=severity, seed=seed + 1_000_003)

    kf = control_module.ekf()
    kf.reset(x_trim)

    x_goal = x_trim.copy()
    x_true = x_trim + np.array([-0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.08, -0.02, 0.10])
    u_vec = u_trim.copy()

    t_hist = np.zeros(steps)
    x_true_hist = np.zeros((steps, 9))
    u_hist = np.zeros((steps, 4))
    tip_clear_hist = np.zeros(steps)

    status = "OK"
    failure_mode = "NONE"
    valid_steps = steps

    for k in range(steps):
        t = k * dt
        t_hist[k] = t

        vel_gust, rate_gust = wind.step(airspeed=x_true[IDX_U], altitude=x_true[IDX_H])

        if k > 0:
            kf.predict(dt)

        z_imu = x_true[3:6] + sensor_rng.normal(0.0, 0.01, 3)
        kf.updateIMU(z_imu)

        z_att = x_true[6:8] + sensor_rng.normal(0.0, 0.003, 2)
        kf.updateAttitude(z_att)

        if k % 2 == 0:
            z_pitot = float(x_true[IDX_U] - vel_gust.item(0)) + sensor_rng.normal(0.0, 0.2)
            kf.updatePitot(z_pitot)

        if k % 5 == 0:
            denom = np.cos(x_true[IDX_PHI]) * np.cos(x_true[IDX_THETA])
            if abs(denom) > 0.1:
                z_sonar = (x_true[IDX_H] / denom) + sensor_rng.normal(0.0, 0.02)
                kf.updateSonar(z_sonar)

        x_est = kf.getstate()
        cmd = ctrl.compute(x_est, x_goal)
        u_vec = np.array([
            cmd.throttle,
            cmd.tailerons.left,
            cmd.tailerons.right,
            cmd.rudder,
        ])

        sol = solve_ivp(
            dynamics, [t, t + dt], x_true,
            args=(u_vec, vel_gust, rate_gust),
            method="RK45"
        )
        x_true = sol.y[:, -1]

        tip_clearance = x_true[IDX_H] - HALF_SPAN * abs(np.sin(x_true[IDX_PHI]))

        x_true_hist[k] = x_true
        u_hist[k] = u_vec
        tip_clear_hist[k] = tip_clearance

        if x_true[IDX_H] <= 0.0:
            status = f"HULL IMPACT @ {t + dt:.2f}s"
            failure_mode = "HULL_IMPACT"
            valid_steps = k + 1
            break

        if tip_clearance <= 0.0:
            status = f"TIP STRIKE @ {t + dt:.2f}s"
            failure_mode = "TIP_STRIKE"
            valid_steps = k + 1
            break

    t_hist = t_hist[:valid_steps]
    x_true_hist = x_true_hist[:valid_steps]
    u_hist = u_hist[:valid_steps]
    tip_clear_hist = tip_clear_hist[:valid_steps]

    elapsed_time = valid_steps * dt

    #post transient window
    eval_start = int(2.0 / dt) if valid_steps > int(2.5 / dt) else 0
    h_err = x_true_hist[eval_start:, IDX_H] - h0
    u_err = x_true_hist[eval_start:, IDX_U] - U0
    att_err = x_true_hist[eval_start:, [IDX_PHI, IDX_THETA]]

    h_rmse = float(np.sqrt(np.mean(h_err ** 2)))
    u_rmse = float(np.sqrt(np.mean(u_err ** 2)))
    att_rmse_deg = float(np.rad2deg(np.sqrt(np.mean(att_err ** 2))))
    min_tip_clear = float(np.min(tip_clear_hist))

    #int ||u - u_trim||^2 dt
    du_sq = np.sum((u_hist - u_trim) ** 2, axis=1)
    if valid_steps > 1:
        t_axis = t_hist + dt
        control_effort = float(np.trapezoid(du_sq, t_axis))
    else:
        control_effort = float(du_sq[0] * dt)

    return {
        "name": name,
        "seed": seed,
        "status": status,
        "failure_mode": failure_mode,
        "elapsed_time": elapsed_time,
        "t": t_hist,
        "x": x_true_hist,
        "u": u_hist,
        "tip_clear": tip_clear_hist,
        "h_rmse": h_rmse,
        "u_rmse": u_rmse,
        "att_rmse_deg": att_rmse_deg,
        "min_tip_clear": min_tip_clear,
        "control_effort": control_effort,
    }



#stress test
def run_monte_carlo(
        n_trials: int = MC_TRIALS,
        base_seed: int = MC_BASE_SEED,
        regimes: list[str] = REGIMES,
        progress_every: int = PROGRESS_EVERY,
) -> dict:
    ctrl_names = [name for name, _ in make_controllers()]
    mc_data: dict[str, dict[str, list[dict]]] = {
        reg: {cname: [] for cname in ctrl_names} for reg in regimes
    }

    for reg in regimes:
        t_reg_start = time.perf_counter()
        print(f"\n[MC] Starting regime '{reg}' ({n_trials} paired seeds x {len(ctrl_names)} controllers)...", flush=True)
        for i in range(n_trials):
            trial_seed = base_seed + i
            for cname, ctrl in make_controllers():
                mc_data[reg][cname].append(run_trial(cname, ctrl, severity=reg, seed=trial_seed))

            completed = i + 1
            if progress_every > 0 and (completed % progress_every == 0 or completed == n_trials):
                elapsed = time.perf_counter() - t_reg_start
                rate = completed / max(elapsed, 1e-6)
                eta = (n_trials - completed) / max(rate, 1e-6)
                surv_summary = ", ".join(
                    f"{cname}={100.0 * np.mean([r['status'] == 'OK' for r in mc_data[reg][cname]]):.0f}%"
                    for cname in ctrl_names
                )
                print(
                    f"  [{reg}] Progress: {completed}/{n_trials} trials ({100.0 * completed / n_trials:.0f}%) "
                    f"| Elapsed: {elapsed:.1f}s | ETA: {eta:.1f}s | Surv: {surv_summary}",
                    flush=True,
                )

    return mc_data


def summarize_regime(reg: str, regime_results: dict[str, list[dict]]) -> list[dict]:
    summary_rows = []
    for cname, trials in regime_results.items():
        n = len(trials)
        no_tip_strike_pct = 100.0 * np.mean([tr["failure_mode"] != "TIP_STRIKE" for tr in trials])
        survival_pct = 100.0 * np.mean([tr["status"] == "OK" for tr in trials])
        mean_flight_time = float(np.mean([tr["elapsed_time"] for tr in trials]))

        #condition RMSE, min tip clearance and control effort for on surviving trials
        surv_trials = [tr for tr in trials if tr["status"] == "OK"]
        n_surv = len(surv_trials)

        if n_surv > 0:
            surv_h_rmses = np.array([tr["h_rmse"] for tr in surv_trials])
            surv_tip_clears = np.array([tr["min_tip_clear"] for tr in surv_trials])
            surv_efforts = np.array([tr["control_effort"] for tr in surv_trials])

            h_rmse_mean = float(np.mean(surv_h_rmses))
            h_rmse_std = float(np.std(surv_h_rmses, ddof=1)) if n_surv > 1 else 0.0
            tip_clear_mean = float(np.mean(surv_tip_clears))
            tip_clear_std = float(np.std(surv_tip_clears, ddof=1)) if n_surv > 1 else 0.0
            effort_mean = float(np.mean(surv_efforts))
            effort_std = float(np.std(surv_efforts, ddof=1)) if n_surv > 1 else 0.0
        else:
            h_rmse_mean = float("nan")
            h_rmse_std = float("nan")
            tip_clear_mean = float("nan")
            tip_clear_std = float("nan")
            effort_mean = float("nan")
            effort_std = float("nan")

        summary_rows.append({
            "regime": reg,
            "controller": cname,
            "n": n,
            "n_surv": n_surv,
            "no_tip_strike_pct": float(no_tip_strike_pct),
            "survival_pct": float(survival_pct),
            "mean_flight_time": mean_flight_time,
            "h_rmse_mean": h_rmse_mean,
            "h_rmse_std": h_rmse_std,
            "tip_clear_mean": tip_clear_mean,
            "tip_clear_std": tip_clear_std,
            "effort_mean": effort_mean,
            "effort_std": effort_std,
        })
    return summary_rows


mc_results = run_monte_carlo(
    n_trials=MC_TRIALS,
    base_seed=MC_BASE_SEED,
    regimes=REGIMES,
    progress_every=PROGRESS_EVERY,
)

print(
    f"\nActuator Bounds (C++ control_module): "
    f"Throttle={ACTUATOR_LIMITS['throttle']}, "
    f"Tailerons={ACTUATOR_LIMITS['taileron_rad']} rad (+/-20.05 deg), "
    f"Rudder={ACTUATOR_LIMITS['rudder_rad']} rad (+/-20.05 deg)"
)

for reg in REGIMES:
    rows = summarize_regime(reg, mc_results[reg])
    header = (
        f"{'Controller':<20} | {'Tip Surv %':<10} | {'Full Surv %':<11} | {'Mean Time':<9} | "
        f"{'Surv h RMSE (m)':<18} | {'Surv Min Tip (m)':<18} | {'Surv Effort (int ||du||^2 dt)':<29}"
    )
    print("\n" + "=" * len(header))
    print(f"MONTE CARLO STRESS TEST (N={MC_TRIALS} seeds, Regime='{reg}', Nonlinear GE={USE_NONLINEAR_GE})")
    print("=" * len(header))
    print(header)
    print("-" * len(header))
    for r in rows:
        if r["n_surv"] > 0:
            h_str = f"{r['h_rmse_mean']:.4f} +/- {r['h_rmse_std']:.4f}"
            tc_str = f"{r['tip_clear_mean']:.4f} +/- {r['tip_clear_std']:.4f}"
            e_str = f"{r['effort_mean']:.4f} +/- {r['effort_std']:.4f}"
        else:
            h_str = "N/A (0% surv)"
            tc_str = "N/A (0% surv)"
            e_str = "N/A (0% surv)"

        print(
            f"{r['controller']:<20} | {r['no_tip_strike_pct']:<9.1f}% | {r['survival_pct']:<10.1f}% | "
            f"{r['mean_flight_time']:<8.2f}s | {h_str:<18} | {tc_str:<18} | {e_str:<29}"
        )
    print("=" * len(header))

#surving sim plots
ctrl_names = [name for name, _ in make_controllers()]
colors = ["tab:blue", "tab:orange", "tab:green"]

fig, axes = plt.subplots(len(REGIMES), 4, figsize=(18, 4.8 * len(REGIMES)), squeeze=False)

for row_idx, reg in enumerate(REGIMES):
    rows = summarize_regime(reg, mc_results[reg])

    #Wingtip-Strike Survival Rate (%) and Full Water-Clearance Survival (%)
    ax_surv = axes[row_idx, 0]
    x_pos = np.arange(len(ctrl_names))
    width = 0.36
    tip_vals = [r["no_tip_strike_pct"] for r in rows]
    full_vals = [r["survival_pct"] for r in rows]
    b1 = ax_surv.bar(x_pos - width / 2, tip_vals, width, label="No Tip Strike (%)", color=colors, alpha=0.9)
    b2 = ax_surv.bar(
        x_pos + width / 2, full_vals, width,
        label="Full 10s Survival (%)", color=colors, alpha=0.45, hatch="//", edgecolor="black"
    )
    ax_surv.set_ylim(0, 114)
    ax_surv.set_xticks(x_pos)
    ax_surv.set_xticklabels(ctrl_names, rotation=12, ha="right")
    ax_surv.set_ylabel("Survival Rate (%)")
    ax_surv.set_title(f"[{reg}] Survival Rates (N={MC_TRIALS})")
    ax_surv.legend(loc="lower right", fontsize=8)
    ax_surv.grid(True, axis="y", linestyle="--", alpha=0.5)
    for bar in b1:
        h_val = bar.get_height()
        ax_surv.text(bar.get_x() + bar.get_width() / 2, h_val + 1.5, f"{h_val:.0f}%", ha="center", va="bottom", fontsize=8)

    #Post-Transient Ride-Height RMSE
    ax_h = axes[row_idx, 1]
    h_data = [
        np.array([tr["h_rmse"] for tr in mc_results[reg][cname] if tr["status"] == "OK"])
        for cname in ctrl_names
    ]
    valid_h = [d if len(d) > 0 else np.array([np.nan]) for d in h_data]
    bp_h = ax_h.boxplot(valid_h, tick_labels=ctrl_names, patch_artist=True, showfliers=False)
    for patch, c in zip(bp_h["boxes"], colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.55)
    ax_h.tick_params(axis="x", rotation=12)
    ax_h.set_ylabel("Ride-Height RMSE (m)")
    ax_h.set_title(f"[{reg}] Ride-Height RMSE (Surviving)")
    ax_h.grid(True, axis="y", linestyle="--", alpha=0.5)

    #Minimum Wingtip Clearance
    ax_tc = axes[row_idx, 2]
    tc_data = [
        np.array([tr["min_tip_clear"] for tr in mc_results[reg][cname] if tr["status"] == "OK"])
        for cname in ctrl_names
    ]
    valid_tc = [d if len(d) > 0 else np.array([np.nan]) for d in tc_data]
    bp_tc = ax_tc.boxplot(valid_tc, tick_labels=ctrl_names, patch_artist=True, showfliers=False)
    for patch, c in zip(bp_tc["boxes"], colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.55)
    ax_tc.axhline(0.0, color="red", linestyle="--", linewidth=1.0)
    ax_tc.tick_params(axis="x", rotation=12)
    ax_tc.set_ylabel("Min Tip Clearance (m)")
    ax_tc.set_title(f"[{reg}] Min Tip Clearance (Surviving)")
    ax_tc.grid(True, axis="y", linestyle="--", alpha=0.5)

    #Total Control Effort
    ax_e = axes[row_idx, 3]
    e_data = [
        np.array([tr["control_effort"] for tr in mc_results[reg][cname] if tr["status"] == "OK"])
        for cname in ctrl_names
    ]
    valid_e = [d if len(d) > 0 else np.array([np.nan]) for d in e_data]
    bp_e = ax_e.boxplot(valid_e, tick_labels=ctrl_names, patch_artist=True, showfliers=False)
    for patch, c in zip(bp_e["boxes"], colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.55)
    ax_e.tick_params(axis="x", rotation=12)
    ax_e.set_ylabel(r"$\int_0^{10} \|u - u_{\mathrm{trim}}\|^2\,dt$")
    ax_e.set_title(f"[{reg}] Control Effort (Surviving)")
    ax_e.grid(True, axis="y", linestyle="--", alpha=0.5)

plt.tight_layout()
plt.show()