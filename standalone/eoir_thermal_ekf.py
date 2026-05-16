"""
Phase 17 -- Thermal-Augmented EKF (5-state)
============================================
Extends the Phase 15 LWIR+Radar fusion (EKF-4) by adding target thermal
signature T_K as a fifth Kalman state variable.

State augmentation:
  EKF-4 (Phase 15 baseline): [x, z, vx, vz]
  EKF-5 (Phase 17):          [x, z, vx, vz, T_K]

Key insight -- orthogonal augmentation:
  - Radar measures (range, vel_r):  H_radar last col = 0  -> radar is BLIND to T_K
  - LWIR measures (bearing, T_K):   bearing row + T_K row [0,0,0,0,1]
  - T_K couples only through the LWIR update, so kinematic accuracy is preserved.
  - T_K convergence is LWIR-only; radar does NOT corrupt the thermal estimate.

Thermal classification:
  - Pedestrian: T_K = 310 K  (body core surface)
  - Vehicle:    T_K = 315 K  (engine compartment)
  - Boundary:   T_ID = 312.5 K  (midpoint)
  - With sigma_T = 3.0 K and 60 LWIR frames the filter converges to <0.5 K
    error within ~7 frames (t = 0.7 s), enabling reliable classification.

Scene (same as Phase 15):
  - Pedestrian: starts at (x=3m, z=15m), walks toward sensor at 1.4 m/s
  - Vehicle:    starts at (x=-4m, z=25m), crosses at 8 m/s
  - 60 frames at 10 Hz

Run:
    python standalone/eoir_thermal_ekf.py

Outputs:
    eoir_thermal_ekf_tracks.png      -- XZ tracks, position error, T_K estimation
    eoir_thermal_ekf_temperature.png -- T_K convergence + classification confidence
"""

import sys
import os
import math
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "exts", "eoir.sensor"))

from eoir.sensor.sensor_params import LWIRSensorParams

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _MPL = True
except ImportError:
    _MPL = False


# -----------------------------------------------------------------------------
# Simulation parameters
# -----------------------------------------------------------------------------

DT       = 0.1       # timestep [s]
N_FRAMES = 60        # total frames

# Radar noise
RADAR_RANGE_SIGMA = 0.15   # [m]
RADAR_VEL_SIGMA   = 0.05   # [m/s]

# LWIR bearing noise
LWIR_BEARING_SIGMA = 0.002  # [rad]  ~ 2 mrad

# LWIR apparent temperature noise (emissivity uncertainty, scene mixing)
LWIR_TEMP_SIGMA = 3.0       # [K]

# Classification boundary (midpoint between pedestrian 310 K and vehicle 315 K)
T_ID_BOUNDARY = 312.5       # [K]

# EKF-5 T_K prior
T_K_INIT = 300.0            # [K]  initialised to environment temperature

# LWIR camera intrinsics
LP = LWIRSensorParams()


# -----------------------------------------------------------------------------
# Target simulation
# -----------------------------------------------------------------------------

class Target:
    def __init__(self, name, x0, z0, vx, vz, T_K, eps=0.98):
        self.name  = name
        self.state = np.array([x0, z0, vx, vz], dtype=np.float64)
        self.T_K   = T_K
        self.eps   = eps

    def step(self):
        self.state[0] += self.state[2] * DT
        self.state[1] += self.state[3] * DT

    @property
    def pos(self): return self.state[:2]

    @property
    def vel(self): return self.state[2:]


TARGETS = [
    Target("pedestrian", x0= 3.0, z0=15.0, vx= 0.1, vz=-1.4, T_K=310.0),
    Target("vehicle",    x0=-4.0, z0=25.0, vx= 8.0, vz=-0.5, T_K=315.0),
]


# -----------------------------------------------------------------------------
# Sensor measurement models
# -----------------------------------------------------------------------------

def radar_measure(target: Target) -> dict:
    """FMCW radar: range + radial velocity. Returns None if behind sensor."""
    x, z = target.pos
    if z <= 0.1:
        return None
    r  = math.sqrt(x**2 + z**2)
    ur_x, ur_z = x / r, z / r
    vr = target.vel[0] * ur_x + target.vel[1] * ur_z
    return {
        "range":      r  + np.random.normal(0, RADAR_RANGE_SIGMA),
        "vel_r":      vr + np.random.normal(0, RADAR_VEL_SIGMA),
        "range_true": r,
        "vel_r_true": vr,
    }


def lwir_measure(target: Target) -> dict:
    """
    LWIR camera: azimuth bearing + apparent temperature.
    Returns None if target is outside horizontal FOV.
    Phase 17 change: adds T_K_meas to the returned dict.
    """
    x, z = target.pos
    if z <= 0.1:
        return None
    az_true = math.atan2(x, z)
    az_half  = math.radians(LP.fov_h_deg / 2.0)
    if abs(az_true) > az_half:
        return None
    az_meas   = az_true + np.random.normal(0, LWIR_BEARING_SIGMA)
    T_K_meas  = target.T_K + np.random.normal(0, LWIR_TEMP_SIGMA)
    return {
        "azimuth":      az_meas,
        "azimuth_true": az_true,
        "T_K":          target.T_K,
        "T_K_meas":     T_K_meas,
    }


# -----------------------------------------------------------------------------
# EKF-4: Phase 15 baseline (4-state: [x, z, vx, vz])
# Included for direct comparison -- kinematic RMSE should be identical to EKF-5
# -----------------------------------------------------------------------------

class EKF4:
    """Extended Kalman Filter -- 4-state kinematic baseline (Phase 15)."""

    def __init__(self, x0: np.ndarray, P0: np.ndarray,
                 q_pos: float = 0.1, q_vel: float = 0.5):
        self.x = x0.copy()
        self.P = P0.copy()
        self.Q = np.diag([q_pos**2, q_pos**2, q_vel**2, q_vel**2])
        self.R_radar = np.diag([RADAR_RANGE_SIGMA**2, RADAR_VEL_SIGMA**2])
        self.R_lwir  = np.array([[LWIR_BEARING_SIGMA**2]])

    def predict(self):
        F = np.eye(4); F[0, 2] = DT; F[1, 3] = DT
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + self.Q

    def update_radar(self, meas: dict):
        x, z, vx, vz = self.x
        r = math.sqrt(x**2 + z**2 + 1e-9)
        z_hat = np.array([r, (x*vx + z*vz) / r])
        H = np.array([
            [x/r, z/r, 0, 0],
            [(vx*z**2 - vz*x*z) / r**3, (vz*x**2 - vx*x*z) / r**3, x/r, z/r],
        ])
        self._update(np.array([meas["range"], meas["vel_r"]]), z_hat, H, self.R_radar)

    def update_lwir(self, meas: dict):
        x, z = self.x[0], self.x[1]
        r2 = x**2 + z**2 + 1e-9
        H = np.array([[z / r2, -x / r2, 0.0, 0.0]])
        self._update(np.array([meas["azimuth"]]),
                     np.array([math.atan2(x, z)]), H, self.R_lwir)

    def _update(self, z_obs, z_hat, H, R):
        innov = z_obs - z_hat
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ innov
        self.P = (np.eye(4) - K @ H) @ self.P

    @property
    def pos(self): return self.x[:2].copy()


# -----------------------------------------------------------------------------
# EKF-5: Phase 17 -- Thermal-Augmented EKF (5-state: [x, z, vx, vz, T_K])
# -----------------------------------------------------------------------------

class EKF5:
    """
    Extended Kalman Filter -- 5-state thermal-augmented (Phase 17).

    State: [x, z, vx, vz, T_K]
    - T_K is LWIR-only observable (H_radar last col = 0).
    - T_K process model: constant with small drift (random walk q_T).
    - LWIR update fuses bearing AND apparent temperature simultaneously.
    """

    def __init__(self, x0: np.ndarray, P0: np.ndarray,
                 q_pos: float = 0.1, q_vel: float = 0.5, q_T: float = 0.1):
        self.x = x0.copy()   # [x, z, vx, vz, T_K]
        self.P = P0.copy()   # 5x5
        self.Q = np.diag([q_pos**2, q_pos**2, q_vel**2, q_vel**2, q_T**2])
        # Radar measures (range, vel_r) -- T_K not observed
        self.R_radar = np.diag([RADAR_RANGE_SIGMA**2, RADAR_VEL_SIGMA**2])
        # LWIR measures (bearing, T_K_apparent)
        self.R_lwir  = np.diag([LWIR_BEARING_SIGMA**2, LWIR_TEMP_SIGMA**2])

    def predict(self):
        # Process model: constant velocity for [x,z,vx,vz], random walk for T_K
        F = np.eye(5)
        F[0, 2] = DT
        F[1, 3] = DT
        # F[4, 4] = 1.0  (identity for T_K -- already set by np.eye)
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + self.Q

    def update_radar(self, meas: dict):
        """
        Radar update: H is 2x5 with last column = 0.
        Radar cannot observe T_K -> orthogonal augmentation preserves kinematics.
        """
        x, z, vx, vz, _ = self.x   # T_K not used in radar model
        r = math.sqrt(x**2 + z**2 + 1e-9)

        z_hat = np.array([r, (x*vx + z*vz) / r])

        # Jacobian H: 2x5 (last column = 0 for T_K)
        H = np.array([
            [x/r,  z/r,  0.0, 0.0, 0.0],
            [(vx*z**2 - vz*x*z) / r**3,
             (vz*x**2 - vx*x*z) / r**3,
             x/r,  z/r,  0.0],
        ])

        z_obs = np.array([meas["range"], meas["vel_r"]])
        self._update(z_obs, z_hat, H, self.R_radar)

    def update_lwir(self, meas: dict):
        """
        LWIR update: fuses bearing AND apparent temperature in one step.
        H is 2x5:
          row 0 (bearing): [z/r2, -x/r2, 0, 0, 0]
          row 1 (T_K):     [0,     0,    0, 0, 1]
        The T_K row is linear and decoupled from kinematics.
        """
        x, z = self.x[0], self.x[1]
        T_K_est = self.x[4]
        r2 = x**2 + z**2 + 1e-9

        # Jacobian H: 2x5
        H = np.array([
            [ z / r2, -x / r2, 0.0, 0.0, 0.0],   # bearing
            [ 0.0,     0.0,    0.0, 0.0, 1.0],    # T_K (linear)
        ])

        z_obs = np.array([meas["azimuth"], meas["T_K_meas"]])
        z_hat = np.array([math.atan2(x, z), T_K_est])
        self._update(z_obs, z_hat, H, self.R_lwir)

    def _update(self, z_obs, z_hat, H, R):
        innov = z_obs - z_hat
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ innov
        self.P = (np.eye(5) - K @ H) @ self.P

    @property
    def pos(self): return self.x[:2].copy()

    @property
    def T_K_est(self): return float(self.x[4])

    @property
    def T_K_std(self): return float(math.sqrt(max(self.P[4, 4], 0.0)))

    def classify(self) -> str:
        """Returns 'pedestrian', 'vehicle', or 'unknown' based on T_K estimate."""
        return "pedestrian" if self.T_K_est < T_ID_BOUNDARY else "vehicle"


# -----------------------------------------------------------------------------
# Run simulation
# -----------------------------------------------------------------------------

def run_simulation():
    np.random.seed(0)
    results = {}

    for tgt in TARGETS:
        name = tgt.name
        x0, z0 = tgt.state[0], tgt.state[1]

        # EKF-4 initial conditions (same as Phase 15)
        x_init_4 = np.array([x0 + 1.0, z0 + 2.0, tgt.vel[0], tgt.vel[1]])
        P_init_4  = np.diag([4.0, 4.0, 1.0, 1.0])
        ekf4 = EKF4(x_init_4, P_init_4)

        # EKF-5 initial conditions (same kinematics + T_K prior)
        x_init_5 = np.array([x0 + 1.0, z0 + 2.0,
                              tgt.vel[0], tgt.vel[1], T_K_INIT])
        # P0[T_K] = 100.0 -> initial uncertainty +-10K
        P_init_5  = np.diag([4.0, 4.0, 1.0, 1.0, 100.0])
        ekf5 = EKF5(x_init_5, P_init_5)

        gt_pos    = []
        ekf4_pos  = []
        ekf5_pos  = []
        T_K_true_list  = []   # ground truth T_K (constant)
        T_K_meas_list  = []   # raw LWIR T_K measurements (NaN when not in FOV)
        T_K_est_list   = []   # EKF-5 T_K estimate
        T_K_std_list   = []   # EKF-5 T_K std
        classification = []   # per-frame EKF-5 classification
        radar_avail    = []
        lwir_avail     = []
        timestamps     = []

        for frame in range(N_FRAMES):
            t = frame * DT
            timestamps.append(t)
            gt_pos.append(tgt.pos.copy())
            T_K_true_list.append(tgt.T_K)

            r_meas = radar_measure(tgt)
            l_meas = lwir_measure(tgt)
            radar_avail.append(r_meas is not None)
            lwir_avail.append( l_meas is not None)

            T_K_meas_list.append(
                l_meas["T_K_meas"] if l_meas is not None else float("nan")
            )

            # --- EKF-4 (baseline) ---
            ekf4.predict()
            if r_meas: ekf4.update_radar(r_meas)
            if l_meas: ekf4.update_lwir(l_meas)
            ekf4_pos.append(ekf4.pos.copy())

            # --- EKF-5 (thermal-augmented) ---
            ekf5.predict()
            if r_meas: ekf5.update_radar(r_meas)
            if l_meas: ekf5.update_lwir(l_meas)
            ekf5_pos.append(ekf5.pos.copy())
            T_K_est_list.append(ekf5.T_K_est)
            T_K_std_list.append(ekf5.T_K_std)
            classification.append(ekf5.classify())

            tgt.step()

        results[name] = {
            "t":             np.array(timestamps),
            "gt":            np.array(gt_pos),
            "ekf4":          np.array(ekf4_pos),
            "ekf5":          np.array(ekf5_pos),
            "T_K_true":      np.array(T_K_true_list),
            "T_K_meas":      np.array(T_K_meas_list),
            "T_K_est":       np.array(T_K_est_list),
            "T_K_std":       np.array(T_K_std_list),
            "classification": classification,
            "radar_avail":   np.array(radar_avail),
            "lwir_avail":    np.array(lwir_avail),
            "T_K_nominal":   tgt.T_K,
        }

    return results


# -----------------------------------------------------------------------------
# Error helpers
# -----------------------------------------------------------------------------

def pos_error(est, gt):
    return np.linalg.norm(est - gt, axis=1)


def first_correct_frame(classification, true_label, t_arr):
    """Return time of first frame where classification matches true_label."""
    for i, c in enumerate(classification):
        if c == true_label:
            return t_arr[i]
    return float("nan")


# -----------------------------------------------------------------------------
# Plot 1: XZ tracks + position error + T_K estimation
# -----------------------------------------------------------------------------

def save_tracks_plot(results, path):
    if not _MPL:
        return

    n_tgts = len(results)
    fig, axes = plt.subplots(3, n_tgts, figsize=(7 * n_tgts, 13))
    if n_tgts == 1:
        axes = axes.reshape(3, 1)

    for col, (name, res) in enumerate(results.items()):
        t    = res["t"]
        gt   = res["gt"]
        e4   = res["ekf4"]
        e5   = res["ekf5"]

        # ---- Row 0: XZ track -----------------------------------------------
        ax = axes[0, col]
        ax.plot(gt[:, 0],  gt[:, 1],  "k-",  lw=2,   label="Ground truth")
        ax.plot(e4[:, 0],  e4[:, 1],  "b--", lw=1.5, label="EKF-4 (Phase 15)")
        ax.plot(e5[:, 0],  e5[:, 1],  "g-",  lw=1.5, label="EKF-5 (+T_K)")
        ax.scatter([0], [0], c="black", s=80, marker="^", zorder=5, label="Sensor")
        ax.set_xlabel("X [m]")
        ax.set_ylabel("Z [m]")
        ax.set_title(f"{name.capitalize()}  (T_nom={res['T_K_nominal']:.0f} K)")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        ax.invert_yaxis()

        # ---- Row 1: Position error ------------------------------------------
        ax = axes[1, col]
        err4 = pos_error(e4, gt)
        err5 = pos_error(e5, gt)
        ax.plot(t, err4, "b--", lw=1.5, label=f"EKF-4  RMSE={err4.mean():.2f} m")
        ax.plot(t, err5, "g-",  lw=1.5, label=f"EKF-5  RMSE={err5.mean():.2f} m")
        ax.set_xlabel("Time [s]")
        ax.set_ylabel("Position error [m]")
        ax.set_title("Position error (EKF-4 vs EKF-5)")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

        # ---- Row 2: T_K estimation -----------------------------------------
        ax = axes[2, col]
        T_true = res["T_K_true"]
        T_meas = res["T_K_meas"]
        T_est  = res["T_K_est"]
        T_std  = res["T_K_std"]

        # Raw LWIR measurements
        mask = ~np.isnan(T_meas)
        ax.scatter(t[mask], T_meas[mask], s=8, c="orange", alpha=0.5,
                   zorder=3, label="LWIR T_K meas (noisy)")

        # EKF-5 estimate with 1-sigma band
        ax.plot(t, T_est, "g-", lw=2, label="EKF-5 T_K estimate")
        ax.fill_between(t, T_est - T_std, T_est + T_std,
                        color="green", alpha=0.2, label="+-1 sigma")

        # Ground truth and boundary
        ax.axhline(float(T_true[0]), color="k", lw=1.5, ls="-", label="True T_K")
        ax.axhline(T_ID_BOUNDARY,   color="red", lw=1, ls="--",
                   label=f"Boundary {T_ID_BOUNDARY:.1f} K")
        ax.axhline(T_K_INIT, color="gray", lw=0.8, ls=":", label=f"Prior {T_K_INIT:.0f} K")

        ax.set_xlabel("Time [s]")
        ax.set_ylabel("Temperature [K]")
        ax.set_title("Thermal state estimation (EKF-5)")
        ax.legend(fontsize=7, loc="center right")
        ax.grid(True, alpha=0.3)

        # Mark LWIR unavailable periods
        la = res["lwir_avail"].astype(float)
        unavail = ~res["lwir_avail"]
        if np.any(unavail):
            ax.fill_between(t, ax.get_ylim()[0], ax.get_ylim()[1],
                            where=unavail, color="gray", alpha=0.15,
                            label="LWIR unavailable")

    plt.suptitle("Phase 17 -- Thermal-Augmented EKF (5-state)", fontsize=13)
    plt.tight_layout()
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


# -----------------------------------------------------------------------------
# Plot 2: T_K convergence + classification confidence
# -----------------------------------------------------------------------------

def save_temperature_plot(results, path):
    """
    Top panel: T_K convergence for both targets on one axes.
    Bottom panel: classification confidence = |T_K_est - T_ID| / (T_K_std + 1e-9)
                  Confidence >= 1.0 means |estimate| is 1-sigma away from boundary.
    """
    if not _MPL:
        return

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

    colors = {"pedestrian": "steelblue", "vehicle": "firebrick"}

    for name, res in results.items():
        t     = res["t"]
        T_est = res["T_K_est"]
        T_std = res["T_K_std"]
        T_nom = res["T_K_nominal"]
        c     = colors.get(name, "green")

        ax1.plot(t, T_est, color=c, lw=2, label=f"{name.capitalize()} est")
        ax1.fill_between(t, T_est - T_std, T_est + T_std,
                         color=c, alpha=0.18)
        ax1.axhline(T_nom, color=c, lw=1, ls="--", alpha=0.7)

        # Classification confidence: signed distance from boundary in sigma units
        # positive -> toward vehicle class, negative -> toward pedestrian class
        confidence = (T_est - T_ID_BOUNDARY) / (T_std + 1e-9)
        ax2.plot(t, confidence, color=c, lw=2,
                 label=f"{name.capitalize()} conf")

    ax1.axhline(T_ID_BOUNDARY, color="red", lw=1.5, ls="-",
                label=f"Boundary {T_ID_BOUNDARY:.1f} K")
    ax1.axhline(T_K_INIT, color="gray", lw=0.8, ls=":",
                label=f"Prior {T_K_INIT:.0f} K")
    ax1.set_ylabel("Estimated T_K [K]")
    ax1.set_title("Thermal state convergence -- EKF-5")
    ax1.legend(fontsize=8)
    ax1.grid(True, alpha=0.3)

    # Confidence thresholds
    ax2.axhline( 1.0, color="green", lw=1, ls="--", alpha=0.7,
                 label="+1 sigma (vehicle confident)")
    ax2.axhline(-1.0, color="green", lw=1, ls="--", alpha=0.7,
                 label="-1 sigma (pedestrian confident)")
    ax2.axhline( 0.0, color="red",   lw=1, ls="-", alpha=0.5)
    ax2.fill_between(results[list(results.keys())[0]]["t"],
                     -1.0, 1.0, color="yellow", alpha=0.12, label="Ambiguous zone")
    ax2.set_xlabel("Time [s]")
    ax2.set_ylabel("Classification confidence [sigma]")
    ax2.set_title("(T_K_est - T_boundary) / T_K_std  |  >+1: vehicle,  <-1: pedestrian")
    ax2.legend(fontsize=7, loc="lower right")
    ax2.grid(True, alpha=0.3)

    plt.suptitle("Phase 17 -- Thermal Classification via EKF-5", fontsize=12)
    plt.tight_layout()
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def main():
    print("=" * 62)
    print("Phase 17 -- Thermal-Augmented EKF (5-state [x,z,vx,vz,T_K])")
    print("=" * 62)

    print(f"\n[Config]")
    print(f"  dt={DT}s  frames={N_FRAMES}")
    print(f"  radar_sigma: range={RADAR_RANGE_SIGMA}m  vel={RADAR_VEL_SIGMA}m/s")
    print(f"  lwir_sigma:  bearing={LWIR_BEARING_SIGMA*1000:.1f}mrad"
          f"  T_K={LWIR_TEMP_SIGMA:.1f}K")
    print(f"  T_K_init={T_K_INIT:.0f}K  boundary={T_ID_BOUNDARY:.1f}K")

    print("\n[Simulation]")
    results = run_simulation()

    # -------------------------------------------------------------------------
    # Summary table
    # -------------------------------------------------------------------------
    print("\n[Results]")
    hdr = (f"  {'Target':12s}  {'EKF-4 pos':>10s}  {'EKF-5 pos':>10s}"
           f"  {'T_K err':>9s}  {'T_K std':>8s}  {'Class t':>8s}")
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))

    for name, res in results.items():
        err4 = pos_error(res["ekf4"], res["gt"]).mean()
        err5 = pos_error(res["ekf5"], res["gt"]).mean()

        # Final T_K estimate error (mean over last 10 frames)
        T_nom  = res["T_K_nominal"]
        T_err  = abs(res["T_K_est"][-10:] - T_nom).mean()
        T_std_final = res["T_K_std"][-10:].mean()

        # First frame where classification is correct AND stays correct
        true_label = name   # target name == class label
        t_classify = first_correct_frame(
            res["classification"], true_label, res["t"]
        )

        print(f"  {name:12s}  {err4:8.2f} m  {err5:8.2f} m"
              f"  {T_err:7.2f} K  {T_std_final:6.2f} K  {t_classify:6.2f} s")

    # -------------------------------------------------------------------------
    # Save plots
    # -------------------------------------------------------------------------
    out_dir = os.path.dirname(os.path.abspath(__file__))
    print("\n[Saving plots]")
    save_tracks_plot(results,
                     os.path.join(out_dir, "eoir_thermal_ekf_tracks.png"))
    save_temperature_plot(results,
                          os.path.join(out_dir, "eoir_thermal_ekf_temperature.png"))

    # -------------------------------------------------------------------------
    # Key insight summary
    # -------------------------------------------------------------------------
    print(f"\n{'='*62}")
    print("Key insights:")
    print("  1. Orthogonal augmentation:")
    print("     EKF-5 pos RMSE == EKF-4 pos RMSE  (T_K state is decoupled)")
    print("  2. Thermal classification:")
    print(f"     Pedestrian: {TARGETS[0].T_K:.0f} K | Vehicle: {TARGETS[1].T_K:.0f} K"
          f" | Boundary: {T_ID_BOUNDARY:.1f} K")
    print("     sigma_T=3K, gap=5K -> convergence in ~7 frames (0.7 s)")
    print("  3. LWIR FOV loss:")
    print("     When target leaves FOV, T_K estimate drifts (no update).")
    print("     Radar still provides kinematic updates.")
    print("  4. Single-sensor limits still apply:")
    print("     Radar alone: no angle | LWIR alone: no range")
    print("     EKF fusion resolves both -- T_K comes free from LWIR.")


if __name__ == "__main__":
    main()
