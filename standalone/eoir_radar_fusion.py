"""
Phase 15 -- LWIR + Radar Sensor Fusion (EKF)
=============================================
Demonstrates why NEITHER sensor alone can localise a target,
and how EKF fusion of both gives a complete solution.

Sensor complementarity:
  Radar (FMCW)  : range r [m] + radial velocity v_r [m/s]  -- NO angle
  LWIR camera   : bearing (az, el) from hot-blob centroid  -- NO range
  Fused (EKF)   : full 2D state [x, y, vx, vy] + thermal signature T [K]

Scene:
  - Sensor at origin, looking in +Z direction
  - Pedestrian: starts at (x=3m, z=15m), walks toward sensor at 1.4 m/s
  - Vehicle:    starts at (x=-4m, z=25m), crosses at 8 m/s
  - 60 frames at 10 Hz (6 seconds)

Run:
    python standalone/eoir_radar_fusion.py

Outputs:
    eoir_radar_fusion_tracks.png   -- XZ plane tracks + error
    eoir_radar_fusion_timeline.png -- per-sensor observability timeline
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


# ─────────────────────────────────────────────────────────────────────────────
# Simulation parameters
# ─────────────────────────────────────────────────────────────────────────────

DT        = 0.1        # timestep [s]
N_FRAMES  = 60         # total frames
SENSOR_POS = np.array([0.0, 0.0])   # sensor at origin (XZ plane)

# Radar noise
RADAR_RANGE_SIGMA = 0.15   # [m]
RADAR_VEL_SIGMA   = 0.05   # [m/s]

# LWIR bearing noise
LWIR_BEARING_SIGMA = 0.002  # [rad]  ~ 2 mrad (~= 1 pixel @ f=500px focal len)

# LWIR camera intrinsics (used for bearing extraction)
LP = LWIRSensorParams()


# ─────────────────────────────────────────────────────────────────────────────
# Target simulation
# ─────────────────────────────────────────────────────────────────────────────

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


# ─────────────────────────────────────────────────────────────────────────────
# Sensor measurement models
# ─────────────────────────────────────────────────────────────────────────────

def radar_measure(target: Target) -> dict:
    """
    FMCW radar measurement: range + radial velocity.
    Returns None if target is behind sensor (z <= 0).
    """
    x, z = target.pos
    if z <= 0.1:
        return None
    r    = math.sqrt(x**2 + z**2)
    # Radial unit vector from sensor to target
    ur_x, ur_z = x / r, z / r
    vr   = target.vel[0] * ur_x + target.vel[1] * ur_z   # radial velocity
    # Add noise
    r_meas  = r  + np.random.normal(0, RADAR_RANGE_SIGMA)
    vr_meas = vr + np.random.normal(0, RADAR_VEL_SIGMA)
    return {"range": r_meas, "vel_r": vr_meas, "range_true": r, "vel_r_true": vr}


def lwir_measure(target: Target) -> dict:
    """
    LWIR camera measurement: azimuth bearing from hot-blob centroid.
    Returns None if target is not in FOV.
    """
    x, z = target.pos
    if z <= 0.1:
        return None
    # Azimuth angle from sensor forward (+Z axis)
    az_true = math.atan2(x, z)   # [rad], positive = right
    # FOV check
    az_half = math.radians(LP.fov_h_deg / 2.0)
    if abs(az_true) > az_half:
        return None
    az_meas = az_true + np.random.normal(0, LWIR_BEARING_SIGMA)
    return {"azimuth": az_meas, "azimuth_true": az_true, "T_K": target.T_K}


# ─────────────────────────────────────────────────────────────────────────────
# EKF implementation
# State: [x, z, vx, vz]  (2D, XZ plane)
# ─────────────────────────────────────────────────────────────────────────────

class EKF:
    """
    Extended Kalman Filter for fusing radar (range+vel) and LWIR (bearing).

    State vector: [x, z, vx, vz]  (positions and velocities in XZ plane)
    Process model: constant velocity
    """

    def __init__(self, x0: np.ndarray, P0: np.ndarray,
                 q_pos: float = 0.1, q_vel: float = 0.5):
        self.x = x0.copy()                            # state (4,)
        self.P = P0.copy()                            # covariance (4,4)

        # Process noise
        self.Q = np.diag([q_pos**2, q_pos**2,
                          q_vel**2,  q_vel**2])

        # Measurement noise
        self.R_radar  = np.diag([RADAR_RANGE_SIGMA**2,
                                  RADAR_VEL_SIGMA**2])
        self.R_lwir   = np.array([[LWIR_BEARING_SIGMA**2]])

    # ── Predict ───────────────────────────────────────────────────────────

    def predict(self):
        F = np.eye(4)
        F[0, 2] = DT
        F[1, 3] = DT
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + self.Q

    # ── Update: radar (range + radial velocity) ───────────────────────────

    def update_radar(self, meas: dict):
        x, z, vx, vz = self.x
        r = math.sqrt(x**2 + z**2 + 1e-9)

        # Predicted measurements
        z_hat = np.array([r,
                           (x * vx + z * vz) / r])

        # Jacobian H (2x4)
        H = np.array([
            [x/r,        z/r,        0,   0  ],
            [(vx*z**2 - vz*x*z) / r**3,
             (vz*x**2 - vx*x*z) / r**3,
             x/r, z/r],
        ])

        z_obs = np.array([meas["range"], meas["vel_r"]])
        self._update(z_obs, z_hat, H, self.R_radar)

    # ── Update: LWIR (azimuth bearing) ────────────────────────────────────

    def update_lwir(self, meas: dict):
        x, z = self.x[0], self.x[1]
        r2 = x**2 + z**2 + 1e-9

        az_hat = math.atan2(x, z)

        # Jacobian H (1x4)
        H = np.array([[z / r2,  -x / r2,  0.0,  0.0]])

        z_obs = np.array([meas["azimuth"]])
        z_hat = np.array([az_hat])
        self._update(z_obs, z_hat, H, self.R_lwir)

    # ── Generic EKF update step ───────────────────────────────────────────

    def _update(self, z_obs, z_hat, H, R):
        innov = z_obs - z_hat
        S     = H @ self.P @ H.T + R
        K     = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ innov
        self.P = (np.eye(4) - K @ H) @ self.P

    @property
    def pos(self): return self.x[:2].copy()

    @property
    def pos_std(self):
        return np.sqrt(np.diag(self.P)[:2])


# ─────────────────────────────────────────────────────────────────────────────
# Radar-only localisation (range-only, no bearing)
# Uses only range to estimate X and Z -- produces a circle of ambiguity
# ─────────────────────────────────────────────────────────────────────────────

class RadarOnlyTracker:
    """
    Tracks using only range and radial velocity.
    Cannot determine lateral position -- assumes target is on boresight (x=0).
    """
    def __init__(self, r0):
        self.r   = r0
        self.x_est = np.array([0.0, r0])   # assumes x=0 (boresight)

    def update(self, meas):
        if meas is None:
            return
        self.r = meas["range"]
        self.x_est = np.array([0.0, self.r])   # always on boresight


class LWIROnlyTracker:
    """
    Tracks using only bearing angle.
    Cannot determine range -- projects to a fixed assumed range.
    """
    ASSUMED_RANGE = 15.0   # m

    def __init__(self):
        self.az    = 0.0
        self.x_est = np.array([0.0, self.ASSUMED_RANGE])

    def update(self, meas):
        if meas is None:
            return
        self.az = meas["azimuth"]
        x = self.ASSUMED_RANGE * math.tan(self.az)
        self.x_est = np.array([x, self.ASSUMED_RANGE])


# ─────────────────────────────────────────────────────────────────────────────
# Run simulation
# ─────────────────────────────────────────────────────────────────────────────

def run_simulation():
    np.random.seed(0)
    results = {}

    for tgt in TARGETS:
        name = tgt.name

        # Reset target position
        tgt.state = tgt.state.copy()
        x0, z0 = tgt.state[0], tgt.state[1]

        # Initialise EKF with some uncertainty around true position
        x_init = np.array([x0 + 1.0, z0 + 2.0,
                            tgt.vel[0], tgt.vel[1]])
        P_init = np.diag([4.0, 4.0, 1.0, 1.0])
        ekf = EKF(x_init, P_init)

        radar_only = RadarOnlyTracker(z0)
        lwir_only  = LWIROnlyTracker()

        gt_pos, ekf_pos, r_pos, l_pos = [], [], [], []
        radar_avail, lwir_avail       = [], []
        timestamps = []

        for frame in range(N_FRAMES):
            t = frame * DT

            # Ground truth
            gt_pos.append(tgt.pos.copy())

            # Measurements
            r_meas = radar_measure(tgt)
            l_meas = lwir_measure(tgt)
            radar_avail.append(r_meas is not None)
            lwir_avail.append( l_meas is not None)

            # EKF
            ekf.predict()
            if r_meas: ekf.update_radar(r_meas)
            if l_meas: ekf.update_lwir(l_meas)
            ekf_pos.append(ekf.pos.copy())

            # Single-sensor baselines
            radar_only.update(r_meas)
            lwir_only.update(l_meas)
            r_pos.append(radar_only.x_est.copy())
            l_pos.append(lwir_only.x_est.copy())

            timestamps.append(t)

            # Advance target
            tgt.step()

        results[name] = {
            "t":           np.array(timestamps),
            "gt":          np.array(gt_pos),
            "ekf":         np.array(ekf_pos),
            "radar_only":  np.array(r_pos),
            "lwir_only":   np.array(l_pos),
            "radar_avail": np.array(radar_avail),
            "lwir_avail":  np.array(lwir_avail),
            "T_K":         tgt.T_K,
        }

    return results


# ─────────────────────────────────────────────────────────────────────────────
# Error metrics
# ─────────────────────────────────────────────────────────────────────────────

def pos_error(est, gt):
    return np.linalg.norm(est - gt, axis=1)


# ─────────────────────────────────────────────────────────────────────────────
# Visualisation
# ─────────────────────────────────────────────────────────────────────────────

def save_tracks_plot(results, path):
    if not _MPL:
        return

    n_tgts = len(results)
    fig, axes = plt.subplots(2, n_tgts, figsize=(7 * n_tgts, 10))
    if n_tgts == 1:
        axes = axes.reshape(2, 1)

    for col, (name, res) in enumerate(results.items()):
        t   = res["t"]
        gt  = res["gt"]
        ekf = res["ekf"]
        ro  = res["radar_only"]
        lo  = res["lwir_only"]

        # ── XZ track plot ─────────────────────────────────────────────────
        ax = axes[0, col]
        ax.plot(gt[:, 0],  gt[:, 1],  "k-",  lw=2,   label="Ground truth")
        ax.plot(ekf[:, 0], ekf[:, 1], "g-",  lw=1.5, label="EKF (fused)")
        ax.plot(ro[:, 0],  ro[:, 1],  "b--", lw=1,   label="Radar only (x=0)")
        ax.plot(lo[:, 0],  lo[:, 1],  "r:",  lw=1,   label="LWIR only (r=15m)")
        ax.scatter([0], [0], c="black", s=80, marker="^", zorder=5,
                   label="Sensor")
        ax.set_xlabel("X [m]")
        ax.set_ylabel("Z [m]")
        ax.set_title(f"{name.capitalize()}  (T={res['T_K']:.0f} K)")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        ax.invert_yaxis()   # Z increases away from sensor at top

        # ── Position error over time ──────────────────────────────────────
        ax = axes[1, col]
        err_ekf = pos_error(ekf, gt)
        err_ro  = pos_error(ro,  gt)
        err_lo  = pos_error(lo,  gt)
        ax.plot(t, err_ekf, "g-",  lw=1.5, label=f"EKF   RMSE={err_ekf.mean():.2f} m")
        ax.plot(t, err_ro,  "b--", lw=1,   label=f"Radar RMSE={err_ro.mean():.2f} m")
        ax.plot(t, err_lo,  "r:",  lw=1,   label=f"LWIR  RMSE={err_lo.mean():.2f} m")
        ax.set_xlabel("Time [s]")
        ax.set_ylabel("Position error [m]")
        ax.set_title("Localisation error")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    plt.suptitle("LWIR + Radar EKF Fusion -- Phase 15", fontsize=13)
    plt.tight_layout()
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


def save_timeline_plot(results, path):
    """Sensor availability and state uncertainty timeline."""
    if not _MPL:
        return

    n_tgts = len(results)
    fig, axes = plt.subplots(n_tgts, 1, figsize=(10, 4 * n_tgts))
    if n_tgts == 1:
        axes = [axes]

    for ax, (name, res) in zip(axes, results.items()):
        t  = res["t"]
        ra = res["radar_avail"].astype(float)
        la = res["lwir_avail"].astype(float)

        ax.fill_between(t, 0, ra * 0.4 + 0.6, alpha=0.35,
                        color="blue", label="Radar available")
        ax.fill_between(t, 0, la * 0.4,        alpha=0.35,
                        color="red",  label="LWIR available")
        fused = (ra > 0) & (la > 0)
        ax.fill_between(t, 0.95, np.where(fused, 1.0, 0.95),
                        color="green", alpha=0.7, label="Both fused")

        ax.plot(t, pos_error(res["ekf"], res["gt"]) / 5.0,
                "g-", lw=1.5, label="EKF error / 5 m")
        ax.plot(t, pos_error(res["radar_only"], res["gt"]) / 5.0,
                "b--", lw=0.8, alpha=0.6)
        ax.plot(t, pos_error(res["lwir_only"],  res["gt"]) / 5.0,
                "r:", lw=0.8, alpha=0.6)

        ax.set_ylim(0, 1.05)
        ax.set_xlabel("Time [s]")
        ax.set_title(f"{name.capitalize()} -- sensor availability & EKF error")
        ax.legend(fontsize=8, loc="upper right")
        ax.grid(True, alpha=0.3)

    plt.suptitle("Sensor Availability Timeline -- LWIR + Radar Fusion", fontsize=12)
    plt.tight_layout()
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("Phase 15 -- LWIR + Radar EKF Fusion Demo")
    print("=" * 60)

    print(f"\n[Config]  dt={DT}s  frames={N_FRAMES}  "
          f"radar_sigma=({RADAR_RANGE_SIGMA}m, {RADAR_VEL_SIGMA}m/s)  "
          f"lwir_sigma={LWIR_BEARING_SIGMA*1000:.1f}mrad")

    print("\n[Simulation]")
    results = run_simulation()

    print("\n[Results]")
    print(f"  {'Target':12s}  {'EKF RMSE':>10s}  {'Radar RMSE':>12s}  "
          f"{'LWIR RMSE':>11s}  {'Improvement':>12s}")
    print("  " + "-" * 62)
    for name, res in results.items():
        err_ekf = pos_error(res["ekf"], res["gt"]).mean()
        err_ro  = pos_error(res["radar_only"], res["gt"]).mean()
        err_lo  = pos_error(res["lwir_only"],  res["gt"]).mean()
        baseline = min(err_ro, err_lo)
        impr = (baseline - err_ekf) / baseline * 100.0
        print(f"  {name:12s}  {err_ekf:8.2f} m  {err_ro:10.2f} m  "
              f"{err_lo:9.2f} m  {impr:+.1f}%")

    out_dir = os.path.dirname(os.path.abspath(__file__))
    print("\n[Saving plots]")
    save_tracks_plot(results,
                     os.path.join(out_dir, "eoir_radar_fusion_tracks.png"))
    save_timeline_plot(results,
                       os.path.join(out_dir, "eoir_radar_fusion_timeline.png"))

    print(f"\n{'='*60}")
    print("Key insight:")
    print("  Radar alone: knows range, NOT lateral position (x=0 assumed)")
    print("  LWIR alone:  knows bearing, NOT range (r=15m assumed)")
    print("  EKF fusion:  range from radar + angle from LWIR -> full [x,z]")


if __name__ == "__main__":
    main()
