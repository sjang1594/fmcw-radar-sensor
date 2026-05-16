"""
Camera–Radar Sensor Fusion EKF
================================
Extended Kalman Filter fusing a radar (linear position measurement) and a
monocular camera (nonlinear bearing-only measurement) in 2D world frame.

Why EKF is needed
-----------------
  Radar measurement  : z_r = [x, y]          → linear, standard KF update
  Camera measurement : z_c = arctan2(y, x)   → nonlinear, EKF with Jacobian

      h_cam(state)      = arctan2(state[1], state[0])
      H_cam (Jacobian)  = [-y/r², x/r², 0, 0]   where r² = x²+y²

Why fusion helps (complementary noise)
--------------------------------------
  Radar  : σ_range = 0.30 m (good)   σ_az = 2.0° (coarse) → ellipse along range
  Camera : bearing-only               σ_az = 0.3° (fine)   → arc (no range info)

  Fused  : compact ellipse — radar provides range, camera tightens azimuth

Scenario
--------
  3 targets, 100 frames at 20 Hz (5 seconds)
  Radar  updates at 20 Hz
  Camera updates at 10 Hz (every other frame, asynchronous)

  3 parallel trackers per target:
    (A) Radar-only  KF    — linear, 20 Hz
    (B) Camera-only EKF   — bearing-only, 10 Hz, range unobservable without manoeuvre
    (C) Fused       EKF   — both sensors

Output
------
  standalone/fusion_ekf.png  — 3-panel figure

Run
---
  python standalone/fusion_ekf.py    (numpy + matplotlib only)
"""

import os
import numpy as np
from matplotlib.patches import Ellipse


# ── Scene ─────────────────────────────────────────────────────────────────────

N_FRAMES = 100
DT       = 0.05          # 20 Hz  →  5 s total

# Target definitions: (x0, y0, vx, vy, label, color)
TARGETS = [
    (20.0,  6.0, -1.5,  0.0, "T1 closing",   "#FF5722"),
    (15.0, -8.0,  0.0, +2.5, "T2 crossing",  "#2196F3"),
    (30.0,  0.0, -3.0, -1.0, "T3 diagonal",  "#4CAF50"),
]

# Radar sensor at origin
RADAR_POS = np.zeros(2)

# Radar noise (range + azimuth → world-frame covariance, computed per measurement)
SIGMA_RANGE = 0.30                   # [m]
SIGMA_AZ_RADAR = np.deg2rad(2.0)    # [rad]  loose — makes fusion benefit visible

# Camera sensor co-located with radar (no extrinsic offset for clarity)
# Bearing-only: azimuth measured in world frame
SIGMA_AZ_CAM = np.deg2rad(0.3)      # [rad]  tighter azimuth

CAMERA_PERIOD = 2   # camera fires every Nth radar frame (→ 10 Hz)

# EKF process noise
Q_SIGMA_POS = 0.10   # [m]
Q_SIGMA_VEL = 1.00   # [m/s]

# Initial covariance (same for all trackers, loose)
P0_DIAG = [4.0, 4.0, 9.0, 9.0]

RNG_SEED = 42


# ── Target kinematics ─────────────────────────────────────────────────────────

def true_state(target_idx: int, frame: int) -> np.ndarray:
    """[x, y, vx, vy] for target at given frame."""
    x0, y0, vx, vy, *_ = TARGETS[target_idx]
    t = frame * DT
    return np.array([x0 + vx*t, y0 + vy*t, vx, vy], dtype=np.float64)


# ── Sensor models ─────────────────────────────────────────────────────────────

def radar_cov(x: float, y: float) -> np.ndarray:
    """
    World-frame [2×2] measurement covariance for radar observing (x, y).

    Radar noise is (σ_range, σ_az) in polar frame.
    Jacobian of (x,y) = (R·cos(az), R·sin(az)) w.r.t. (R, az):
        J = [[cos(az), -R·sin(az)],
             [sin(az),  R·cos(az)]]
    → Σ_xy = J @ diag(σ_R², σ_az²) @ J.T
    """
    R  = max(np.hypot(x, y), 1e-3)
    az = np.arctan2(y, x)
    c, s = np.cos(az), np.sin(az)
    J = np.array([[c, -R*s],
                  [s,  R*c]], dtype=np.float64)
    D = np.diag([SIGMA_RANGE**2, (R * SIGMA_AZ_RADAR)**2])
    return J @ D @ J.T


def observe_radar(x: float, y: float, rng) -> tuple:
    """
    Noisy radar observation.
    Returns (z [2], R_cov [2×2])  in world frame.
    """
    R_true  = np.hypot(x, y)
    az_true = np.arctan2(y, x)

    R_noisy  = R_true  + rng.normal(0, SIGMA_RANGE)
    az_noisy = az_true + rng.normal(0, SIGMA_AZ_RADAR)

    z = np.array([R_noisy * np.cos(az_noisy),
                  R_noisy * np.sin(az_noisy)], dtype=np.float64)
    return z, radar_cov(x, y)


def observe_camera(x: float, y: float, rng) -> tuple:
    """
    Noisy camera bearing observation.
    Returns (az_noisy [scalar rad], σ² [scalar])
    """
    az_true  = np.arctan2(y, x)
    az_noisy = az_true + rng.normal(0, SIGMA_AZ_CAM)
    return float(az_noisy), float(SIGMA_AZ_CAM**2)


# ── EKF ───────────────────────────────────────────────────────────────────────

class FusionEKF:
    """
    Constant-velocity EKF with two measurement models.

    Radar  (linear)    : H_r = [[1,0,0,0],[0,1,0,0]]
    Camera (nonlinear) : h_c = arctan2(y,x),  H_c = Jacobian [1×4]
    """

    def __init__(self, x0: np.ndarray):
        self.state = x0.copy()
        self.P     = np.diag(P0_DIAG).astype(np.float64)

        # Transition matrix
        self._F = np.array([
            [1, 0, DT,  0],
            [0, 1,  0, DT],
            [0, 0,  1,  0],
            [0, 0,  0,  1],
        ], dtype=np.float64)

        # Process noise
        G  = np.array([[DT**2/2], [DT**2/2], [DT], [DT]], dtype=np.float64)
        self._Q = np.diag([Q_SIGMA_POS**2, Q_SIGMA_POS**2,
                           Q_SIGMA_VEL**2, Q_SIGMA_VEL**2]) * DT

        # Radar observation matrix [2×4]
        self._H_r = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0],
        ], dtype=np.float64)

    # ── Predict ───────────────────────────────────────────────────────────────

    def predict(self):
        self.state = self._F @ self.state
        self.P     = self._F @ self.P @ self._F.T + self._Q

    # ── Radar update (linear) ─────────────────────────────────────────────────

    def update_radar(self, z: np.ndarray, R: np.ndarray):
        """Standard KF update: z = [x, y]."""
        H     = self._H_r
        innov = z - H @ self.state
        S     = H @ self.P @ H.T + R
        K     = self.P @ H.T @ np.linalg.inv(S)
        self.state = self.state + K @ innov
        self.P     = (np.eye(4) - K @ H) @ self.P

    # ── Camera update (nonlinear) ─────────────────────────────────────────────

    def update_camera(self, az_meas: float, R_var: float):
        """
        EKF update for bearing measurement h(state) = arctan2(y, x).

        Jacobian: H = [-y/r², x/r², 0, 0]   (1×4)
        Innovation normalised to (−π, π] to handle wrap-around.
        """
        x, y = self.state[0], self.state[1]
        r2   = x**2 + y**2 + 1e-6

        h_pred = np.arctan2(y, x)
        H      = np.array([[-y/r2, x/r2, 0.0, 0.0]], dtype=np.float64)  # [1,4]
        R_mat  = np.array([[R_var]], dtype=np.float64)

        innov = az_meas - h_pred
        # Wrap innovation to (−π, π]
        innov = (innov + np.pi) % (2 * np.pi) - np.pi

        S = H @ self.P @ H.T + R_mat          # [1,1]
        K = self.P @ H.T @ np.linalg.inv(S)   # [4,1]
        self.state = self.state + (K @ np.array([[innov]])).ravel()
        self.P     = (np.eye(4) - K @ H) @ self.P

    # ── Convenience ───────────────────────────────────────────────────────────

    @property
    def pos(self) -> np.ndarray:
        return self.state[:2].copy()

    @property
    def P_xy(self) -> np.ndarray:
        return self.P[:2, :2].copy()


# ── Run one target scenario ───────────────────────────────────────────────────

def run_scenario(target_idx: int, rng) -> dict:
    """
    Simulate N_FRAMES for one target.
    Returns histories for radar-only, camera-only, and fused trackers.
    """
    x0 = true_state(target_idx, 0)

    ekf_rad = FusionEKF(x0 + rng.normal(0, 1.0, 4))   # perturbed start
    ekf_cam = FusionEKF(x0 + rng.normal(0, 1.0, 4))
    ekf_fus = FusionEKF(x0 + rng.normal(0, 1.0, 4))

    hist = {k: {"pos": [], "P_xy": [], "err": [], "z_radar": [], "az_cam": []}
            for k in ("radar", "camera", "fused", "true")}

    for frame in range(N_FRAMES):
        st = true_state(target_idx, frame)
        x_true, y_true = st[0], st[1]

        # ── Observations ──────────────────────────────────────────────────────
        z_r, R_r = observe_radar(x_true, y_true, rng)
        hist["true"]["pos"].append(st[:2].copy())
        hist["fused"]["z_radar"].append(z_r.copy())

        use_cam = (frame % CAMERA_PERIOD == 0)
        if use_cam:
            az_c, R_c_var = observe_camera(x_true, y_true, rng)
            hist["fused"]["az_cam"].append((frame, x_true, y_true, az_c))

        # ── Radar-only ────────────────────────────────────────────────────────
        ekf_rad.predict()
        ekf_rad.update_radar(z_r, R_r)
        hist["radar"]["pos"].append(ekf_rad.pos)
        hist["radar"]["P_xy"].append(ekf_rad.P_xy)
        hist["radar"]["err"].append(np.linalg.norm(ekf_rad.pos - st[:2]))

        # ── Camera-only ───────────────────────────────────────────────────────
        ekf_cam.predict()
        if use_cam:
            ekf_cam.update_camera(az_c, R_c_var)
        hist["camera"]["pos"].append(ekf_cam.pos)
        hist["camera"]["P_xy"].append(ekf_cam.P_xy)
        hist["camera"]["err"].append(np.linalg.norm(ekf_cam.pos - st[:2]))

        # ── Fused ─────────────────────────────────────────────────────────────
        ekf_fus.predict()
        ekf_fus.update_radar(z_r, R_r)
        if use_cam:
            ekf_fus.update_camera(az_c, R_c_var)
        hist["fused"]["pos"].append(ekf_fus.pos)
        hist["fused"]["P_xy"].append(ekf_fus.P_xy)
        hist["fused"]["err"].append(np.linalg.norm(ekf_fus.pos - st[:2]))

    return hist


# ── Uncertainty ellipse helper ────────────────────────────────────────────────

def make_ellipse(P_xy: np.ndarray, center: np.ndarray,
                 n_sigma: float = 2.0, **kwargs) -> Ellipse:
    """
    Return a matplotlib Ellipse for the n_sigma covariance contour.
    Uses eigendecomposition of P_xy [2×2].
    """
    vals, vecs = np.linalg.eigh(P_xy)
    vals = np.maximum(vals, 0)                         # numerical safety
    angle = np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0]))
    w = 2.0 * n_sigma * np.sqrt(vals[0])
    h = 2.0 * n_sigma * np.sqrt(vals[1])
    return Ellipse(xy=center, width=w, height=h, angle=angle, **kwargs)


# ── Plot ──────────────────────────────────────────────────────────────────────

def plot_results(all_hist: list, out_path: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(20, 7))

    STYLE = {
        "true":   dict(color="white",   lw=2.5, ls="-",  zorder=4),
        "radar":  dict(color="#FF9800", lw=1.5, ls="--", zorder=3),
        "camera": dict(color="#9C27B0", lw=1.5, ls=":",  zorder=3),
        "fused":  dict(color="#00E676", lw=2.0, ls="-",  zorder=5),
    }

    # ── Left: bird's-eye view (target T1 for clarity) ────────────────────────
    ax = axes[0]
    ax.set_facecolor("#1A1A2E")

    for ti, (hist, tdef) in enumerate(zip(all_hist, TARGETS)):
        col = tdef[5]
        true_pos = np.array(hist["true"]["pos"])

        # True trajectory
        ax.plot(true_pos[:, 0], true_pos[:, 1],
                color=col, lw=2.5, alpha=0.9, zorder=4,
                label=f"{tdef[4]} (true)" if ti == 0 else "_")
        ax.plot(*true_pos[0],  "o", color=col, ms=8, zorder=6)
        ax.plot(*true_pos[-1], "s", color=col, ms=8, zorder=6)

        # Radar observations (every 5th for clarity)
        z_rad = np.array(hist["fused"]["z_radar"])
        ax.scatter(z_rad[::5, 0], z_rad[::5, 1],
                   c=col, s=12, alpha=0.35, zorder=2)

        # Camera bearing lines from sensor (every 10th frame)
        for frame, xt, yt, az_c in hist["fused"]["az_cam"][::5]:
            length = 45.0
            ax.plot([RADAR_POS[0], RADAR_POS[0] + length * np.cos(az_c)],
                    [RADAR_POS[1], RADAR_POS[1] + length * np.sin(az_c)],
                    color="#9C27B0", lw=0.5, alpha=0.25, zorder=1)

        # Fused track
        fus_pos = np.array(hist["fused"]["pos"])
        ax.plot(fus_pos[:, 0], fus_pos[:, 1],
                color="#00E676", lw=1.8, ls="-", alpha=0.85, zorder=5)

    # Uncertainty ellipses at final frame for T1
    for key, style in [("radar", "#FF9800"), ("camera", "#9C27B0"), ("fused", "#00E676")]:
        P_final  = all_hist[0][key]["P_xy"][-1]
        pos_final = all_hist[0][key]["pos"][-1]
        ell = make_ellipse(P_final, pos_final, n_sigma=2,
                           edgecolor=style, facecolor="none",
                           lw=2.0, linestyle="--", zorder=7)
        ax.add_patch(ell)

    # Sensor marker
    ax.plot(*RADAR_POS, "D", ms=12, color="#F44336", zorder=8, label="Sensor")
    ax.annotate("sensor", RADAR_POS, xytext=(0.5, -1.5), fontsize=7, color="#F44336")

    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0],[0], color="white",   lw=2,   label="True trajectory"),
        Line2D([0],[0], color="#FF9800", lw=1.5, ls="--", label="Radar-only track"),
        Line2D([0],[0], color="#9C27B0", lw=1.5, ls=":",  label="Camera-only track"),
        Line2D([0],[0], color="#00E676", lw=2,   label="Fused EKF track"),
        Line2D([0],[0], color="#9C27B0", lw=0.5, alpha=0.5, label="Camera bearing lines"),
        Line2D([0],[0], color="gray",   lw=0,   marker="o", ms=5,
               alpha=0.5, label="Radar obs (every 5th)"),
        Line2D([0],[0], color="#F44336", lw=0,   marker="D", ms=9, label="Sensor"),
    ]
    ax.legend(handles=legend_elements, loc="upper right", fontsize=7,
              framealpha=0.7, facecolor="#111122")

    ax.set_xlim(-5, 38); ax.set_ylim(-14, 14)
    ax.set_xlabel("World X [m]"); ax.set_ylabel("World Y [m]")
    ax.set_title(
        "Bird's-Eye: Radar + Camera EKF Fusion\n"
        "Dashed ellipses = 2σ uncertainty at final frame (T1)",
        fontsize=10,
    )
    ax.grid(True, alpha=0.2, color="white")

    # ── Middle: position error over time ─────────────────────────────────────
    ax2 = axes[1]
    frames = np.arange(N_FRAMES) * DT

    for ti, (hist, tdef) in enumerate(zip(all_hist, TARGETS)):
        col = tdef[5]
        lbl = tdef[4]
        err_r = np.array(hist["radar"]["err"])
        err_c = np.array(hist["camera"]["err"])
        err_f = np.array(hist["fused"]["err"])

        ax2.plot(frames, err_r, color="#FF9800", lw=1.2, alpha=0.6 + 0.2*(ti==0),
                 label=f"Radar-only ({lbl})" if ti == 0 else "_")
        ax2.plot(frames, err_c, color="#9C27B0", lw=1.2, alpha=0.6 + 0.2*(ti==0),
                 label=f"Camera-only ({lbl})" if ti == 0 else "_")
        ax2.plot(frames, err_f, color="#00E676", lw=1.8, alpha=0.7 + 0.2*(ti==0),
                 label=f"Fused EKF ({lbl})" if ti == 0 else "_")

    ax2.set_xlabel("Time [s]")
    ax2.set_ylabel("Position error [m]")
    ax2.set_title(
        "Position Error: Radar-Only vs Camera-Only vs Fused\n"
        f"σ_R={SIGMA_RANGE:.2f} m  σ_az_radar={np.degrees(SIGMA_AZ_RADAR):.1f}°  "
        f"σ_az_cam={np.degrees(SIGMA_AZ_CAM):.1f}°",
        fontsize=10,
    )
    ax2.set_ylim(bottom=0)
    ax2.legend(fontsize=7)
    ax2.grid(True, alpha=0.3)

    # ── Right: uncertainty trace over time (T1 only) ─────────────────────────
    ax3 = axes[2]

    for key, color, label in [
        ("radar",  "#FF9800", "Radar-only  tr(P_xy)"),
        ("camera", "#9C27B0", "Camera-only tr(P_xy)"),
        ("fused",  "#00E676", "Fused EKF   tr(P_xy)"),
    ]:
        trace = [np.trace(P) for P in all_hist[0][key]["P_xy"]]
        ax3.semilogy(frames, trace, color=color, lw=2, label=label)

    ax3.set_xlabel("Time [s]")
    ax3.set_ylabel("tr(P_xy)  [m²]  (log scale)")
    ax3.set_title(
        "Uncertainty Trace over Time — T1\n"
        "(lower = more certain; fused converges fastest)",
        fontsize=10,
    )
    ax3.legend(fontsize=8)
    ax3.grid(True, alpha=0.3, which="both")

    fig.suptitle(
        "Camera–Radar Sensor Fusion  —  Extended Kalman Filter\n"
        "Radar: linear [x,y] update   |   Camera: nonlinear bearing h = arctan2(y,x) with Jacobian\n"
        f"{N_FRAMES} frames @ {1/DT:.0f} Hz  |  radar {1/DT:.0f} Hz  camera {1/DT/CAMERA_PERIOD:.0f} Hz",
        fontsize=11, fontweight="bold",
    )
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\n  Plot saved → {os.path.abspath(out_path)}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("=== Camera–Radar Sensor Fusion EKF ===\n")

    rng = np.random.default_rng(RNG_SEED)

    print(f"Sensor models:")
    print(f"  Radar  : linear z=[x,y]   σ_range={SIGMA_RANGE:.2f} m  "
          f"σ_az={np.degrees(SIGMA_AZ_RADAR):.1f}°  @ {1/DT:.0f} Hz")
    print(f"  Camera : bearing z=az     σ_az={np.degrees(SIGMA_AZ_CAM):.1f}°"
          f"  @ {1/DT/CAMERA_PERIOD:.0f} Hz  (nonlinear EKF)\n")

    all_hist = []
    for ti, tdef in enumerate(TARGETS):
        print(f"Running target {ti+1}/{len(TARGETS)}: {tdef[4]} ...")
        hist = run_scenario(ti, rng)
        all_hist.append(hist)

        final_err_r = np.mean(np.array(hist["radar"]["err"])[-20:])
        final_err_c = np.mean(np.array(hist["camera"]["err"])[-20:])
        final_err_f = np.mean(np.array(hist["fused"]["err"])[-20:])
        final_P_r   = np.trace(hist["radar"]["P_xy"][-1])
        final_P_c   = np.trace(hist["camera"]["P_xy"][-1])
        final_P_f   = np.trace(hist["fused"]["P_xy"][-1])

        print(f"  Final 20-frame avg position error:")
        print(f"    Radar-only  : {final_err_r:.3f} m   tr(P)={final_P_r:.3f} m²")
        print(f"    Camera-only : {final_err_c:.3f} m   tr(P)={final_P_c:.3f} m²")
        print(f"    Fused EKF   : {final_err_f:.3f} m   tr(P)={final_P_f:.3f} m²")
        print()

    out = os.path.join(os.path.dirname(__file__), "fusion_ekf.png")
    try:
        plot_results(all_hist, out)
    except Exception as e:
        print(f"[Plot] {e}")

    print("=== Fusion EKF Complete ===")
    print("Key result: fused EKF achieves lower error AND lower uncertainty than either sensor alone.")
    print("Camera bearing-only is unobservable in range → high tr(P_xy) without radar.")


if __name__ == "__main__":
    main()
