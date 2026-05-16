"""
Camera–Radar Extrinsic Calibration Demo
========================================
SVD Procrustes (Umeyama) estimation of T_cam_radar from synthetic
corner-reflector observations.  No hardware or Isaac Sim required.

Coordinate frames
-----------------
  Radar  frame : X=forward, Y=left,  Z=up       (automotive standard)
  Camera frame : X=right,   Y=down,  Z=forward  (OpenCV convention)

Ground-truth T_cam_radar (forward-facing camera, co-mounted with radar):
  Rotation  : 2° pitch (camera looks slightly downward in radar frame)
  Translation: [0.05, -0.10, 0.30] m  (5 cm fwd, 10 cm right, 30 cm up)

Algorithm (per trial)
---------------------
  1. N random reflector positions in radar FOV (R ∈ [8, 35] m, az ∈ ±25°)
  2. Radar obs   : (R + ε_R, az + ε_az)  →  p_r = [R·cos(az), R·sin(az), h]
  3. Camera obs  : project true 3D point → pixel, add pixel noise
                   reconstruct 3D: p_c = R_radar · normalize(K⁻¹ [u; 1])
                   (depth from radar range — standard field approach)
  4. SVD Procrustes → (R̂, t̂)
       H = (p_r − μ_r)ᵀ (p_c − μ_c)
       U,S,Vᵀ = SVD(H)
       R̂ = V diag(1,1,det(VUᵀ)) Uᵀ
       t̂ = μ_c − R̂ μ_r
  5. Metrics: rotation error [deg], translation error [m]

Monte Carlo sweeps
------------------
  Sweep A : rotation & translation error vs. N calibration poses
  Sweep B : error vs. radar range noise σ_R

Output
------
  standalone/calib_cam_radar.png — 3-panel figure

Run
---
  python standalone/calibrate_cam_radar.py          (pure numpy + scipy + matplotlib)
"""

import os
import numpy as np


# ── Camera intrinsics (1920×1080, 60° HFOV → fx ≈ 1662 px) ──────────────────

IMG_W, IMG_H = 1920, 1080
FX = FY = 1662.0
CX, CY = IMG_W / 2.0, IMG_H / 2.0

K     = np.array([[FX,  0, CX],
                  [ 0, FY, CY],
                  [ 0,  0,  1]], dtype=np.float64)
K_INV = np.linalg.inv(K)


# ── Ground-truth T_cam_radar ──────────────────────────────────────────────────

_PITCH = np.deg2rad(2.0)          # 2° pitch (camera looks slightly down)

R_GT = np.array([
    [1.0,          0.0,           0.0         ],
    [0.0,  np.cos(_PITCH),  np.sin(_PITCH)    ],
    [0.0, -np.sin(_PITCH),  np.cos(_PITCH)    ],
], dtype=np.float64)

T_GT = np.array([0.05, -0.10, 0.30], dtype=np.float64)   # [m]


# ── Scene / noise parameters ──────────────────────────────────────────────────

RANGE_MIN, RANGE_MAX = 8.0, 35.0
AZ_HALF      = np.deg2rad(25.0)    # ±25° safely inside radar+camera FOV
REFL_HEIGHT  = 0.5                 # known reflector height above ground [m]

SIGMA_R    = 0.15                  # radar range noise  [m]
SIGMA_AZ   = np.deg2rad(0.5)      # radar azimuth noise [rad]
SIGMA_PIX  = 1.0                   # camera pixel noise  [px]

N_POSES_DEFAULT = 20
N_MC_TRIALS     = 500
RNG_SEED        = 42


# ── Geometry helpers ──────────────────────────────────────────────────────────

def radar_to_camera(p_r: np.ndarray) -> np.ndarray:
    """[N,3] radar-frame → camera-frame points using ground-truth transform."""
    return (R_GT @ p_r.T).T + T_GT


def project_to_pixel(p_c: np.ndarray) -> np.ndarray:
    """[N,3] camera-frame points → [N,2] pixel coordinates."""
    z  = p_c[:, 2:3]
    uv = (K @ (p_c / z).T).T
    return uv[:, :2]


# ── Synthetic data generation ─────────────────────────────────────────────────

def gen_reflector_positions(n: int, rng: np.random.Generator) -> np.ndarray:
    """N random reflector positions in radar frame [N,3]."""
    R  = rng.uniform(RANGE_MIN, RANGE_MAX, n)
    az = rng.uniform(-AZ_HALF, AZ_HALF, n)
    return np.stack([R * np.cos(az),
                     R * np.sin(az),
                     np.full(n, REFL_HEIGHT)], axis=1)


def observe_radar(
    p_r_true: np.ndarray,
    rng: np.random.Generator,
    sigma_R: float,
    sigma_az: float,
) -> tuple:
    """
    Add range + azimuth noise.
    Returns (p_r_obs [N,3], R_noisy [N]) — both needed by camera reconstructor.
    """
    n = len(p_r_true)
    R_true  = np.hypot(p_r_true[:, 0], p_r_true[:, 1])
    az_true = np.arctan2(p_r_true[:, 1], p_r_true[:, 0])

    R_noisy  = R_true  + rng.normal(0, sigma_R,  n)
    az_noisy = az_true + rng.normal(0, sigma_az, n)

    p_r_obs = np.stack([R_noisy * np.cos(az_noisy),
                        R_noisy * np.sin(az_noisy),
                        np.full(n, REFL_HEIGHT)], axis=1)
    return p_r_obs, R_noisy


def observe_camera(
    p_r_true: np.ndarray,
    R_noisy: np.ndarray,
    rng: np.random.Generator,
    sigma_pix: float,
) -> np.ndarray:
    """
    Project true 3D point → pixel, add noise, reconstruct 3D.

    Depth comes from the radar range (standard field approach):
        p_c = R_radar · normalize(K⁻¹ [u; v; 1])

    This introduces a small bias when |T_GT| is non-negligible relative
    to range — identical to what happens with real hardware.

    Returns p_c_obs [N,3] in camera frame.
    """
    p_c_true = radar_to_camera(p_r_true)       # [N,3]
    uv_true  = project_to_pixel(p_c_true)       # [N,2]

    n = len(uv_true)
    uv_noisy = uv_true + rng.normal(0, sigma_pix, (n, 2))

    # Unproject: direction in camera frame
    uv1  = np.column_stack([uv_noisy, np.ones(n)])   # [N,3] homogeneous
    ray  = (K_INV @ uv1.T).T                         # [N,3] unnormalized
    ray /= np.linalg.norm(ray, axis=1, keepdims=True) # unit rays

    # Scale by radar range (rigid transforms preserve Euclidean norm)
    return R_noisy[:, None] * ray                     # [N,3]


# ── SVD Procrustes solver ─────────────────────────────────────────────────────

def solve_procrustes(
    p_src: np.ndarray,    # [N,3] source (radar frame)
    p_dst: np.ndarray,    # [N,3] destination (camera frame)
) -> tuple:
    """
    Kabsch / Umeyama rigid-body estimation.
    Minimises Σ ||p_dst - R @ p_src - t||².
    Returns (R_est [3,3], t_est [3]).
    """
    mu_s = p_src.mean(0)
    mu_d = p_dst.mean(0)

    H = (p_src - mu_s).T @ (p_dst - mu_d)          # [3,3] cross-covariance
    U, _, Vt = np.linalg.svd(H)

    # Reflection fix (ensure proper rotation, det = +1)
    d    = np.diag([1.0, 1.0, np.linalg.det(Vt.T @ U.T)])
    R_est = Vt.T @ d @ U.T
    t_est = mu_d - R_est @ mu_s
    return R_est, t_est


# ── Error metrics ─────────────────────────────────────────────────────────────

def rotation_error_deg(R1: np.ndarray, R2: np.ndarray) -> float:
    """Geodesic angle between two rotation matrices [degrees]."""
    cos_theta = np.clip((np.trace(R1.T @ R2) - 1.0) / 2.0, -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_theta)))


def translation_error_m(t1: np.ndarray, t2: np.ndarray) -> float:
    return float(np.linalg.norm(t1 - t2))


# ── Single trial ──────────────────────────────────────────────────────────────

def run_trial(
    n_poses: int,
    sigma_R: float,
    sigma_az: float,
    sigma_pix: float,
    rng: np.random.Generator,
) -> tuple:
    """Returns (rot_err_deg, trans_err_m, p_r_obs, p_c_obs, R_est, t_est)."""
    p_r_true           = gen_reflector_positions(n_poses, rng)
    p_r_obs, R_noisy   = observe_radar(p_r_true, rng, sigma_R, sigma_az)
    p_c_obs            = observe_camera(p_r_true, R_noisy, rng, sigma_pix)
    R_est, t_est       = solve_procrustes(p_r_obs, p_c_obs)
    return (
        rotation_error_deg(R_GT, R_est),
        translation_error_m(T_GT, t_est),
        p_r_obs, p_c_obs, R_est, t_est,
    )


# ── Monte Carlo sweeps ────────────────────────────────────────────────────────

def mc_vs_n_poses(
    n_poses_list: list,
    sigma_R: float,
    sigma_az: float,
    sigma_pix: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Returns [len(n_poses_list), 4]: rot_med, rot_p90, trans_med, trans_p90."""
    rows = []
    for n in n_poses_list:
        rot_e, trans_e = [], []
        for _ in range(N_MC_TRIALS):
            re, te, *_ = run_trial(n, sigma_R, sigma_az, sigma_pix, rng)
            rot_e.append(re); trans_e.append(te)
        rows.append([
            np.median(rot_e),   np.percentile(rot_e,   90),
            np.median(trans_e), np.percentile(trans_e, 90),
        ])
    return np.array(rows)


def mc_vs_sigma_R(
    n_poses: int,
    sigma_R_list: list,
    sigma_az: float,
    sigma_pix: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Returns [len(sigma_R_list), 4]: rot_med, rot_p90, trans_med, trans_p90."""
    rows = []
    for sr in sigma_R_list:
        rot_e, trans_e = [], []
        for _ in range(N_MC_TRIALS):
            re, te, *_ = run_trial(n_poses, sr, sigma_az, sigma_pix, rng)
            rot_e.append(re); trans_e.append(te)
        rows.append([
            np.median(rot_e),   np.percentile(rot_e,   90),
            np.median(trans_e), np.percentile(trans_e, 90),
        ])
    return np.array(rows)


# ── Plot ──────────────────────────────────────────────────────────────────────

def plot_results(
    demo_trial: tuple,
    n_poses_list: list,
    mc_n:        np.ndarray,
    sigma_R_list: list,
    mc_noise:    np.ndarray,
    out_path:    str,
):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D   # noqa: F401 (registers 3d projection)

    _, _, p_r_obs, p_c_obs, R_est, t_est = demo_trial
    C_RADAR  = "#FF5722"
    C_CAMERA = "#2196F3"
    C_TRANS  = "#FF9800"

    fig = plt.figure(figsize=(18, 6))

    # ── Left: 3D alignment in radar frame ────────────────────────────────────
    ax = fig.add_subplot(131, projection="3d")

    # Radar-frame observations
    ax.scatter(p_r_obs[:, 0], p_r_obs[:, 1], p_r_obs[:, 2],
               c=C_RADAR, s=50, label="Radar obs  p_r", zorder=5)

    # Camera observations mapped back to radar frame via estimated inverse
    p_c_in_radar = (R_est.T @ (p_c_obs - t_est).T).T
    ax.scatter(p_c_in_radar[:, 0], p_c_in_radar[:, 1], p_c_in_radar[:, 2],
               c=C_CAMERA, s=30, marker="^", alpha=0.85,
               label="Camera obs (est⁻¹)", zorder=5)

    # Correspondence lines (first 10)
    for pr, pc in zip(p_r_obs[:10], p_c_in_radar[:10]):
        ax.plot([pr[0], pc[0]], [pr[1], pc[1]], [pr[2], pc[2]],
                "k-", lw=0.7, alpha=0.35)

    ax.scatter([0], [0], [0], c="#F44336", s=120, marker="D",
               zorder=8, label="Radar origin")

    re_demo = rotation_error_deg(R_GT, R_est)
    te_demo = translation_error_m(T_GT, t_est)
    ax.set_xlabel("X [m]"); ax.set_ylabel("Y [m]"); ax.set_zlabel("Z [m]")
    ax.set_title(
        f"3D Alignment  (N={len(p_r_obs)} poses)\n"
        f"Rot err: {re_demo:.3f}°   Trans err: {te_demo*100:.1f} cm",
        fontsize=10,
    )
    ax.legend(fontsize=7, loc="upper left")
    ax.grid(True, alpha=0.3)

    # ── Middle: error vs N poses ──────────────────────────────────────────────
    ax2  = fig.add_subplot(132)
    ax2b = ax2.twinx()

    rot_med, rot_p90     = mc_n[:, 0], mc_n[:, 1]
    trans_med, trans_p90 = mc_n[:, 2], mc_n[:, 3]

    ax2.plot(n_poses_list, rot_med, "-o", color=C_CAMERA, lw=2,
             label="Rot err  median [°]")
    ax2.fill_between(n_poses_list, rot_med, rot_p90,
                     alpha=0.18, color=C_CAMERA, label="Rot err  90th pct")

    ax2b.plot(n_poses_list, trans_med * 100, "--s", color=C_TRANS, lw=2,
              label="Trans err median [cm]")
    ax2b.fill_between(n_poses_list, trans_med * 100, trans_p90 * 100,
                      alpha=0.15, color=C_TRANS)

    ax2.set_xlabel("N calibration poses")
    ax2.set_ylabel("Rotation error [°]", color=C_CAMERA)
    ax2.tick_params(axis="y", colors=C_CAMERA)
    ax2b.set_ylabel("Translation error [cm]", color=C_TRANS)
    ax2b.tick_params(axis="y", colors=C_TRANS)
    ax2.set_title(
        f"Accuracy vs N poses\n"
        f"σ_R={SIGMA_R:.2f} m  σ_az={np.degrees(SIGMA_AZ):.1f}°  "
        f"σ_pix={SIGMA_PIX:.1f} px",
        fontsize=10,
    )
    ax2.set_xticks(n_poses_list)
    ax2.grid(True, alpha=0.3)
    lines  = ax2.get_legend_handles_labels()[0]  + ax2b.get_legend_handles_labels()[0]
    labels = ax2.get_legend_handles_labels()[1]  + ax2b.get_legend_handles_labels()[1]
    ax2.legend(lines, labels, fontsize=7)

    # ── Right: error vs radar range noise σ_R ────────────────────────────────
    ax3  = fig.add_subplot(133)
    ax3b = ax3.twinx()

    sr_cm = [sr * 100 for sr in sigma_R_list]

    ax3.plot(sr_cm, mc_noise[:, 0], "-o", color=C_CAMERA, lw=2,
             label="Rot err  median [°]")
    ax3.fill_between(sr_cm, mc_noise[:, 0], mc_noise[:, 1],
                     alpha=0.18, color=C_CAMERA)

    ax3b.plot(sr_cm, mc_noise[:, 2] * 100, "--s", color=C_TRANS, lw=2,
              label="Trans err median [cm]")
    ax3b.fill_between(sr_cm, mc_noise[:, 2] * 100, mc_noise[:, 3] * 100,
                      alpha=0.15, color=C_TRANS)

    ax3.set_xlabel("Radar range noise σ_R [cm]")
    ax3.set_ylabel("Rotation error [°]", color=C_CAMERA)
    ax3.tick_params(axis="y", colors=C_CAMERA)
    ax3b.set_ylabel("Translation error [cm]", color=C_TRANS)
    ax3b.tick_params(axis="y", colors=C_TRANS)
    ax3.set_title(
        f"Accuracy vs range noise  (N={N_POSES_DEFAULT} poses)\n"
        f"σ_az={np.degrees(SIGMA_AZ):.1f}°  σ_pix={SIGMA_PIX:.1f} px",
        fontsize=10,
    )
    ax3.grid(True, alpha=0.3)
    lines  = ax3.get_legend_handles_labels()[0]  + ax3b.get_legend_handles_labels()[0]
    labels = ax3.get_legend_handles_labels()[1]  + ax3b.get_legend_handles_labels()[1]
    ax3.legend(lines, labels, fontsize=7)

    fig.suptitle(
        "Camera–Radar Extrinsic Calibration  —  SVD Procrustes (Umeyama)\n"
        f"GT: 2° pitch  |  t = {T_GT} m  |  "
        f"{N_MC_TRIALS} Monte Carlo trials per data point",
        fontsize=12, fontweight="bold",
    )
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\n  Plot saved → {os.path.abspath(out_path)}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("=== Camera–Radar Extrinsic Calibration Demo ===\n")

    rng = np.random.default_rng(RNG_SEED)

    # Ground-truth summary
    print("Ground-truth T_cam_radar:")
    print(f"  R (2° pitch):\n{R_GT}")
    print(f"  t = {T_GT}  m   |t| = {np.linalg.norm(T_GT)*100:.1f} cm\n")

    # ── Single demo trial ─────────────────────────────────────────────────────
    print(f"Single trial  "
          f"(N={N_POSES_DEFAULT}, σ_R={SIGMA_R:.2f} m, "
          f"σ_az={np.degrees(SIGMA_AZ):.1f}°, σ_pix={SIGMA_PIX:.1f} px):")
    demo = run_trial(N_POSES_DEFAULT, SIGMA_R, SIGMA_AZ, SIGMA_PIX, rng)
    re, te, _, _, R_est, t_est = demo
    print(f"  R_est:\n{R_est}")
    print(f"  t_est : {t_est}")
    print(f"  Rotation error    : {re:.4f}°")
    print(f"  Translation error : {te*100:.2f} cm\n")

    # ── Sweep A: error vs N poses ─────────────────────────────────────────────
    N_SWEEP = [3, 5, 8, 10, 15, 20, 30, 50]
    print(f"Monte Carlo vs N poses  ({N_MC_TRIALS} trials each) ...")
    mc_n = mc_vs_n_poses(N_SWEEP, SIGMA_R, SIGMA_AZ, SIGMA_PIX, rng)

    hdr = f"  {'N':>4}  {'Rot med [°]':>12}  {'Rot p90 [°]':>12}  " \
          f"{'Trans med [cm]':>15}  {'Trans p90 [cm]':>15}"
    print(hdr)
    print("  " + "─" * 68)
    for n, (rm, rp, tm, tp) in zip(N_SWEEP, mc_n):
        print(f"  {n:>4}  {rm:>12.3f}  {rp:>12.3f}  "
              f"{tm*100:>15.2f}  {tp*100:>15.2f}")

    # ── Sweep B: error vs σ_R ─────────────────────────────────────────────────
    SR_SWEEP = [0.03, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50]
    print(f"\nMonte Carlo vs σ_R  (N={N_POSES_DEFAULT}, {N_MC_TRIALS} trials each) ...")
    mc_noise = mc_vs_sigma_R(N_POSES_DEFAULT, SR_SWEEP, SIGMA_AZ, SIGMA_PIX, rng)

    print(f"  {'σ_R [cm]':>9}  {'Rot med [°]':>12}  {'Rot p90 [°]':>12}  "
          f"{'Trans med [cm]':>15}  {'Trans p90 [cm]':>15}")
    print("  " + "─" * 68)
    for sr, (rm, rp, tm, tp) in zip(SR_SWEEP, mc_noise):
        print(f"  {sr*100:>9.0f}  {rm:>12.3f}  {rp:>12.3f}  "
              f"{tm*100:>15.2f}  {tp*100:>15.2f}")

    # ── Plot ──────────────────────────────────────────────────────────────────
    out = os.path.join(os.path.dirname(__file__), "calib_cam_radar.png")
    try:
        plot_results(demo, N_SWEEP, mc_n, SR_SWEEP, mc_noise, out)
    except Exception as e:
        print(f"[Plot] {e}")

    print("\n=== Calibration Demo Complete ===")
    print(f"Algorithm : SVD Procrustes (Umeyama)  |  "
          f"N={N_POSES_DEFAULT} poses  |  {N_MC_TRIALS} MC trials")
    print("Dependency: numpy + scipy + matplotlib  (no Isaac Sim required)")


if __name__ == "__main__":
    main()
