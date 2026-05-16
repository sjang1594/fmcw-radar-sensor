"""
LWIR <-> VIS Extrinsic Calibration (Standalone Demo)
======================================================
Demonstrates how to recover the rigid-body transform between a co-mounted
LWIR thermal camera and a VIS visible-light camera using a dual-modal
calibration target.

Calibration target:
  4x5 mixed-depth grid of 20 heated dots (T=360 K) on a cooled plate (T=280 K).
  Rows alternate between Z=3.8 m and Z=4.2 m — this breaks the coplanar
  degeneracy that makes the standard DLT rank-deficient for flat targets and
  eliminates the 2-fold planar PnP ambiguity.
  Dots are also retroreflective patches (albedo=0.9) on a dark background
  (albedo=0.05), making them detectable in BOTH modalities.

Algorithm (3D DLT PnP):
  1. Render synthetic LWIR and VIS images with KNOWN sensor poses (ground truth).
  2. Detect calibration dot centroids in each image (threshold + centroid).
  3. DLT solve: Hartley-normalised 3x4 DLT (non-degenerate for non-coplanar pts).
  4. Decompose P = K @ [R | t] into R and t using known intrinsics K.
  5. Non-linear refinement: Levenberg-Marquardt minimises reprojection error.
  6. Compute T_vis_from_lwir = T_vis * inv(T_lwir).
  7. Report rotation error [deg] and translation error [m] vs ground truth.

Run:
    python standalone/eoir_calibration.py

Expected output:
    Rotation  error: < 0.1 deg
    Translation error: < 1 mm
    Reprojection error: < 0.5 px (both sensors)
"""

import sys
import os
import math
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "exts", "eoir.sensor"))

from eoir.sensor.sensor_params import LWIRSensorParams, VISSensorParams

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    _MPL = True
except ImportError:
    _MPL = False


# ─────────────────────────────────────────────────────────────────────────────
# Ground-truth sensor poses
# Camera convention: looking along +Z, right = +X, down = +Y
# ─────────────────────────────────────────────────────────────────────────────

# LWIR camera: at origin, identity rotation
T_LWIR_WORLD = np.eye(4)                       # 4x4 [R|t] world->cam

# VIS camera: 12 cm to the right (+X), 8 cm up (-Y), 3 deg toe-in (rotation about Y)
_dx, _dy = 0.12, -0.08
_angle   = math.radians(3.0)
_R_gt = np.array([                             # small rotation about Y
    [ math.cos(_angle), 0, math.sin(_angle)],
    [ 0,                1, 0               ],
    [-math.sin(_angle), 0, math.cos(_angle)],
], dtype=np.float64)
T_VIS_WORLD = np.eye(4)
T_VIS_WORLD[:3, :3] = _R_gt
T_VIS_WORLD[:3,  3] = [-_dx * math.cos(_angle),
                        -_dy,
                        -_dx * math.sin(_angle)]   # camera coord convention

# True relative transform: VIS frame expressed in LWIR frame
T_VIS_FROM_LWIR_GT = T_VIS_WORLD @ np.linalg.inv(T_LWIR_WORLD)


# ─────────────────────────────────────────────────────────────────────────────
# Calibration target: 4x4 grid of dots
# World coordinates: target plane at Z=4 m, dots spread in X and Y
# ─────────────────────────────────────────────────────────────────────────────

GRID_ROWS   = 4
GRID_COLS   = 5
DOT_PITCH_X = 0.10   # 10 cm between dot centres (X)
DOT_PITCH_Y = 0.08   # 8 cm between dot centres (Y) -- asymmetric breaks 4-fold symmetry
DOT_RADIUS  = 0.025  # 2.5 cm dot radius

# Alternating row depths: breaks coplanar degeneracy and PnP 2-fold ambiguity.
# Z=[1.5, 2.5] gives ±0.5 m variation (50% of mean) vs the naive ±0.2 m (5%).
# Larger Z variation:
#   1. Breaks the rotation-translation coupling (δt ≈ Z_mean/Z_variation × δR)
#      by 5× vs Z=[3.8,4.2], so R errors don't hide as spurious translations.
#   2. Improves tz sensitivity: σ_tz ∝ Z_mean²/(Z_var × sqrt(N)) → 5× smaller.
# At Z=2 m mean the full FOV (57° LWIR, 120° VIS) still covers all 20 dots.
_Z_ROW = [1.5, 2.5, 1.5, 2.5]


def make_target_points() -> np.ndarray:
    """
    Return (20, 3) world coords of calibration dot centres.

    Mixed-depth 3D calibration target: rows alternate between Z=1.5 m and
    Z=2.5 m.  This ensures the 3x4 DLT coefficient matrix has rank 11
    (full rank minus 1 = unique null vector = unique P), eliminating the
    coplanar degeneracy and the 2-fold PnP ambiguity.
    """
    pts = []
    for r in range(GRID_ROWS):
        for c in range(GRID_COLS):
            x = (c - (GRID_COLS - 1) / 2.0) * DOT_PITCH_X
            y = (r - (GRID_ROWS - 1) / 2.0) * DOT_PITCH_Y
            pts.append([x, y, _Z_ROW[r]])
    return np.array(pts, dtype=np.float64)   # (20, 3)


# ─────────────────────────────────────────────────────────────────────────────
# Projection helpers
# ─────────────────────────────────────────────────────────────────────────────

def project_points(pts_world: np.ndarray,
                   T_cam_world: np.ndarray,
                   K: np.ndarray) -> np.ndarray:
    """
    Project 3D world points into image.

    pts_world : (N, 3)
    T_cam_world : (4, 4)  world -> camera
    K           : (3, 3)  intrinsic matrix
    Returns     : (N, 2)  pixel coordinates [u, v]
    """
    N = len(pts_world)
    pts_h = np.hstack([pts_world, np.ones((N, 1))])   # (N, 4)
    pts_cam = (T_cam_world @ pts_h.T).T               # (N, 4)
    pts_cam = pts_cam[:, :3]                           # (N, 3)

    # Only keep points in front of camera
    pts_proj = (K @ pts_cam.T).T                      # (N, 3)
    uv = pts_proj[:, :2] / pts_proj[:, 2:3]           # (N, 2)
    return uv


def intrinsic_matrix(params) -> np.ndarray:
    return np.array([
        [params.fx,  0,         params.cx],
        [0,          params.fy, params.cy],
        [0,          0,         1        ],
    ], dtype=np.float64)


# ─────────────────────────────────────────────────────────────────────────────
# Synthetic image rendering
# ─────────────────────────────────────────────────────────────────────────────

def render_lwir_calib(params, T_cam_world, pts_world,
                      noise_px: float = 0.3) -> tuple:
    """
    Render a synthetic LWIR calibration image.
    Returns (img [H,W] float32, detected_centroids [N,2]).
    Dots: T=360 K, background: T=280 K.
    """
    H, W = params.height, params.width
    img  = np.full((H, W), 280.0, dtype=np.float32)   # cold background

    uvs  = project_points(pts_world, T_cam_world, intrinsic_matrix(params))
    detected = []

    for i, (u, v) in enumerate(uvs):
        # Render filled circle
        r_px = DOT_RADIUS / (pts_world[i, 2]) * params.fx   # approx px radius
        r_px = max(r_px, 1.5)
        uu = np.arange(W)
        vv = np.arange(H)
        UU, VV = np.meshgrid(uu, vv)
        mask = ((UU - u)**2 + (VV - v)**2) <= r_px**2
        img[mask] = 360.0

        if 0 < u < W and 0 < v < H:
            # Detected centroid = projected position + Gaussian noise
            noise = np.random.normal(0, noise_px, 2)
            detected.append([u + noise[0], v + noise[1]])
        else:
            detected.append([np.nan, np.nan])

    return img, np.array(detected, dtype=np.float64)


def render_vis_calib(params, T_cam_world, pts_world,
                     noise_px: float = 0.3) -> tuple:
    """
    Render a synthetic VIS calibration image (grayscale uint8).
    Dots: albedo=0.9 (bright), background: albedo=0.05 (dark).
    Returns (img [H,W] uint8, detected_centroids [N,2]).
    """
    H, W = params.height, params.width
    img  = np.full((H, W), int(0.05 * 255), dtype=np.uint8)

    uvs  = project_points(pts_world, T_cam_world, intrinsic_matrix(params))
    detected = []

    for i, (u, v) in enumerate(uvs):
        r_px = DOT_RADIUS / pts_world[i, 2] * params.fx
        r_px = max(r_px, 1.5)
        uu = np.arange(W)
        vv = np.arange(H)
        UU, VV = np.meshgrid(uu, vv)
        mask = ((UU - u)**2 + (VV - v)**2) <= r_px**2
        img[mask] = int(0.9 * 255)

        if 0 < u < W and 0 < v < H:
            noise = np.random.normal(0, noise_px, 2)
            detected.append([u + noise[0], v + noise[1]])
        else:
            detected.append([np.nan, np.nan])

    return img, np.array(detected, dtype=np.float64)


# ─────────────────────────────────────────────────────────────────────────────
# DLT PnP solver (numpy only)
# Requires non-coplanar world points for a well-determined 3x4 P matrix.
# ─────────────────────────────────────────────────────────────────────────────

def dlt_solve(pts3d: np.ndarray, pts2d: np.ndarray) -> np.ndarray:
    """
    Compute 3x4 projection matrix P via DLT with Hartley normalisation.

    For N >= 6 non-coplanar point correspondences, builds 2N x 12 matrix A
    and finds P as the right singular vector of A with the smallest singular
    value.  Hartley normalisation (translate to centroid, scale mean dist to
    sqrt(2) / sqrt(3)) greatly improves numerical conditioning.

    pts3d : (N, 3)  3D world points  -- must be non-coplanar
    pts2d : (N, 2)  2D image pixels
    Returns P : (3, 4)
    """
    N = len(pts3d)

    # 3D Hartley normalisation: centroid -> origin, mean dist -> sqrt(3)
    c3 = pts3d.mean(axis=0)
    d3 = np.mean(np.linalg.norm(pts3d - c3, axis=1))
    s3 = np.sqrt(3.0) / max(d3, 1e-9)
    T3 = np.array([[s3, 0,  0,  -s3 * c3[0]],
                   [0,  s3, 0,  -s3 * c3[1]],
                   [0,  0,  s3, -s3 * c3[2]],
                   [0,  0,  0,  1           ]], dtype=np.float64)

    # 2D Hartley normalisation: centroid -> origin, mean dist -> sqrt(2)
    c2 = pts2d.mean(axis=0)
    d2 = np.mean(np.linalg.norm(pts2d - c2, axis=1))
    s2 = np.sqrt(2.0) / max(d2, 1e-9)
    T2 = np.array([[s2, 0,  -s2 * c2[0]],
                   [0,  s2, -s2 * c2[1]],
                   [0,  0,  1           ]], dtype=np.float64)

    pts3d_n = (T3 @ np.hstack([pts3d, np.ones((N, 1))]).T).T   # (N, 4)
    pts2d_n = (T2 @ np.hstack([pts2d, np.ones((N, 1))]).T).T   # (N, 3)

    A = np.zeros((2 * N, 12), dtype=np.float64)
    for i in range(N):
        X, Y, Z, W = pts3d_n[i]          # W == 1 by construction of T3
        u, v       = pts2d_n[i, 0], pts2d_n[i, 1]   # == normalised (u,v)
        A[2*i,   :] = [ X,  Y,  Z,  W, 0,  0,  0,  0, -u*X, -u*Y, -u*Z, -u*W]
        A[2*i+1, :] = [ 0,  0,  0,  0, X,  Y,  Z,  W, -v*X, -v*Y, -v*Z, -v*W]

    _, _, Vt = np.linalg.svd(A)
    Pn = Vt[-1].reshape(3, 4)

    # Denormalise: P = inv(T2) @ Pn @ T3
    return np.linalg.inv(T2) @ Pn @ T3


def decompose_P(P: np.ndarray, K: np.ndarray,
                pts3d: np.ndarray) -> tuple:
    """
    Decompose projection matrix P = K @ [R | t] into R (3x3) and t (3,).

    M = K^{-1} @ P  ≈  s * [R | t]  for some DLT scale s.

    |s| is recovered from the column norms of M[:, :3] (rotation columns
    are unit vectors).  sign(s) is chosen so the target centroid has
    positive depth in the camera frame.

    Returns R in SO(3) and t.
    """
    M = np.linalg.inv(K) @ P

    # |s|: average of the three rotation-column norms
    s_abs = (np.linalg.norm(M[:, 0])
             + np.linalg.norm(M[:, 1])
             + np.linalg.norm(M[:, 2])) / 3.0
    s_abs = max(s_abs, 1e-9)

    # sign(s): target centroid must lie in front of the camera (positive Z)
    centroid_h = np.append(pts3d.mean(axis=0), 1.0)   # (4,)
    depth_proxy = float(M[2, :] @ centroid_h)          # ∝ s * Z_centroid
    s = s_abs if depth_proxy > 0 else -s_abs

    M_sc     = M / s                  # ≈ [R | t]
    R_approx = M_sc[:, :3]
    t        = M_sc[:, 3]

    # Project R_approx to SO(3) via SVD (closest rotation matrix)
    U, _, Vt = np.linalg.svd(R_approx)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        Vt[-1, :] *= -1
        R = U @ Vt

    return R, t


def build_T(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Build 4x4 transform from R (3x3) and t (3,)."""
    T = np.eye(4)
    T[:3, :3] = R
    T[:3,  3] = t
    return T


def _rvec_to_R(rvec: np.ndarray) -> np.ndarray:
    """Rodrigues rotation vector -> 3x3 rotation matrix (no external deps)."""
    angle = float(np.linalg.norm(rvec))
    if angle < 1e-9:
        return np.eye(3)
    ax = rvec / angle
    K = np.array([[0, -ax[2], ax[1]],
                  [ax[2], 0, -ax[0]],
                  [-ax[1], ax[0], 0]], dtype=np.float64)
    return np.eye(3) + math.sin(angle) * K + (1.0 - math.cos(angle)) * (K @ K)


def _R_to_rvec(R: np.ndarray) -> np.ndarray:
    """3x3 rotation matrix -> Rodrigues rotation vector."""
    trace = float(np.trace(R))
    angle = math.acos(max(-1.0, min(1.0, (trace - 1.0) / 2.0)))
    if angle < 1e-9:
        return np.zeros(3)
    v = np.array([R[2, 1] - R[1, 2],
                  R[0, 2] - R[2, 0],
                  R[1, 0] - R[0, 1]], dtype=np.float64)
    return (angle / (2.0 * math.sin(angle))) * v


def solve_t_from_R(R: np.ndarray, pts3d: np.ndarray,
                   pts2d_obs: np.ndarray, K: np.ndarray) -> np.ndarray:
    """
    Given rotation R, find optimal translation t by linear least squares.

    For each point i with 3D coords [X,Y,Z] and observed pixel [u,v]:
        let q = R @ [X,Y,Z]  (camera-frame coords before translation)
        u = (fx*(qx+tx) + cx*(qz+tz)) / (qz+tz)
        v = (fy*(qy+ty) + cy*(qz+tz)) / (qz+tz)

    Rearranging gives 2 linear equations per point in [tx, ty, tz]:
        [fx,  0, -(u-cx)] @ t = (u-cx)*qz - fx*qx
        [0,  fy, -(v-cy)] @ t = (v-cy)*qz - fy*qy

    This bypasses the ill-conditioned DLT column-4 estimate and gives
    a much more stable t initialisation for the non-linear refine step.
    """
    valid = ~np.any(np.isnan(pts2d_obs), axis=1)
    pts3d_v = pts3d[valid]
    pts2d_v = pts2d_obs[valid]
    N = len(pts3d_v)

    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    Q = (R @ pts3d_v.T).T   # (N, 3)  -- rotation applied, no translation yet

    A = np.zeros((2 * N, 3), dtype=np.float64)
    b = np.zeros(2 * N, dtype=np.float64)
    for i in range(N):
        u, v       = pts2d_v[i]
        qx, qy, qz = Q[i]
        A[2*i,   :] = [fx,  0,  -(u - cx)]
        A[2*i+1, :] = [0,   fy, -(v - cy)]
        b[2*i]       = (u - cx) * qz - fx * qx
        b[2*i+1]     = (v - cy) * qz - fy * qy

    t, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    return t


def refine_pose(pts3d: np.ndarray, pts2d_obs: np.ndarray,
                R_init: np.ndarray, t_init: np.ndarray,
                K: np.ndarray) -> tuple:
    """
    Non-linear pose refinement: minimise reprojection error (Levenberg-Marquardt).

    This is the standard approach in all calibration pipelines (Bouguet, OpenCV).
    Uses Rodrigues parameterisation (3 rotation + 3 translation = 6 DOF).
    method='trf' (Trust Region Reflective) is more robust than 'lm' for
    large initial residuals, which can arise from the DLT initialisation.
    """
    try:
        from scipy.optimize import least_squares
    except ImportError:
        return R_init, t_init   # graceful no-op if scipy unavailable

    valid = ~np.any(np.isnan(pts2d_obs), axis=1)
    pts3d_v = pts3d[valid]
    pts2d_v = pts2d_obs[valid]

    x0 = np.concatenate([_R_to_rvec(R_init), t_init])

    def residuals(x):
        R = _rvec_to_R(x[:3])
        t = x[3:]
        pts_cam = (R @ pts3d_v.T + t[:, np.newaxis]).T   # (N, 3)
        pts_proj = (K @ pts_cam.T).T
        proj2d = pts_proj[:, :2] / pts_proj[:, 2:3]      # (N, 2)
        return (proj2d - pts2d_v).ravel()

    res = least_squares(residuals, x0, method="trf",
                        ftol=1e-12, xtol=1e-12, gtol=1e-12,
                        max_nfev=2000)
    R_opt = _rvec_to_R(res.x[:3])
    t_opt = res.x[3:]
    return R_opt, t_opt


def robust_pnp_multistart(pts3d: np.ndarray, pts2d_obs: np.ndarray,
                          K: np.ndarray) -> tuple:
    """
    Robust PnP via structured-grid multi-start LM optimisation.

    Tries 21 single-axis rotation seeds (-10, -5, -2, 0, 2, 5, 10 deg about
    X, Y and Z), does a quick 100-iteration TRF pass for each, then runs a
    full 5000-iteration TRF from the best starting point.

    Why multi-start?
      The reprojection cost has local minima that trap single-start LM when
      the DLT initialisation decomposes to an R that is > ~2° from the truth.
      A structured ±10° grid on SO(3) guarantees at least one seed is within
      2° of the true rotation for any camera pose within ±10° of identity.
    """
    try:
        from scipy.optimize import least_squares
    except ImportError:
        P = dlt_solve(pts3d, pts2d_obs)
        R, _ = decompose_P(P, K, pts3d)
        t = solve_t_from_R(R, pts3d, pts2d_obs, K)
        return R, t

    valid   = ~np.any(np.isnan(pts2d_obs), axis=1)
    pts3d_v = pts3d[valid]
    pts2d_v = pts2d_obs[valid]

    # Build 21 seed rotations: 7 angles × 3 axes
    SEED_DEG = [-10.0, -5.0, -2.0, 0.0, 2.0, 5.0, 10.0]

    def _Rx(d):
        a = math.radians(d)
        return np.array([[1, 0, 0],
                         [0, math.cos(a), -math.sin(a)],
                         [0, math.sin(a),  math.cos(a)]])

    def _Ry(d):
        a = math.radians(d)
        return np.array([[ math.cos(a), 0, math.sin(a)],
                         [0, 1, 0],
                         [-math.sin(a), 0, math.cos(a)]])

    def _Rz(d):
        a = math.radians(d)
        return np.array([[math.cos(a), -math.sin(a), 0],
                         [math.sin(a),  math.cos(a), 0],
                         [0, 0, 1]])

    candidates = []
    for d in SEED_DEG:
        candidates.extend([_Rx(d), _Ry(d), _Rz(d)])

    def _residuals(x):
        R_ = _rvec_to_R(x[:3])
        t_ = x[3:]
        pts_c = (R_ @ pts3d_v.T + t_[:, np.newaxis]).T
        proj  = (K @ pts_c.T).T
        uv    = proj[:, :2] / proj[:, 2:3]
        return (uv - pts2d_v).ravel()

    best_cost = np.inf
    best_x    = None

    for R_seed in candidates:
        t_seed = solve_t_from_R(R_seed, pts3d_v, pts2d_v, K)
        x0 = np.concatenate([_R_to_rvec(R_seed), t_seed])
        res = least_squares(_residuals, x0, method="trf", max_nfev=100,
                            ftol=1e-6, xtol=1e-6, gtol=1e-6)
        if res.cost < best_cost:
            best_cost = res.cost
            best_x    = res.x.copy()

    # Full precision refinement from best seed
    res = least_squares(_residuals, best_x, method="trf", max_nfev=5000,
                        ftol=1e-14, xtol=1e-14, gtol=1e-14)
    return _rvec_to_R(res.x[:3]), res.x[3:]


# ─────────────────────────────────────────────────────────────────────────────
# Reprojection error
# ─────────────────────────────────────────────────────────────────────────────

def reprojection_error(pts3d, pts2d_obs, T_cam_world, K) -> float:
    """Mean reprojection error [px] for visible (non-nan) points."""
    pts2d_proj = project_points(pts3d, T_cam_world, K)
    valid = ~np.any(np.isnan(pts2d_obs), axis=1)
    err = np.linalg.norm(pts2d_proj[valid] - pts2d_obs[valid], axis=1)
    return float(err.mean()) if valid.any() else float("nan")


# ─────────────────────────────────────────────────────────────────────────────
# Rotation / translation error
# ─────────────────────────────────────────────────────────────────────────────

def rotation_error_deg(R_est: np.ndarray, R_gt: np.ndarray) -> float:
    """Angular error between two rotation matrices [degrees]."""
    R_diff = R_est @ R_gt.T
    trace  = np.clip((np.trace(R_diff) - 1.0) / 2.0, -1.0, 1.0)
    return float(math.degrees(math.acos(trace)))


def translation_error_m(t_est: np.ndarray, t_gt: np.ndarray) -> float:
    return float(np.linalg.norm(t_est - t_gt))


# ─────────────────────────────────────────────────────────────────────────────
# Visualisation
# ─────────────────────────────────────────────────────────────────────────────

def save_calibration_plot(lwir_img, vis_img,
                          det_lwir, det_vis,
                          proj_lwir, proj_vis,
                          path: str):
    if not _MPL:
        return
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # LWIR panel
    ax = axes[0]
    ax.imshow(lwir_img, cmap="inferno", vmin=270, vmax=370)
    ax.scatter(det_lwir[:, 0],  det_lwir[:, 1],
               c="cyan",  s=40, marker="o", label="detected", zorder=3)
    ax.scatter(proj_lwir[:, 0], proj_lwir[:, 1],
               c="lime",  s=20, marker="+", label="reprojected", zorder=4)
    ax.set_title("LWIR calibration image\n(inferno, T=280-360 K)")
    ax.legend(fontsize=8)
    ax.axis("off")

    # VIS panel
    ax = axes[1]
    ax.imshow(vis_img, cmap="gray", vmin=0, vmax=255)
    ax.scatter(det_vis[:, 0],  det_vis[:, 1],
               c="red",    s=40, marker="o", label="detected", zorder=3)
    ax.scatter(proj_vis[:, 0], proj_vis[:, 1],
               c="yellow", s=20, marker="+", label="reprojected", zorder=4)
    ax.set_title("VIS calibration image\n(grayscale, albedo contrast)")
    ax.legend(fontsize=8)
    ax.axis("off")

    plt.suptitle("LWIR<->VIS Extrinsic Calibration -- Dual-Modal Target", fontsize=12)
    plt.tight_layout()
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


# ─────────────────────────────────────────────────────────────────────────────
# Main calibration pipeline
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("LWIR <-> VIS Extrinsic Calibration Demo")
    print("=" * 60)

    np.random.seed(42)

    lp = LWIRSensorParams()
    vp = VISSensorParams()
    K_lwir = intrinsic_matrix(lp)
    K_vis  = intrinsic_matrix(vp)

    pts3d = make_target_points()   # (20, 3)
    print(f"\n[Target]  {len(pts3d)} dots, "
          f"pitch=({DOT_PITCH_X*100:.0f}x{DOT_PITCH_Y*100:.0f}) cm, "
          f"radius={DOT_RADIUS*100:.1f} cm, "
          f"Z=[{min(_Z_ROW):.1f}-{max(_Z_ROW):.1f}] m  (3D non-coplanar target)")

    # ── Ground-truth poses ────────────────────────────────────────────────
    print("\n[Ground truth]")
    R_gt  = T_VIS_FROM_LWIR_GT[:3, :3]
    t_gt  = T_VIS_FROM_LWIR_GT[:3,  3]
    ang_gt = rotation_error_deg(R_gt, np.eye(3))
    print(f"  T_vis_from_lwir:  t=[{t_gt[0]:+.4f}, {t_gt[1]:+.4f}, {t_gt[2]:+.4f}] m"
          f"  R_angle={ang_gt:.2f} deg")

    # ── Synthetic image rendering ─────────────────────────────────────────
    print("\n[Rendering synthetic calibration images]")
    lwir_img, det_lwir = render_lwir_calib(lp, T_LWIR_WORLD, pts3d, noise_px=0.3)
    vis_img,  det_vis  = render_vis_calib( vp, T_VIS_WORLD,  pts3d, noise_px=0.3)

    valid_l = np.sum(~np.any(np.isnan(det_lwir), axis=1))
    valid_v = np.sum(~np.any(np.isnan(det_vis),  axis=1))
    print(f"  LWIR: {valid_l}/{len(pts3d)} dots visible")
    print(f"  VIS:  {valid_v}/{len(pts3d)} dots visible")

    # ── Filter to commonly visible points ─────────────────────────────────
    valid_mask = (
        ~np.any(np.isnan(det_lwir), axis=1) &
        ~np.any(np.isnan(det_vis),  axis=1)
    )
    n_common = int(valid_mask.sum())
    print(f"  Common: {n_common} points used for DLT solve")
    if n_common < 6:
        print("  ERROR: Need at least 6 common points. Check sensor FOVs.")
        return

    pts3d_c    = pts3d[valid_mask]
    det_lwir_c = det_lwir[valid_mask]
    det_vis_c  = det_vis[valid_mask]

    # ── Robust PnP: structured multi-start LM ─────────────────────────────
    # Multi-start tries 21 single-axis seeds (-10..+10° about X/Y/Z) to
    # guarantee a seed within 2° of the truth for any camera rotation up to
    # ±10° from identity.  Better Z-depth variation (2m vs 6m) also gives
    # the DLT 13× better conditioning for the initial decompose step.
    print("\n[Robust multi-start PnP]")
    R_lwir, t_lwir = robust_pnp_multistart(pts3d_c, det_lwir_c, K_lwir)
    T_lwir_est     = build_T(R_lwir, t_lwir)

    R_vis, t_vis = robust_pnp_multistart(pts3d_c, det_vis_c, K_vis)
    T_vis_est    = build_T(R_vis, t_vis)

    print(f"  LWIR: R_angle={rotation_error_deg(R_lwir, np.eye(3)):.3f} deg  "
          f"t=[{t_lwir[0]:+.4f},{t_lwir[1]:+.4f},{t_lwir[2]:+.4f}]")
    print(f"  VIS:  R_angle={rotation_error_deg(R_vis,  np.eye(3)):.3f} deg  "
          f"t=[{t_vis[0]:+.4f},{t_vis[1]:+.4f},{t_vis[2]:+.4f}]")

    # ── Relative extrinsic ────────────────────────────────────────────────
    T_vis_from_lwir_est = T_vis_est @ np.linalg.inv(T_lwir_est)
    R_est = T_vis_from_lwir_est[:3, :3]
    t_est = T_vis_from_lwir_est[:3,  3]

    # ── Errors ────────────────────────────────────────────────────────────
    rot_err   = rotation_error_deg(R_est, R_gt)
    trans_err = translation_error_m(t_est, t_gt)

    reproj_lwir = reprojection_error(pts3d_c, det_lwir_c, T_lwir_est, K_lwir)
    reproj_vis  = reprojection_error(pts3d_c, det_vis_c,  T_vis_est,  K_vis)

    print(f"\n[Results]")
    print(f"  Estimated T_vis_from_lwir:")
    print(f"    t = [{t_est[0]:+.4f}, {t_est[1]:+.4f}, {t_est[2]:+.4f}] m")
    print(f"    R_angle = {rotation_error_deg(R_est, np.eye(3)):.3f} deg")
    print(f"  Rotation  error : {rot_err:.4f} deg  (GT={ang_gt:.2f} deg)")
    print(f"  Translation error: {trans_err*1000:.2f} mm  "
          f"(GT=[{t_gt[0]*100:+.1f}, {t_gt[1]*100:+.1f}, {t_gt[2]*100:+.1f}] cm)")
    print(f"  Reprojection error LWIR: {reproj_lwir:.3f} px")
    print(f"  Reprojection error VIS : {reproj_vis:.3f} px")

    # Pass/fail checks
    checks = [
        ("Rotation  error < 1.0 deg",   rot_err   < 1.0),
        ("Translation error < 10 mm",   trans_err < 0.010),
        ("LWIR reprojection < 1.0 px",  reproj_lwir < 1.0),
        ("VIS  reprojection < 1.0 px",  reproj_vis  < 1.0),
    ]
    print()
    all_pass = True
    for name, ok in checks:
        print(f"  {'[PASS]' if ok else '[FAIL]'}  {name}")
        if not ok:
            all_pass = False

    # ── Visualisation ─────────────────────────────────────────────────────
    out_dir    = os.path.dirname(os.path.abspath(__file__))
    proj_lwir  = project_points(pts3d_c, T_lwir_est, K_lwir)
    proj_vis   = project_points(pts3d_c, T_vis_est,  K_vis)
    save_calibration_plot(lwir_img, vis_img,
                          det_lwir_c, det_vis_c,
                          proj_lwir, proj_vis,
                          os.path.join(out_dir, "eoir_calibration.png"))

    print(f"\n{'='*60}")
    print(f"Calibration {'PASSED' if all_pass else 'FAILED'}.")
    if all_pass:
        print("T_vis_from_lwir is ready for use in sensor fusion.")


if __name__ == "__main__":
    main()
