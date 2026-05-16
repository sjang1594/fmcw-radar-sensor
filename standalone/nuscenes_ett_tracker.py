"""
Phase 27 -- Extended Target Tracking (Random Matrix Model)
===========================================================
Phases 18-26 treat each object as a *point target*: the radar cluster is
reduced to a single centroid before any KF update.  When a target is large
(truck, bus) or the radar is high-resolution (4D, Phase 20), a single object
produces many reflection points spread over its physical extent.
Collapsing to a centroid discards this spatial information.

The **Random Matrix (RM)** model (Granström & Orguner, IEEE TAES 2012) tracks
both the kinematic state *and* the spatial extent of each target:

    Kinematic: m = [px, py, vx, vy],  P (Gaussian)
    Extent:    X  ~ Inverse-Wishart(ν, V)
               E[X] = V / (ν - 2d - 2)     d=2 → denominator = ν - 6

The extent matrix X encodes the spatial spread of reflections as an ellipse.
Unlike the point-target KF, the RM update uses ALL radar returns attributed to
a target in one step.

Process model:
    m_{k|k-1} = F m_{k-1}
    P_{k|k-1} = F P_{k-1} F^T + Q
    ν_{k|k-1} = 6 + exp(-dt/τ) (ν_{k-1} - 6)    [IW degrees-of-freedom decay]
    V_{k|k-1} = (ν_{k|k-1} - 6)/(ν_{k-1} - 6) · V_{k-1}  [preserves E[X]]

Update given measurement set Z = {z_1,...,z_n}:
    z̄  = (1/n) Σ z_i
    Z̃  = Σ (z_i - z̄)(z_i - z̄)^T          [within-cluster scatter]
    S   = (1/n) H P H^T + E[X]              [innovation covariance]
    K   = P H^T S^{-1}                       [Kalman gain]
    ε   = z̄ - H m
    m   = m + K ε
    P   = (I - KH) P
    ν   = ν + n
    N   = S^{-1/2} ε ε^T (S^{-1/2})^T      [innovation outer product in extent space]
    V   = V + Z̃ + N                         [IW scale update]

Baseline: CV-EKF (Phase 18) using cluster centroids (position only).
ETT:      Random Matrix tracker using raw radar point clouds.

Synthetic scene: 3 targets with known physical extents.
  big_truck  : semi-axes (3.0m, 1.25m), ~8 pts/frame  (max extent benefit)
  sedan      : semi-axes (2.0m, 0.9m),  ~5 pts/frame
  pedestrian : semi-axes (0.3m, 0.3m),  ~2 pts/frame  (point-like, control)

Outputs:
    nuscenes_ett_bev.png    -- BEV: CV-EKF (left) | ETT with ellipses (right)
    nuscenes_ett_metrics.png -- MOTA/MOTP + FP/FN bars
    nuscenes_ett_extent.png  -- Estimated ellipse area vs GT area per target (unique)

Run:
    python standalone/nuscenes_ett_tracker.py --synthetic
    python standalone/nuscenes_ett_tracker.py --dataroot data/v1.0-mini
"""

import argparse
import math
import os
import sys
import numpy as np
from scipy.optimize import linear_sum_assignment

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    _MPL = True
except ImportError:
    _MPL = False


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SIGMA_XY       = 0.50    # per-point measurement noise [m]
SIGMA_V        = 0.30    # velocity noise [m/s]
GATE_DIST      = 5.0     # Hungarian centroid gate [m]
EXTENT_GATE_M  = 8.0     # raw-point gate for ETT assignment [m]
EVAL_THRESHOLD = 2.0     # MOTA matching threshold [m]
MAX_MISS       = 3
MAX_RANGE      = 50.0
BIRTH_MIN      = 2

# IW parameters
NU_INIT        = 20      # initial IW degrees-of-freedom (>> 6 = min for d=2)
SIGMA_EXT_INIT = 2.0     # initial extent std [m] → E[X] = σ² I
TAU_EXTENT     = 5.0     # extent memory constant [s]  (larger = slower forgetting)
_D             = 2       # measurement dimension
_IW_MIN_DOF    = _D * 2 + 2 + 1  # = 7, minimum ν for numerically stable E[X]
_EX_DENOM      = _D * 2 + 2      # = 6 → E[X] = V / (ν - 6)

TRACK_CATEGORIES   = ("vehicle", "human.pedestrian", "vehicle.bicycle")
RADAR_CHANNELS = [
    "RADAR_FRONT", "RADAR_FRONT_LEFT", "RADAR_FRONT_RIGHT",
    "RADAR_BACK_LEFT", "RADAR_BACK_RIGHT",
]

# ---------------------------------------------------------------------------
# Kalman matrices (CV kinematic model)
# ---------------------------------------------------------------------------

_Q_CV    = np.diag([0.25, 0.25, 1.0, 1.0])
_R_PT    = np.diag([SIGMA_XY**2, SIGMA_XY**2])   # per-point measurement noise
_P_BIRTH = np.diag([SIGMA_XY**2*9, SIGMA_XY**2*9, SIGMA_V**2*9, SIGMA_V**2*9])
_V_INIT  = (NU_INIT - _EX_DENOM) * SIGMA_EXT_INIT**2 * np.eye(2)
_H       = np.array([[1., 0., 0., 0.], [0., 1., 0., 0.]])


def _F(dt):
    return np.array([[1., 0., dt, 0.],
                     [0., 1., 0., dt],
                     [0., 0., 1., 0.],
                     [0., 0., 0., 1.]])


def _inv_sqrt_2x2(S: np.ndarray) -> np.ndarray:
    """Symmetric matrix square root of S^{-1} for 2×2 PD matrix."""
    eigvals, eigvecs = np.linalg.eigh(S)
    eigvals_safe = np.maximum(eigvals, 1e-10)
    return eigvecs @ np.diag(1.0 / np.sqrt(eigvals_safe)) @ eigvecs.T


# ---------------------------------------------------------------------------
# Track classes
# ---------------------------------------------------------------------------

class CvEkfTrack:
    """Phase 18 baseline: point-target CV-EKF, update with cluster centroid."""

    _next_id = 0

    def __init__(self, pos_xy, vel_xy):
        self.track_id   = CvEkfTrack._next_id
        CvEkfTrack._next_id += 1
        self.x          = np.array([pos_xy[0], pos_xy[1],
                                    vel_xy[0],  vel_xy[1]])
        self.P          = _P_BIRTH.copy()
        self.miss_count = 0

    def predict(self, dt):
        F     = _F(dt)
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + _Q_CV

    def update(self, pos_xy):
        S     = _H @ self.P @ _H.T + _R_PT
        K     = self.P @ _H.T @ np.linalg.inv(S)
        self.x = self.x + K @ (np.asarray(pos_xy) - self.x[:2])
        self.P = (np.eye(4) - K @ _H) @ self.P
        self.miss_count = 0

    @property
    def pos(self): return self.x[:2].copy()

    @property
    def vel(self): return self.x[2:4].copy()


class EttTrack:
    """
    Extended Target Track using the Random Matrix model.
    Kinematic state: m=[px,py,vx,vy], P (Gaussian)
    Extent state:    IW(ν, V),  E[X] = V / (ν - 6)
    """

    _next_id = 0

    def __init__(self, pos_xy, vel_xy):
        self.track_id   = EttTrack._next_id
        EttTrack._next_id += 1
        self.m          = np.array([pos_xy[0], pos_xy[1],
                                    vel_xy[0],  vel_xy[1]], dtype=np.float64)
        self.P          = _P_BIRTH.copy()
        self.nu         = float(NU_INIT)
        self.V          = _V_INIT.copy()
        self.miss_count = 0

    def predict(self, dt: float):
        # Kinematic predict
        F     = _F(dt)
        self.m = F @ self.m
        self.P = F @ self.P @ F.T + _Q_CV

        # IW predict: decay degrees-of-freedom, preserve E[X]
        old_excess = max(self.nu - _EX_DENOM, 1e-6)
        decay      = math.exp(-dt / TAU_EXTENT)
        new_excess = max(decay * old_excess, _IW_MIN_DOF - _EX_DENOM)
        ratio      = new_excess / old_excess
        self.nu    = _EX_DENOM + new_excess
        self.V     = ratio * self.V

    def _update_single_point(self, z: np.ndarray):
        """Fallback: standard EKF update with a single measurement point."""
        S = _H @ self.P @ _H.T + _R_PT
        K = self.P @ _H.T @ np.linalg.inv(S)
        self.m = self.m + K @ (z - self.m[:2])
        self.P = (np.eye(4) - K @ _H) @ self.P
        self.miss_count = 0

    def update(self, pts_2xN: np.ndarray):
        """
        Random Matrix update using n >= 1 measurement points.
        pts_2xN : shape (2, n) — all raw radar returns attributed to this track
        """
        n = pts_2xN.shape[1]
        if n == 0:
            self.miss_count += 1
            return
        if n == 1:
            self._update_single_point(pts_2xN[:, 0])
            return

        # --- measurement statistics ----------------------------------------
        z_bar  = pts_2xN.mean(axis=1)           # [2]
        delta  = pts_2xN - z_bar[:, None]       # [2, n]
        Z_tild = delta @ delta.T                 # [2, 2] scatter matrix

        # --- expected extent -----------------------------------------------
        X_est  = self.V / max(self.nu - _EX_DENOM, 1e-6)   # E[X], [2,2]

        # --- innovation covariance -----------------------------------------
        S = (1.0 / n) * (_H @ self.P @ _H.T) + X_est + 1e-6 * np.eye(2)

        # --- Kalman gain and kinematic update --------------------------------
        K     = self.P @ _H.T @ np.linalg.inv(S)
        eps   = z_bar - self.m[:2]
        self.m = self.m + K @ eps
        self.P = (np.eye(4) - K @ _H) @ self.P

        # --- IW update -------------------------------------------------------
        self.nu = self.nu + n

        # N = S^{-1/2} eps eps^T (S^{-1/2})^T  (scaled innovation outer product)
        S_inv_half = _inv_sqrt_2x2(S)
        eps_tilde  = S_inv_half @ eps            # [2]
        N          = np.outer(eps_tilde, eps_tilde)

        self.V = self.V + Z_tild + N
        self.V = 0.5 * (self.V + self.V.T) + 1e-6 * np.eye(2)  # symmetry + PD
        self.miss_count = 0

    @property
    def pos(self):
        return self.m[:2].copy()

    @property
    def vel(self):
        return self.m[2:4].copy()

    @property
    def extent_matrix(self) -> np.ndarray:
        """Expected extent E[X] = V / (ν - 6)  [2×2]."""
        return self.V / max(self.nu - _EX_DENOM, 1e-6)

    def extent_ellipse_params(self):
        """
        Returns (center, width, height, angle_deg) for matplotlib Ellipse patch.
        Semi-axes = 2*sqrt(eigenvalue) → 95% confidence interval of a Gaussian
        with covariance E[X].
        """
        X  = self.extent_matrix
        eigvals, eigvecs = np.linalg.eigh(X)
        eigvals = np.maximum(eigvals, 1e-8)
        major_idx = np.argmax(eigvals)
        minor_idx = 1 - major_idx
        # Full axes (diameter)
        w = 2.0 * 2.0 * math.sqrt(eigvals[major_idx])
        h = 2.0 * 2.0 * math.sqrt(eigvals[minor_idx])
        angle = math.degrees(math.atan2(eigvecs[1, major_idx],
                                         eigvecs[0, major_idx]))
        return self.pos, w, h, angle

    def extent_area(self) -> float:
        """Area of the estimated extent ellipse = π√det(E[X])."""
        X = self.extent_matrix
        return float(math.pi * math.sqrt(max(np.linalg.det(X), 0)))


# ---------------------------------------------------------------------------
# Birth buffer (same as Phases 25-26)
# ---------------------------------------------------------------------------

class _BirthCandidate:
    def __init__(self, pos, vel):
        self.pos = pos.copy()
        self.vel = vel.copy()
        self.age = 1


def _update_birth_buf(candidates, unmatched_clusters, gate=3.0):
    ready    = []
    survived = []
    if candidates and unmatched_clusters:
        cp   = np.array([c.pos for c in candidates])
        dp   = np.array([cl["pos_xy"] for cl in unmatched_clusters])
        cost = np.linalg.norm(cp[:, None, :] - dp[None, :, :], axis=2)
        ri, ci = linear_sum_assignment(cost)
        matched_c = set(); matched_d = set()
        for r, c in zip(ri, ci):
            if cost[r, c] <= gate:
                matched_c.add(r); matched_d.add(c)
                cand = candidates[r]
                cand.pos = unmatched_clusters[c]["pos_xy"].copy()
                cand.vel = unmatched_clusters[c]["vel_xy"].copy()
                cand.age += 1
                (ready if cand.age >= BIRTH_MIN else survived).append(cand)
        for i, cl in enumerate(unmatched_clusters):
            if i not in matched_d:
                survived.append(_BirthCandidate(cl["pos_xy"], cl["vel_xy"]))
    else:
        for cl in unmatched_clusters:
            survived.append(_BirthCandidate(cl["pos_xy"], cl["vel_xy"]))
    return survived, ready


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def quat_to_rot(q) -> np.ndarray:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return np.array([
        [1 - 2*(y*y+z*z),   2*(x*y-z*w),   2*(x*z+y*w)],
        [  2*(x*y+z*w), 1 - 2*(x*x+z*z),   2*(y*z-x*w)],
        [  2*(x*z-y*w),   2*(y*z+x*w), 1 - 2*(x*x+y*y)],
    ], dtype=np.float64)


def se3_transform(pts_3xN, R, t):
    return R @ pts_3xN + t[:, None]


def cluster_radar_points(pts_world, vel_world, radius=1.5):
    if pts_world.shape[1] == 0:
        return []
    used     = np.zeros(pts_world.shape[1], dtype=bool)
    clusters = []
    for i in range(pts_world.shape[1]):
        if used[i]:
            continue
        dists   = np.hypot(pts_world[0] - pts_world[0, i],
                           pts_world[1] - pts_world[1, i])
        members = (~used) & (dists < radius)
        used   |= members
        clusters.append({
            "pos_xy": pts_world[:2, members].mean(axis=1),
            "vel_xy": vel_world[:2, members].mean(axis=1),
            "count":  int(members.sum()),
        })
    return clusters


def _hungarian_match(track_pos, det_pos, gate):
    if len(track_pos) == 0 or len(det_pos) == 0:
        return [], list(range(len(track_pos))), list(range(len(det_pos)))
    cost = np.linalg.norm(
        track_pos[:, None, :] - det_pos[None, :, :], axis=2
    )
    ri, ci = linear_sum_assignment(cost)
    matches, mt, md = [], set(), set()
    for r, c in zip(ri, ci):
        if cost[r, c] <= gate:
            matches.append((r, c)); mt.add(r); md.add(c)
    return (matches,
            [i for i in range(len(track_pos)) if i not in mt],
            [i for i in range(len(det_pos))   if i not in md])


class MOTEvaluator:
    def __init__(self):
        self.total_gt    = 0
        self.total_fp    = 0
        self.total_fn    = 0
        self.total_idsw  = 0
        self.total_match = 0
        self.total_dist  = 0.0
        self._prev_match = {}
        self.frame_fp    = []
        self.frame_fn    = []
        self.frame_motp  = []

    def update(self, tracks, gt_objects):
        n_gt = len(gt_objects)
        self.total_gt += n_gt
        if not tracks or not gt_objects:
            self.total_fp += len(tracks)
            self.total_fn += n_gt
            self.frame_fp.append(len(tracks)); self.frame_fn.append(n_gt)
            self.frame_motp.append(float("nan"))
            self._prev_match = {}
            return

        tp = np.array([t.pos for t in tracks])
        gp = np.array([g["pos_xy"] for g in gt_objects])
        matches, unmatched_t, unmatched_g = _hungarian_match(tp, gp, EVAL_THRESHOLD)

        fp   = len(unmatched_t)
        fn   = len(unmatched_g)
        idsw = 0
        dists = []
        new_match = {}
        for ti, gi in matches:
            tid = tracks[ti].track_id
            gid = gt_objects[gi]["instance_token"]
            new_match[tid] = gid
            if tid in self._prev_match and self._prev_match[tid] != gid:
                idsw += 1
            dists.append(float(np.linalg.norm(tracks[ti].pos - gt_objects[gi]["pos_xy"])))

        self.total_fp   += fp
        self.total_fn   += fn
        self.total_idsw += idsw
        self.total_match += len(matches)
        if dists: self.total_dist += sum(dists)
        self._prev_match = new_match
        self.frame_fp.append(fp); self.frame_fn.append(fn)
        self.frame_motp.append(float(np.mean(dists)) if dists else float("nan"))

    def summary(self):
        mota = 1.0 - (self.total_fp + self.total_fn + self.total_idsw) / max(self.total_gt, 1)
        motp = self.total_dist / self.total_match if self.total_match else float("nan")
        return {"MOTA": mota, "MOTP": motp, "FP": self.total_fp,
                "FN": self.total_fn, "IDSW": self.total_idsw, "GT": self.total_gt}


# ---------------------------------------------------------------------------
# Tracker classes
# ---------------------------------------------------------------------------

class HungarianCvTracker:
    """Phase 18 baseline: cluster centroids + point-target EKF."""

    def __init__(self):
        self.tracks      = []
        self._candidates = []

    def step(self, dt, raw_pts, raw_vel):
        clusters = cluster_radar_points(raw_pts, raw_vel)
        for t in self.tracks:
            t.predict(dt)

        if self.tracks and clusters:
            tp = np.array([t.pos for t in self.tracks])
            dp = np.array([c["pos_xy"] for c in clusters])
            matches, unmatched_t, unmatched_d = _hungarian_match(tp, dp, GATE_DIST)
            for ti, di in matches:
                self.tracks[ti].update(clusters[di]["pos_xy"])
            for ti in unmatched_t:
                self.tracks[ti].miss_count += 1
            unmatched_cls = [clusters[di] for di in unmatched_d]
        elif not self.tracks:
            unmatched_cls = clusters
        else:
            for t in self.tracks:
                t.miss_count += 1
            unmatched_cls = []

        self._candidates, ready = _update_birth_buf(self._candidates, unmatched_cls)
        for cand in ready:
            self.tracks.append(CvEkfTrack(cand.pos, cand.vel))
        self.tracks = [t for t in self.tracks if t.miss_count <= MAX_MISS]
        return list(self.tracks)


class EttTracker:
    """
    Extended Target Tracker using the Random Matrix model.
    Input: raw radar point cloud (not pre-clustered).
    Each raw point is assigned to the nearest track within EXTENT_GATE_M.
    Unassigned points are clustered and fed to the birth buffer.
    """

    def __init__(self):
        self.tracks      = []
        self._candidates = []

    def step(self, dt, raw_pts, raw_vel):
        """
        raw_pts : (3, N) world-frame positions
        raw_vel : (3, N) world-frame compensated velocities
        """
        n_pts = raw_pts.shape[1]

        # 1. Predict
        for t in self.tracks:
            t.predict(dt)

        # 2. Assign raw points to tracks
        pt_assignment = np.full(n_pts, -1, dtype=int)   # -1 = unassigned
        if self.tracks and n_pts > 0:
            tp = np.array([t.pos for t in self.tracks])   # [T, 2]
            pp = raw_pts[:2, :].T                          # [N, 2]
            # Distance: each point to each track
            dist_mat = np.linalg.norm(
                pp[:, None, :] - tp[None, :, :], axis=2
            )                                              # [N, T]
            nearest_t  = dist_mat.argmin(axis=1)           # [N]
            nearest_d  = dist_mat.min(axis=1)              # [N]
            in_gate    = nearest_d < EXTENT_GATE_M
            pt_assignment[in_gate] = nearest_t[in_gate]

        # 3. ETT update for each track
        for ti, t in enumerate(self.tracks):
            mask = pt_assignment == ti
            pts  = raw_pts[:2, mask]
            t.update(pts)

        # 4. Birth from unassigned points
        unassigned_mask = pt_assignment == -1
        if unassigned_mask.any():
            ua_pts = raw_pts[:, unassigned_mask]
            ua_vel = raw_vel[:, unassigned_mask]
            ua_clusters = cluster_radar_points(ua_pts, ua_vel)
        else:
            ua_clusters = []

        self._candidates, ready = _update_birth_buf(self._candidates, ua_clusters)
        for cand in ready:
            self.tracks.append(EttTrack(cand.pos, cand.vel))

        # 5. Prune
        self.tracks = [t for t in self.tracks if t.miss_count <= MAX_MISS]
        return list(self.tracks)


# ---------------------------------------------------------------------------
# nuScenes data loading
# ---------------------------------------------------------------------------

def load_radar_world(nusc, sample_token, channel="RADAR_FRONT"):
    from nuscenes.utils.data_classes import RadarPointCloud
    sample = nusc.get("sample", sample_token)
    sd     = nusc.get("sample_data",       sample["data"][channel])
    ep     = nusc.get("ego_pose",          sd["ego_pose_token"])
    cs     = nusc.get("calibrated_sensor", sd["calibrated_sensor_token"])
    pts    = RadarPointCloud.from_file(
        os.path.join(nusc.dataroot, sd["filename"])
    ).points
    vel    = np.stack([pts[8], pts[9], np.zeros(pts.shape[1])], axis=0)
    R_s2e  = quat_to_rot(cs["rotation"]); t_s2e = np.array(cs["translation"])
    R_e2w  = quat_to_rot(ep["rotation"]); t_e2w = np.array(ep["translation"])
    xyz_e  = se3_transform(pts[:3], R_s2e, t_s2e)
    xyz_w  = se3_transform(xyz_e,   R_e2w, t_e2w)
    vel_w  = R_e2w @ (R_s2e @ vel)
    r_ego  = np.hypot(xyz_e[0], xyz_e[1])
    keep   = (r_ego < MAX_RANGE) & (xyz_e[2] > -1.5) & (xyz_e[2] < 3.0)
    return {"xyz_w": xyz_w[:, keep], "vel_w": vel_w[:, keep]}


def load_all_radars_world(nusc, sample_token):
    xyz_l, vel_l = [], []
    sample = nusc.get("sample", sample_token)
    for ch in RADAR_CHANNELS:
        if ch not in sample["data"]:
            continue
        try:
            r = load_radar_world(nusc, sample_token, channel=ch)
            xyz_l.append(r["xyz_w"]); vel_l.append(r["vel_w"])
        except Exception:
            pass
    if xyz_l:
        return {"xyz_w": np.concatenate(xyz_l, 1), "vel_w": np.concatenate(vel_l, 1)}
    return {"xyz_w": np.zeros((3, 0)), "vel_w": np.zeros((3, 0))}


def get_ego_pose_world(nusc, sample_token):
    sample = nusc.get("sample", sample_token)
    sd     = nusc.get("sample_data", sample["data"]["CAM_FRONT"])
    ep     = nusc.get("ego_pose", sd["ego_pose_token"])
    return np.array(ep["translation"][:2], dtype=np.float64)


def load_gt_world(nusc, sample_token, ego_pos_w):
    sample  = nusc.get("sample", sample_token)
    objects = []
    for ann_token in sample["anns"]:
        ann = nusc.get("sample_annotation", ann_token)
        cat = ann["category_name"]
        if not any(c in cat for c in TRACK_CATEGORIES):
            continue
        cw = np.array(ann["translation"], dtype=np.float64)
        if math.hypot(cw[0]-ego_pos_w[0], cw[1]-ego_pos_w[1]) > MAX_RANGE:
            continue
        try:
            vel    = nusc.box_velocity(ann_token)
            vel_xy = vel[:2] if not np.any(np.isnan(vel)) else np.zeros(2)
        except Exception:
            vel_xy = np.zeros(2)
        # Size: [width, length, height]
        size = ann.get("size", [1.0, 1.0, 1.0])
        # GT extent: semi-axes in 2D (length/2, width/2)
        gt_half_l = float(size[1]) / 2.0
        gt_half_w = float(size[0]) / 2.0
        gt_area   = math.pi * gt_half_l * gt_half_w
        # Orientation from quaternion (yaw angle)
        rot    = ann["rotation"]
        yaw    = math.atan2(2*(rot[0]*rot[3] + rot[1]*rot[2]),
                             1 - 2*(rot[2]**2 + rot[3]**2))
        objects.append({
            "instance_token": ann["instance_token"],
            "pos_xy":   cw[:2],
            "vel_xy":   vel_xy,
            "gt_area":  gt_area,
            "gt_half_l": gt_half_l,
            "gt_half_w": gt_half_w,
            "gt_yaw":   yaw,
            "category": cat,
        })
    return objects


def build_nuscenes_frames(nusc, scene_idx=0):
    scene  = nusc.scene[scene_idx]
    token  = scene["first_sample_token"]
    frames = []
    prev_t = None
    while token:
        sample  = nusc.get("sample", token)
        t       = sample["timestamp"] * 1e-6
        dt      = (t - prev_t) if prev_t is not None else 0.5
        prev_t  = t
        ego_pos = get_ego_pose_world(nusc, token)
        radar   = load_all_radars_world(nusc, token)
        gt_objs = load_gt_world(nusc, token, ego_pos)
        frames.append({
            "t":          t,
            "dt":         dt,
            "ego_pos_w":  ego_pos,
            "xyz_w_all":  radar["xyz_w"],
            "vel_w_all":  radar["vel_w"],
            "gt_objects": gt_objs,
        })
        token = sample["next"]
    return frames


# ---------------------------------------------------------------------------
# Synthetic scene -- known extents for quantitative validation
# ---------------------------------------------------------------------------

def _sample_ellipse_pts(cx, cy, semi_a, semi_b, heading, n, rng, sigma_xy):
    """Sample n points uniformly over an ellipse footprint + measurement noise."""
    # Uniform within ellipse using rejection sampling
    pts = []
    while len(pts) < n:
        u = rng.uniform(-1, 1, (4 * n, 2))
        inside = (u[:, 0]**2 + u[:, 1]**2) <= 1
        u = u[inside][:n - len(pts)]
        # Scale to ellipse
        p = u * np.array([[semi_a, semi_b]])
        # Rotate by heading
        c, s = math.cos(heading), math.sin(heading)
        R = np.array([[c, -s], [s, c]])
        p = (R @ p.T).T
        pts.extend(p.tolist())
    pts = np.array(pts[:n])
    # Translate + noise
    pts += np.array([cx, cy]) + rng.normal(0, sigma_xy, (n, 2))
    return pts  # (n, 2)


def make_ett_scene(n_frames: int = 40, dt: float = 0.25,
                   rng: np.random.Generator = None) -> list:
    """
    3 targets with known physical extents.
    big_truck  : 6m x 2.5m, ~8 pts/frame
    sedan      : 4m x 2m,   ~5 pts/frame
    pedestrian : 0.6m x 0.6m, ~2 pts/frame  (point-like)
    """
    if rng is None:
        rng = np.random.default_rng(42)

    # (id, x0, y0, vx, vy, semi_a, semi_b, heading, lambda_pts, category)
    TARGETS = [
        ("big_truck",   -25., 3.,  5.,  0., 3.0, 1.25, 0.0,    8, "vehicle.truck"),
        ("sedan",       -15., -8., 4.,  2., 2.0, 0.9,  math.radians(30), 5, "vehicle.car"),
        ("pedestrian",   8.,  10., 0.8, 0., 0.3, 0.3,  0.0,    2, "human.pedestrian.adult"),
    ]

    ego_pos = np.array([0., 0.])
    frames  = []
    for fi in range(n_frames):
        t          = fi * dt
        gt_objects = []
        all_pts    = []
        all_vel    = []

        for tid, x0, y0, vx, vy, sa, sb, hdg, lam, cat in TARGETS:
            gx, gy = x0 + vx * t, y0 + vy * t
            if math.hypot(gx, gy) > MAX_RANGE:
                continue
            n_pts = max(1, int(rng.poisson(lam)))
            pts   = _sample_ellipse_pts(gx, gy, sa, sb, hdg, n_pts, rng, SIGMA_XY)
            for p in pts:
                all_pts.append([p[0], p[1], 0.5])
                all_vel.append([vx + rng.normal(0, SIGMA_V),
                                 vy + rng.normal(0, SIGMA_V), 0.])
            gt_objects.append({
                "instance_token": tid,
                "pos_xy":  np.array([gx, gy]),
                "vel_xy":  np.array([vx, vy]),
                "gt_area":  math.pi * sa * sb,
                "gt_half_l": sa,
                "gt_half_w": sb,
                "gt_yaw":   hdg,
                "category": cat,
            })

        # Clutter (1-3 pts)
        for _ in range(int(rng.integers(1, 4))):
            cx, cy = rng.uniform(-30., 30., 2)
            if math.hypot(cx, cy) < MAX_RANGE:
                all_pts.append([cx, cy, 0.5])
                all_vel.append([0., 0., 0.])

        def _s(lst):
            return np.array(lst, dtype=np.float64).T if lst else np.zeros((3, 0))

        frames.append({
            "t":          t,
            "dt":         dt,
            "ego_pos_w":  ego_pos.copy(),
            "xyz_w_all":  _s(all_pts),
            "vel_w_all":  _s(all_vel),
            "gt_objects": gt_objects,
        })
    return frames


# ---------------------------------------------------------------------------
# Run functions
# ---------------------------------------------------------------------------

def run_cv_ekf(frames, xyz_key="xyz_w_all", vel_key="vel_w_all"):
    CvEkfTrack._next_id = 0
    tracker   = HungarianCvTracker()
    evaluator = MOTEvaluator()
    history   = []
    prev_t    = None
    for frame in frames:
        dt       = frame.get("dt") or (frame["t"] - prev_t if prev_t else 0.5)
        prev_t   = frame["t"]
        tracks   = tracker.step(dt, frame[xyz_key], frame[vel_key])
        evaluator.update(tracks, frame["gt_objects"])
        history.append({
            "t":          frame["t"],
            "tracks":     [(t.track_id, t.pos.copy(), t.vel.copy()) for t in tracks],
            "gt_objects": frame["gt_objects"],
        })
    return {"history": history, "evaluator": evaluator}


def run_ett(frames, xyz_key="xyz_w_all", vel_key="vel_w_all"):
    EttTrack._next_id = 0
    tracker   = EttTracker()
    evaluator = MOTEvaluator()
    history   = []
    prev_t    = None
    for frame in frames:
        dt       = frame.get("dt") or (frame["t"] - prev_t if prev_t else 0.5)
        prev_t   = frame["t"]
        tracks   = tracker.step(dt, frame[xyz_key], frame[vel_key])
        evaluator.update(tracks, frame["gt_objects"])
        # Store extent info for plotting
        extent_data = []
        for t in tracks:
            try:
                center, w, h, angle = t.extent_ellipse_params()
                extent_data.append({
                    "track_id":   t.track_id,
                    "pos":        t.pos.copy(),
                    "vel":        t.vel.copy(),
                    "ell_w":      w,
                    "ell_h":      h,
                    "ell_angle":  angle,
                    "area":       t.extent_area(),
                })
            except Exception:
                pass
        history.append({
            "t":          frame["t"],
            "tracks":     [(t.track_id, t.pos.copy(), t.vel.copy()) for t in tracks],
            "extents":    extent_data,
            "gt_objects": frame["gt_objects"],
        })
    return {"history": history, "evaluator": evaluator}


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------

def save_bev_plot(cv_results, ett_results, frames, path):
    if not _MPL:
        return

    sc   = cv_results["evaluator"].summary()
    se   = ett_results["evaluator"].summary()
    cmap = plt.get_cmap("tab10")

    fig, axes = plt.subplots(1, 2, figsize=(18, 9))

    # ---- Left: CV-EKF ----
    ax = axes[0]
    cv_paths = {}
    for frame in cv_results["history"]:
        for tid, pos, _ in frame["tracks"]:
            cv_paths.setdefault(tid, []).append(pos)
        for g in frame["gt_objects"]:
            pass  # GT drawn from ETT history (same GT)

    # GT paths
    gt_paths = {}
    for frame in ett_results["history"]:
        for g in frame["gt_objects"]:
            gt_paths.setdefault(g["instance_token"], []).append(g["pos_xy"].copy())
    for tok, pts in gt_paths.items():
        arr = np.array(pts)
        ax.plot(arr[:, 0], arr[:, 1], "k--", lw=1.0, alpha=0.4)
        ax.plot(arr[-1, 0], arr[-1, 1], "kx", ms=7)

    for tid, pts in cv_paths.items():
        arr = np.array(pts)
        c   = cmap(tid % 10)
        ax.plot(arr[:, 0], arr[:, 1], "-", color=c, lw=1.5, alpha=0.8)
        ax.plot(arr[-1, 0], arr[-1, 1], "o", color=c, ms=5)

    ax.plot(0, 0, "b^", ms=10, label="Ego")
    ax.set_xlim(-40, 40); ax.set_ylim(-25, 25)
    ax.set_aspect("equal"); ax.grid(True, alpha=0.3)
    ax.set_title(f"CV-EKF (Phase 18 baseline)\n"
                 f"MOTA={sc['MOTA']:.3f}  MOTP={sc['MOTP']:.3f}m  "
                 f"FP={sc['FP']}  FN={sc['FN']}  IDSW={sc['IDSW']}")
    ax.set_xlabel("X [m]"); ax.set_ylabel("Y [m]"); ax.legend(fontsize=8)

    # ---- Right: ETT with ellipses ----
    ax = axes[1]

    # GT paths + GT extent boxes (last frame)
    for tok, pts in gt_paths.items():
        arr = np.array(pts)
        ax.plot(arr[:, 0], arr[:, 1], "k--", lw=1.0, alpha=0.4)
        ax.plot(arr[-1, 0], arr[-1, 1], "kx", ms=7)

    # GT extent ellipse (last frame, if available)
    last_gt = ett_results["history"][-1]["gt_objects"]
    for g in last_gt:
        if "gt_half_l" in g:
            ell = mpatches.Ellipse(
                xy=(g["pos_xy"][0], g["pos_xy"][1]),
                width=2*g["gt_half_l"]*2,
                height=2*g["gt_half_w"]*2,
                angle=math.degrees(g.get("gt_yaw", 0.)),
                edgecolor="k", facecolor="none",
                linestyle="--", lw=1.2, alpha=0.5, zorder=2
            )
            ax.add_patch(ell)

    # ETT tracks + estimated extent ellipses
    ett_paths = {}
    for frame in ett_results["history"]:
        for ext in frame["extents"]:
            ett_paths.setdefault(ext["track_id"], []).append(ext["pos"])

    for tid, pts in ett_paths.items():
        arr = np.array(pts)
        c   = cmap(tid % 10)
        ax.plot(arr[:, 0], arr[:, 1], "-", color=c, lw=1.5, alpha=0.8)
        ax.plot(arr[-1, 0], arr[-1, 1], "o", color=c, ms=5)

    # Draw ellipses at last frame
    last_extents = ett_results["history"][-1]["extents"]
    for ext in last_extents:
        c   = cmap(ext["track_id"] % 10)
        ell = mpatches.Ellipse(
            xy=(ext["pos"][0], ext["pos"][1]),
            width=ext["ell_w"],
            height=ext["ell_h"],
            angle=ext["ell_angle"],
            edgecolor=c, facecolor=c,
            alpha=0.25, lw=2.0, zorder=5
        )
        ax.add_patch(ell)
        ell2 = mpatches.Ellipse(
            xy=(ext["pos"][0], ext["pos"][1]),
            width=ext["ell_w"],
            height=ext["ell_h"],
            angle=ext["ell_angle"],
            edgecolor=c, facecolor="none",
            lw=2.0, zorder=6
        )
        ax.add_patch(ell2)

    ax.plot(0, 0, "b^", ms=10, label="Ego")
    ax.set_xlim(-40, 40); ax.set_ylim(-25, 25)
    ax.set_aspect("equal"); ax.grid(True, alpha=0.3)
    ax.set_title(f"ETT — Random Matrix (Phase 27)\n"
                 f"MOTA={se['MOTA']:.3f}  MOTP={se['MOTP']:.3f}m  "
                 f"FP={se['FP']}  FN={se['FN']}  IDSW={se['IDSW']}\n"
                 f"Colored ellipses = estimated extent  |  Black dashed = GT extent")
    ax.set_xlabel("X [m]"); ax.set_ylabel("Y [m]"); ax.legend(fontsize=8)

    fig.suptitle("Phase 27 -- Extended Target Tracking: BEV", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()
    print(f"  Saved: {path}")


def save_metrics_plot(cv_results, ett_results, frames, path):
    if not _MPL:
        return

    sc = cv_results["evaluator"].summary()
    se = ett_results["evaluator"].summary()
    t_arr = [f["t"] for f in frames]
    n     = len(frames)
    ev_c  = cv_results["evaluator"]
    ev_e  = ett_results["evaluator"]

    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

    # Row 0: MOTP per frame
    ax = axes[0]
    for motp, label, color in [
        (ev_c.frame_motp, "CV-EKF MOTP", "steelblue"),
        (ev_e.frame_motp, "ETT MOTP",    "firebrick"),
    ]:
        tv = [(t, v) for t, v in zip(t_arr, motp) if not math.isnan(v)]
        if tv:
            ts, vs = zip(*tv)
            ax.plot(ts, vs, "-o", ms=3, lw=1.2, color=color, label=label)
    ax.set_ylabel("MOTP [m]  (lower = better)")
    ax.set_title(f"CV-EKF: MOTA={sc['MOTA']:.3f} MOTP={sc['MOTP']:.3f}m | "
                 f"ETT: MOTA={se['MOTA']:.3f} MOTP={se['MOTP']:.3f}m")
    ax.legend(fontsize=9); ax.grid(True, alpha=0.3)

    # Row 1: FP/FN bars
    ax = axes[1]
    x, w = np.arange(n), 0.35
    ax.bar(x - w/2, ev_c.frame_fp, w, color="steelblue", alpha=0.7, label="CV FP")
    ax.bar(x - w/2, ev_c.frame_fn, w, bottom=ev_c.frame_fp,
           color="lightblue", alpha=0.7, label="CV FN")
    ax.bar(x + w/2, ev_e.frame_fp, w, color="firebrick", alpha=0.7, label="ETT FP")
    ax.bar(x + w/2, ev_e.frame_fn, w, bottom=ev_e.frame_fp,
           color="salmon",    alpha=0.7, label="ETT FN")
    ax.set_xlabel("Frame"); ax.set_ylabel("Count")
    ax.legend(fontsize=8, ncol=2); ax.grid(True, alpha=0.3, axis="y")

    fig.suptitle("Phase 27 -- Metrics Timeline", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()
    print(f"  Saved: {path}")


def save_extent_plot(ett_results, frames, path, synthetic=False):
    """
    Unique to Phase 27: estimated extent area vs GT extent area per target.
    Only meaningful in synthetic mode where GT extent is exact.
    In nuScenes mode: shows per-frame estimated area distribution.
    """
    if not _MPL:
        return

    t_arr = [f["t"] for f in frames]

    if synthetic:
        # Collect per-instance GT area and estimated area over time
        # Match tracks to GT by position (nearest neighbor, EVAL_THRESHOLD)
        gt_area_by_tok   = {}  # tok -> list of (fi, area)
        est_area_by_tid  = {}  # (track_id, tok) -> list of (fi, area)

        # GT areas per frame
        for fi, frame in enumerate(ett_results["history"]):
            for g in frame["gt_objects"]:
                tok = g["instance_token"]
                gt_area_by_tok.setdefault(tok, []).append((fi, g.get("gt_area", 0.)))

        # Track areas per frame, matched to GT tokens
        for fi, frame in enumerate(ett_results["history"]):
            gt_objs = frame["gt_objects"]
            ext_list = frame["extents"]
            if not gt_objs or not ext_list:
                continue
            tp = np.array([e["pos"] for e in ext_list])
            gp = np.array([g["pos_xy"] for g in gt_objs])
            matches, _, _ = _hungarian_match(tp, gp, EVAL_THRESHOLD * 2)
            for ti, gi in matches:
                tok = gt_objs[gi]["instance_token"]
                tid = ext_list[ti]["track_id"]
                key = (tid, tok)
                est_area_by_tid.setdefault(key, []).append(
                    (fi, ext_list[ti]["area"])
                )

        # One subplot per GT target
        gt_toks = list(gt_area_by_tok.keys())
        n_sub   = len(gt_toks)
        if n_sub == 0:
            return

        fig, axes = plt.subplots(n_sub, 1, figsize=(14, 4 * n_sub), sharex=True)
        if n_sub == 1:
            axes = [axes]
        cmap = plt.get_cmap("tab10")

        for idx, tok in enumerate(gt_toks):
            ax = axes[idx]
            gt_vals = gt_area_by_tok[tok]
            fi_gt   = [v[0] for v in gt_vals]
            t_gt    = [t_arr[fi] if fi < len(t_arr) else fi*0.25 for fi in fi_gt]
            a_gt    = [v[1] for v in gt_vals]
            ax.plot(t_gt, a_gt, "k-", lw=2.0, label=f"GT area ({tok})")
            ax.axhline(a_gt[0], color="k", ls="--", lw=0.8, alpha=0.4)

            # Find tracked estimates for this token
            matched_keys = [(tid, t) for tid, t in est_area_by_tid if t == tok]
            for ci, key in enumerate(matched_keys):
                est_vals = est_area_by_tid[key]
                fi_e     = [v[0] for v in est_vals]
                t_e      = [t_arr[fi] if fi < len(t_arr) else fi*0.25 for fi in fi_e]
                a_e      = [v[1] for v in est_vals]
                c = cmap(ci)
                ax.plot(t_e, a_e, "-o", ms=3, lw=1.5, color=c,
                        label=f"ETT track {key[0]} estimate")

            ax.set_ylabel("Extent area [m²]")
            ax.legend(fontsize=8); ax.grid(True, alpha=0.3)
            ax.set_title(
                f"Target: {tok}  |  GT area = {a_gt[0]:.2f} m²  "
                f"(shape {math.sqrt(a_gt[0]/math.pi):.2f}m RMS radius)"
            )

        axes[-1].set_xlabel("Time [s]")
        fig.suptitle(
            "Phase 27 -- Extent Estimation: Area Convergence\n"
            "ETT (Random Matrix) learns target physical size from multi-point clusters",
            fontsize=13, fontweight="bold"
        )
    else:
        # nuScenes: show per-frame mean estimated area
        mean_areas = []
        for frame in ett_results["history"]:
            areas = [e["area"] for e in frame["extents"]]
            mean_areas.append(float(np.mean(areas)) if areas else float("nan"))

        fig, axes = plt.subplots(1, 1, figsize=(14, 5))
        ax = axes
        tv = [(t, v) for t, v in zip(t_arr, mean_areas) if not math.isnan(v)]
        if tv:
            ts, vs = zip(*tv)
            ax.fill_between(ts, 0, vs, alpha=0.3, color="firebrick")
            ax.plot(ts, vs, "r-o", ms=3, lw=1.2, label="Mean estimated extent area")
        ax.set_xlabel("Time [s]")
        ax.set_ylabel("Mean extent area [m²]")
        ax.set_title(
            "nuScenes: Per-frame mean estimated extent area per track\n"
            "(larger values indicate big vehicles; smaller = pedestrians/cyclists)"
        )
        ax.legend(fontsize=9); ax.grid(True, alpha=0.3)
        fig.suptitle("Phase 27 -- Extent Estimation (nuScenes)",
                     fontsize=13, fontweight="bold")

    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()
    print(f"  Saved: {path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Phase 27 -- Extended Target Tracking (Random Matrix)"
    )
    parser.add_argument("--synthetic", action="store_true",
                        help="Built-in scene with known extents (no dataset required)")
    parser.add_argument("--dataroot",  default="data/v1.0-mini")
    parser.add_argument("--version",   default="v1.0-mini")
    parser.add_argument("--scene",     type=int, default=0)
    args = parser.parse_args()

    synthetic = args.synthetic or not os.path.isdir(args.dataroot)

    if synthetic:
        print("Running Phase 27 -- SYNTHETIC extended-target scenario")
        rng    = np.random.default_rng(42)
        frames = make_ett_scene(n_frames=40, dt=0.25, rng=rng)
        print(f"  Loaded {len(frames)} frames.")
    else:
        print(f"Running Phase 27 -- nuScenes {args.version} scene {args.scene}")
        from nuscenes.nuscenes import NuScenes
        nusc   = NuScenes(version=args.version, dataroot=args.dataroot, verbose=False)
        frames = build_nuscenes_frames(nusc, scene_idx=args.scene)
        print(f"  Loaded {len(frames)} frames.")

    print("\nRunning CV-EKF (baseline) ...")
    cv_results  = run_cv_ekf(frames)

    print("Running ETT (Random Matrix) ...")
    ett_results = run_ett(frames)

    sc = cv_results["evaluator"].summary()
    se = ett_results["evaluator"].summary()

    print()
    print("=" * 60)
    print(f"{'Metric':<13}| {'CV-EKF':>10} | {'ETT-RM':>10} | {'Delta':>8}")
    print("-" * 60)
    for k in ("MOTA", "MOTP", "FP", "FN", "IDSW", "GT"):
        a, b = sc[k], se[k]
        if isinstance(a, float):
            print(f"{k:<13}| {a:>10.3f} | {b:>10.3f} | {b-a:>+8.3f}")
        else:
            print(f"{k:<13}| {a:>10} | {b:>10} | {b-a:>+8}")
    print("=" * 60)

    out_dir  = os.path.dirname(os.path.abspath(__file__))
    bev_path = os.path.join(out_dir, "nuscenes_ett_bev.png")
    met_path = os.path.join(out_dir, "nuscenes_ett_metrics.png")
    ext_path = os.path.join(out_dir, "nuscenes_ett_extent.png")

    print("\nSaving plots ...")
    save_bev_plot(cv_results, ett_results, frames, bev_path)
    save_metrics_plot(cv_results, ett_results, frames, met_path)
    save_extent_plot(ett_results, frames, ext_path, synthetic=synthetic)
    print("Done.")


if __name__ == "__main__":
    main()
