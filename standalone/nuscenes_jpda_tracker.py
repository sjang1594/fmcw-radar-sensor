"""
Phase 21 -- JPDA (Joint Probabilistic Data Association) Tracker
================================================================
Hungarian matching makes hard, winner-take-all associations each frame.  When
two targets come close together (within each other's gate), Hungarian may swap
IDs -- causing identity switches and position spikes.

JPDA computes marginal association probabilities beta_{jt} for every
(measurement j, track t) pair and updates each track as a soft weighted
combination of all measurements in its gate (Salmonds' independence
approximation + Bar-Shalom covariance update).

Comparison: Hungarian EKF baseline  vs  JPDAF
  Both use H=[I2|02] position-only measurement (z=[x,y])
  JPDA: Salmonds' independence approximation (per-track betas normalized
        independently), Bar-Shalom spread-of-innovations covariance update.

Synthetic scene: crossing targets -- designed to stress-test association
  crossing_A : (-15, -4) moving (+4, +1) m/s  -- drifts N
  crossing_B : (-15, +4) moving (+4, -1) m/s  -- drifts S
  steady_car : (+20,+10) moving (-2,  0) m/s  -- reference
  pedestrian : ( +5,-12) moving (+0.5,0) m/s  -- slow
  crossing_A and crossing_B meet at ~(1,0) at t~4s (frame ~16 at dt=0.25s).
  At crossing: separation < 1m, both within each other's Mahalanobis gate.
  Expected: Hungarian IDSW at crossing; JPDA spreads weight, fewer IDSW.

Outputs:
    nuscenes_jpda_bev.png     -- 2-panel BEV: Hungarian (left) | JPDA (right)
    nuscenes_jpda_metrics.png -- MOTA/MOTP timeline + FP/FN stacked bars
    nuscenes_jpda_assoc.png   -- Beta heatmaps around crossing event

Run:
    python standalone/nuscenes_jpda_tracker.py --synthetic
    python standalone/nuscenes_jpda_tracker.py --dataroot data/v1.0-mini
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
    _MPL = True
except ImportError:
    _MPL = False


# ---------------------------------------------------------------------------
# Constants (shared with Phase 18/19)
# ---------------------------------------------------------------------------

SIGMA_XY        = 0.50    # [m]    radar position noise per axis
SIGMA_V         = 0.30    # [m/s]  radar velocity noise per axis
GATE_DIST       = 5.0     # [m]    Hungarian association gate
EVAL_THRESHOLD  = 2.0     # [m]    MOTA match threshold
MAX_MISS        = 3       # frames before track is killed
MAX_RANGE       = 50.0    # [m]    max detection range

TRACK_CATEGORIES   = ("vehicle", "human.pedestrian", "vehicle.bicycle")
FRONT_FOV_HALF_RAD = math.radians(50.0)

RADAR_CHANNELS = [
    "RADAR_FRONT",
    "RADAR_FRONT_LEFT",
    "RADAR_FRONT_RIGHT",
    "RADAR_BACK_LEFT",
    "RADAR_BACK_RIGHT",
]

# ---------------------------------------------------------------------------
# JPDA-specific constants
# ---------------------------------------------------------------------------

CLUTTER_DENSITY    = 0.005   # [det/m^2] uniform spatial Poisson clutter rate
P_DETECT           = 0.90    # probability of detection per frame
JPDA_GATE_NSIGMA   = 3.0     # Mahalanobis gate -> chi2 threshold = 9.0 (2-DOF)
ASSOC_CLAIM_THRESH = 0.30    # measurement "claimed" if any beta > this (for birth)
BIRTH_MIN          = 2       # cluster count for new track birth

# Shared filter matrices
_H = np.array([[1., 0., 0., 0.],
               [0., 1., 0., 0.]])                        # [2, 4] position-only H
_R = np.diag([SIGMA_XY**2, SIGMA_XY**2])               # [2, 2] measurement noise
_Q = np.diag([0.25, 0.25, 1.0, 1.0])                   # [4, 4] process noise

_CHI2_THRESH = JPDA_GATE_NSIGMA ** 2                    # = 9.0


# ---------------------------------------------------------------------------
# SE3 helpers (same as Phase 18/19)
# ---------------------------------------------------------------------------

def quat_to_rot(q) -> np.ndarray:
    """nuScenes quaternion [w, x, y, z] -> 3x3 rotation matrix."""
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return np.array([
        [1 - 2*(y*y + z*z),     2*(x*y - z*w),     2*(x*z + y*w)],
        [    2*(x*y + z*w), 1 - 2*(x*x + z*z),     2*(y*z - x*w)],
        [    2*(x*z - y*w),     2*(y*z + x*w), 1 - 2*(x*x + y*y)],
    ], dtype=np.float64)


def se3_transform(pts_3xN: np.ndarray, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Apply SE3 (R [3,3], t [3]) to [3, N] points."""
    return R @ pts_3xN + t[:, None]


# ---------------------------------------------------------------------------
# EKFTrack -- shared base for both trackers
# ---------------------------------------------------------------------------

class EKFTrack:
    """
    Constant-velocity EKF track.

    State  : x = [x, y, vx, vy]
    Measure: z = [x, y]   (H = [I2 | 02])

    Supports two update modes:
      update_hungarian -- hard single-measurement update (for baseline)
      jpda_update      -- Bar-Shalom soft multi-measurement update (for JPDA)
    """

    _next_id = 0

    def __init__(self, x0: np.ndarray):
        self.track_id   = EKFTrack._next_id
        EKFTrack._next_id += 1
        self.x          = x0.copy()
        self.P          = np.diag([SIGMA_XY**2 * 9., SIGMA_XY**2 * 9.,
                                   SIGMA_V**2  * 9., SIGMA_V**2  * 9.])
        self._S         = _H @ self.P @ _H.T + _R   # innovation cov (updated in predict)
        self.miss_count = 0
        self.age        = 0

    # ---- Prediction --------------------------------------------------------

    def predict(self, dt: float):
        """Constant-velocity prediction step."""
        F = np.eye(4)
        F[0, 2] = dt
        F[1, 3] = dt
        self.x  = F @ self.x
        self.P  = F @ self.P @ F.T + _Q
        self._S = _H @ self.P @ _H.T + _R   # pre-compute for gating
        self.age += 1

    # ---- Updates -----------------------------------------------------------

    def update_hungarian(self, meas_xy: np.ndarray):
        """
        Standard H=[I2|02] linear KF update (hard single measurement).
        meas_xy : [x, y] position measurement.
        """
        innov      = meas_xy - _H @ self.x
        K          = self.P @ _H.T @ np.linalg.inv(self._S)
        self.x     = self.x + K @ innov
        self.P     = (np.eye(4) - K @ _H) @ self.P
        self.P     = 0.5 * (self.P + self.P.T)   # symmetrize
        self.miss_count = 0

    def jpda_update(self, meas_list: list, betas: list):
        """
        Bar-Shalom JPDA covariance update.

        meas_list : list of [x, y] arrays -- gated measurements
        betas     : list of float -- beta_{jt} for each measurement j

        Step 4 of JPDAF (Bar-Shalom "Tracking and Data Fusion" Ch. 3):
          K        = P_pred H^T S^{-1}
          nu_j     = z_j - H x_pred
          nu_bar   = sum_j beta_j * nu_j
          x_t      = x_pred + K nu_bar
          P_miss   = P_pred - K S K^T
          P_hit    = (1 - beta_0) * P_miss
          P_spread = K [sum_j beta_j nu_j nu_j^T - nu_bar nu_bar^T] K^T
          P_t      = beta_0 * P_pred + P_hit + P_spread
        """
        x_pred = self.x.copy()
        P_pred = self.P.copy()
        S      = self._S
        K      = P_pred @ _H.T @ np.linalg.inv(S)

        beta_0 = max(0.0, 1.0 - float(sum(betas)))

        # Per-measurement innovations and combined innovation nu_bar
        nu_bar   = np.zeros(2)
        nu_list  = []
        for z, b in zip(meas_list, betas):
            nu_j = np.asarray(z, dtype=np.float64) - _H @ x_pred
            nu_list.append(nu_j)
            nu_bar += b * nu_j

        # State update
        self.x = x_pred + K @ nu_bar

        # Covariance update (Bar-Shalom formula)
        P_miss   = P_pred - K @ S @ K.T

        # Spread-of-innovations term
        spread_inner = -np.outer(nu_bar, nu_bar)
        for nu_j, b in zip(nu_list, betas):
            spread_inner += b * np.outer(nu_j, nu_j)
        P_spread = K @ spread_inner @ K.T

        self.P = beta_0 * P_pred + (1.0 - beta_0) * P_miss + P_spread
        self.P = 0.5 * (self.P + self.P.T)   # symmetrize against float drift

        self.miss_count = 0

    # ---- Properties --------------------------------------------------------

    @property
    def pos(self) -> np.ndarray:
        return self.x[:2].copy()

    @property
    def vel(self) -> np.ndarray:
        return self.x[2:].copy()

    @property
    def S_innov(self) -> np.ndarray:
        """Innovation covariance S = H P H^T + R  (updated after predict)."""
        return self._S


# ---------------------------------------------------------------------------
# Data association helpers (same as Phase 18/19 -- copied verbatim)
# ---------------------------------------------------------------------------

def cluster_radar_points(pts_world: np.ndarray,
                         vel_world: np.ndarray,
                         radius: float = 1.5) -> list:
    """Greedy radius-based clustering of radar points."""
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


def hungarian_match(track_positions: np.ndarray,
                    det_positions:   np.ndarray,
                    gate: float) -> tuple:
    """Hungarian algorithm for track-to-detection association."""
    if len(track_positions) == 0 or len(det_positions) == 0:
        return [], list(range(len(track_positions))), list(range(len(det_positions)))

    cost = np.linalg.norm(
        track_positions[:, None, :] - det_positions[None, :, :], axis=2
    )
    row_ind, col_ind = linear_sum_assignment(cost)

    matches, matched_t, matched_d = [], set(), set()
    for r, c in zip(row_ind, col_ind):
        if cost[r, c] <= gate:
            matches.append((r, c))
            matched_t.add(r)
            matched_d.add(c)

    unmatched_t = [i for i in range(len(track_positions)) if i not in matched_t]
    unmatched_d = [i for i in range(len(det_positions))   if i not in matched_d]
    return matches, unmatched_t, unmatched_d


# ---------------------------------------------------------------------------
# MOTEvaluator (same as Phase 18/19 -- copied verbatim)
# ---------------------------------------------------------------------------

class MOTEvaluator:
    """Accumulates MOTA / MOTP statistics across frames."""

    def __init__(self):
        self.total_gt    = 0
        self.total_fp    = 0
        self.total_fn    = 0
        self.total_idsw  = 0
        self.total_match = 0
        self.total_dist  = 0.0
        self._prev_match = {}

        self.frame_mota = []
        self.frame_motp = []
        self.frame_fp   = []
        self.frame_fn   = []
        self.frame_idsw = []

    def update(self, tracks, gt_objects):
        n_gt = len(gt_objects)
        self.total_gt += n_gt

        if not tracks or not gt_objects:
            fp = len(tracks)
            fn = n_gt
            self.total_fp += fp
            self.total_fn += fn
            self._frame_record(fp, fn, 0, 0, float("nan"))
            self._prev_match = {}
            return

        track_pos = np.array([t.pos for t in tracks])
        gt_pos    = np.array([g["pos_xy"] for g in gt_objects])

        matches, unmatched_t, unmatched_g = hungarian_match(
            track_pos, gt_pos, EVAL_THRESHOLD
        )

        fp = len(unmatched_t)
        fn = len(unmatched_g)
        idsw     = 0
        dist_sum = 0.0
        new_match = {}

        for ti, gi in matches:
            gt_tok = gt_objects[gi]["instance_token"]
            trk_id = tracks[ti].track_id
            d      = float(np.linalg.norm(track_pos[ti] - gt_pos[gi]))
            dist_sum        += d
            self.total_dist += d
            self.total_match += 1
            prev = self._prev_match.get(trk_id)
            if prev is not None and prev != gt_tok:
                idsw += 1
                self.total_idsw += 1
            new_match[trk_id] = gt_tok

        self.total_fp += fp
        self.total_fn += fn
        frame_motp = dist_sum / len(matches) if matches else float("nan")
        self._frame_record(fp, fn, idsw, len(matches), frame_motp)
        self._prev_match = new_match

    def _frame_record(self, fp, fn, idsw, n_match, motp):
        self.frame_fp.append(fp)
        self.frame_fn.append(fn)
        self.frame_idsw.append(idsw)
        denom = self.total_gt if self.total_gt > 0 else 1
        mota  = 1.0 - (self.total_fp + self.total_fn + self.total_idsw) / denom
        self.frame_mota.append(float(mota))
        self.frame_motp.append(motp)

    def summary(self) -> dict:
        denom = self.total_gt if self.total_gt > 0 else 1
        mota  = 1.0 - (self.total_fp + self.total_fn + self.total_idsw) / denom
        motp  = self.total_dist / self.total_match if self.total_match > 0 else float("nan")
        return {
            "MOTA":    float(mota),
            "MOTP":    float(motp),
            "GT":      self.total_gt,
            "FP":      self.total_fp,
            "FN":      self.total_fn,
            "IDSW":    self.total_idsw,
            "Matches": self.total_match,
        }


# ---------------------------------------------------------------------------
# HungarianTracker -- baseline (hard assignment, position-only update)
# ---------------------------------------------------------------------------

class HungarianTracker:
    """
    Multi-target tracker using EKFTrack + Hungarian assignment.
    Uses position-only measurement (H=[I2|02]).
    """

    def __init__(self, birth_min: int = BIRTH_MIN):
        self.tracks    = []
        self.birth_min = birth_min

    def step(self, dt: float, clusters: list) -> list:
        # 1. Predict
        for t in self.tracks:
            t.predict(dt)

        if clusters:
            M       = len(clusters)
            det_pos = np.array([c["pos_xy"] for c in clusters])

            if self.tracks:
                track_pos = np.array([t.pos for t in self.tracks])
                matches, unmatched_t, unmatched_d = hungarian_match(
                    track_pos, det_pos, GATE_DIST
                )
            else:
                matches, unmatched_t, unmatched_d = [], [], list(range(M))

            # 2. Update matched tracks
            for ti, di in matches:
                self.tracks[ti].update_hungarian(clusters[di]["pos_xy"])

            # 3. Increment miss count for unmatched tracks
            for ti in unmatched_t:
                self.tracks[ti].miss_count += 1

            # 4. Birth from unmatched detections
            for di in unmatched_d:
                c = clusters[di]
                if c["count"] < self.birth_min:
                    continue
                x0 = np.array([c["pos_xy"][0], c["pos_xy"][1],
                               c["vel_xy"][0], c["vel_xy"][1]])
                self.tracks.append(EKFTrack(x0))
        else:
            for t in self.tracks:
                t.miss_count += 1

        # 5. Kill dead tracks
        self.tracks = [t for t in self.tracks if t.miss_count <= MAX_MISS]
        return self.tracks


# ---------------------------------------------------------------------------
# JpdaTracker -- JPDAF with Salmonds' independence approximation
# ---------------------------------------------------------------------------

class JpdaTracker:
    """
    JPDA multi-target tracker.

    Algorithm (Bar-Shalom "Tracking and Data Fusion" Ch. 3):
      Salmonds' independence approximation: betas computed per-track
      independently.  Bar-Shalom spread-of-innovations covariance update
      accounts for association uncertainty.
    """

    def __init__(self, birth_min: int = BIRTH_MIN):
        self.tracks    = []
        self.birth_min = birth_min

    # ---- Core JPDA math ----------------------------------------------------

    def _compute_betas(self, clusters: list,
                       tracks: list) -> tuple:
        """
        Compute association probability matrix.

        Returns:
          beta      : np.ndarray [M, T]  -- beta_{jt} values
          gate_mask : np.ndarray [M, T]  -- True where measurement j in gate of track t

        Per track t (Salmonds' approximation):
          S_t     = H P_pred H^T + R
          d_jt    = (z_j - H x_pred)^T S_t^{-1} (z_j - H x_pred)   [Mahal^2]
          gate_jt = d_jt < JPDA_GATE_NSIGMA^2
          L_jt    = N(z_j ; H x_pred, S_t)     [Gaussian likelihood]
          denom   = lambda_c + P_D * sum_{k in gate} L_{kt}
          beta_jt = P_D * L_jt / denom
        """
        M = len(clusters)
        T = len(tracks)
        beta      = np.zeros((M, T), dtype=np.float64)
        gate_mask = np.zeros((M, T), dtype=bool)

        if M == 0 or T == 0:
            return beta, gate_mask

        cluster_pos = np.array([c["pos_xy"] for c in clusters])   # [M, 2]

        for t_idx, track in enumerate(tracks):
            z_pred = _H @ track.x        # [2]
            S      = track.S_innov       # [2, 2]

            det_S = float(np.linalg.det(S))
            if det_S <= 1e-12:
                continue   # degenerate track

            S_inv      = np.linalg.inv(S)
            norm_const = 2.0 * math.pi * math.sqrt(det_S)

            L = np.zeros(M)
            for j in range(M):
                dz   = cluster_pos[j] - z_pred
                mah2 = float(dz @ S_inv @ dz)
                if mah2 < _CHI2_THRESH:
                    gate_mask[j, t_idx] = True
                    L[j] = math.exp(-0.5 * mah2) / norm_const

            denom = CLUTTER_DENSITY + P_DETECT * float(L.sum())
            if denom > 1e-300:
                beta[:, t_idx] = (P_DETECT * L) / denom

        return beta, gate_mask

    # ---- Tracker step ------------------------------------------------------

    def step(self, dt: float, clusters: list) -> tuple:
        """
        One JPDA tracker step.

        Returns:
          active_tracks  : list[EKFTrack]
          beta           : np.ndarray [M, T]
          cluster_xys    : np.ndarray [M, 2]
        """
        # 1. Predict all tracks
        for t in self.tracks:
            t.predict(dt)

        M = len(clusters)
        T = len(self.tracks)

        if M > 0 and T > 0:
            # 2. Compute association probabilities
            beta, gate_mask = self._compute_betas(clusters, self.tracks)

            # 3. JPDA update for each track
            for t_idx, track in enumerate(self.tracks):
                gated_j = [j for j in range(M) if gate_mask[j, t_idx]]
                if gated_j:
                    meas_list = [clusters[j]["pos_xy"] for j in gated_j]
                    betas_t   = [float(beta[j, t_idx]) for j in gated_j]
                    track.jpda_update(meas_list, betas_t)
                else:
                    track.miss_count += 1

            # 4. Birth: clusters not claimed by any existing track
            for j in range(M):
                max_beta = float(beta[j, :].max())
                if max_beta < ASSOC_CLAIM_THRESH:
                    c = clusters[j]
                    if c["count"] >= self.birth_min:
                        x0 = np.array([c["pos_xy"][0], c["pos_xy"][1],
                                       c["vel_xy"][0], c["vel_xy"][1]])
                        self.tracks.append(EKFTrack(x0))

        elif M == 0:
            # No detections -- all tracks miss
            for t in self.tracks:
                t.miss_count += 1
            beta      = np.zeros((0, T), dtype=np.float64)
            gate_mask = np.zeros((0, T), dtype=bool)

        else:  # T == 0 -- birth from all clusters (first detections)
            beta      = np.zeros((M, 0), dtype=np.float64)
            gate_mask = np.zeros((M, 0), dtype=bool)
            for c in clusters:
                if c["count"] >= self.birth_min:
                    x0 = np.array([c["pos_xy"][0], c["pos_xy"][1],
                                   c["vel_xy"][0], c["vel_xy"][1]])
                    self.tracks.append(EKFTrack(x0))

        # 5. Kill dead tracks
        self.tracks = [t for t in self.tracks if t.miss_count <= MAX_MISS]

        cluster_xys = (np.array([c["pos_xy"] for c in clusters])
                       if clusters else np.zeros((0, 2)))

        return self.tracks, beta.copy(), cluster_xys


# ---------------------------------------------------------------------------
# nuScenes data loading (same as Phase 18/19 -- copied verbatim)
# ---------------------------------------------------------------------------

def get_ego_pose_world(nusc, sample_token: str):
    sample = nusc.get("sample", sample_token)
    sd     = nusc.get("sample_data", sample["data"]["CAM_FRONT"])
    ep     = nusc.get("ego_pose", sd["ego_pose_token"])
    return quat_to_rot(ep["rotation"]), np.array(ep["translation"], dtype=np.float64)


def load_radar_world(nusc, sample_token: str,
                     channel: str = "RADAR_FRONT") -> dict:
    from nuscenes.utils.data_classes import RadarPointCloud

    sample = nusc.get("sample", sample_token)
    sd_r   = sample["data"][channel]
    sd     = nusc.get("sample_data", sd_r)
    ep     = nusc.get("ego_pose",          sd["ego_pose_token"])
    cs     = nusc.get("calibrated_sensor", sd["calibrated_sensor_token"])

    path = os.path.join(nusc.dataroot, sd["filename"])
    pts  = RadarPointCloud.from_file(path).points   # [18, N]

    xyz_s   = pts[:3, :]
    vx_comp = pts[8, :]
    vy_comp = pts[9, :]
    vel     = np.stack([vx_comp, vy_comp, np.zeros_like(vx_comp)], axis=0)

    R_s2e = quat_to_rot(cs["rotation"])
    t_s2e = np.array(cs["translation"], dtype=np.float64)
    R_e2w = quat_to_rot(ep["rotation"])
    t_e2w = np.array(ep["translation"], dtype=np.float64)

    xyz_e = se3_transform(xyz_s, R_s2e, t_s2e)
    xyz_w = se3_transform(xyz_e, R_e2w, t_e2w)
    vel_e = R_s2e @ vel
    vel_w = R_e2w @ vel_e

    r_ego = np.hypot(xyz_e[0], xyz_e[1])
    keep  = (r_ego < MAX_RANGE) & (xyz_e[2] > -1.5) & (xyz_e[2] < 3.0)

    return {"xyz_w": xyz_w[:, keep], "vel_w": vel_w[:, keep],
            "n_total": pts.shape[1], "n_kept": int(keep.sum())}


def load_all_radars_world(nusc, sample_token: str) -> dict:
    xyz_list, vel_list = [], []
    n_total = 0
    sample  = nusc.get("sample", sample_token)
    for ch in RADAR_CHANNELS:
        if ch not in sample["data"]:
            continue
        try:
            r = load_radar_world(nusc, sample_token, channel=ch)
            xyz_list.append(r["xyz_w"])
            vel_list.append(r["vel_w"])
            n_total += r["n_total"]
        except Exception:
            pass
    if xyz_list:
        xyz_w = np.concatenate(xyz_list, axis=1)
        vel_w = np.concatenate(vel_list, axis=1)
    else:
        xyz_w = np.zeros((3, 0))
        vel_w = np.zeros((3, 0))
    return {"xyz_w": xyz_w, "vel_w": vel_w,
            "n_total": n_total, "n_kept": xyz_w.shape[1]}


def load_gt_world(nusc, sample_token: str, ego_pos_w: np.ndarray) -> list:
    sample  = nusc.get("sample", sample_token)
    objects = []
    for ann_token in sample["anns"]:
        ann = nusc.get("sample_annotation", ann_token)
        cat = ann["category_name"]
        if not any(c in cat for c in TRACK_CATEGORIES):
            continue
        center_w = np.array(ann["translation"], dtype=np.float64)
        if math.hypot(center_w[0] - ego_pos_w[0],
                      center_w[1] - ego_pos_w[1]) > MAX_RANGE:
            continue
        try:
            vel    = nusc.box_velocity(ann_token)
            vel_xy = vel[:2] if not np.any(np.isnan(vel)) else np.zeros(2)
        except Exception:
            vel_xy = np.zeros(2)
        objects.append({
            "instance_token": ann["instance_token"],
            "pos_xy":         center_w[:2],
            "vel_xy":         vel_xy,
            "category":       cat,
        })
    return objects


# ---------------------------------------------------------------------------
# Synthetic scene -- crossing targets (Phase 21 stress test)
# ---------------------------------------------------------------------------

def make_jpda_synthetic_scene(n_frames: int = 30, dt: float = 0.25,
                               rng: np.random.Generator = None) -> list:
    """
    Synthetic crossing scenario for JPDA vs Hungarian demonstration.

    crossing_A and crossing_B meet at ~(1, 0) at t=4s (frame 16 at dt=0.25).
    At crossing: separation < 1m, both within each other's Mahalanobis gate.
    Clutter: 2-4 pts/frame (higher than Phase 18/19).
    """
    if rng is None:
        rng = np.random.default_rng(42)

    # Target definitions: (id, x0, y0, vx, vy, category)
    TARGETS = [
        ("crossing_A", -15.0,  -4.0, +4.0, +1.0, "vehicle.car"),
        ("crossing_B", -15.0,  +4.0, +4.0, -1.0, "vehicle.car"),
        ("steady_car", +20.0, +10.0, -2.0,  0.0, "vehicle.car"),
        ("pedestrian",  +5.0, -12.0, +0.5,  0.0, "human.pedestrian.adult"),
    ]

    ego_pos = np.array([0.0, 0.0])
    frames  = []

    for fi in range(n_frames):
        t          = fi * dt
        gt_objects = []
        all_pts    = []
        all_vel    = []

        for tid, x0, y0, vx, vy, cat in TARGETS:
            pos = np.array([x0 + vx * t, y0 + vy * t])
            vel = np.array([vx, vy])

            if math.hypot(pos[0], pos[1]) > MAX_RANGE:
                continue

            gt_objects.append({
                "instance_token": tid,
                "pos_xy":         pos.copy(),
                "vel_xy":         vel.copy(),
                "category":       cat,
            })

            # 3-5 noisy radar returns per target
            n_ret = int(rng.integers(3, 6))
            for _ in range(n_ret):
                nxy = rng.normal(0., SIGMA_XY, 2)
                nv  = rng.normal(0., SIGMA_V,  2)
                all_pts.append([pos[0] + nxy[0], pos[1] + nxy[1], 0.5])
                all_vel.append([vel[0] + nv[0],  vel[1] + nv[1],  0.0])

        # Clutter: 2-4 pts/frame (higher density than Phase 18/19)
        n_clut = int(rng.integers(2, 5))
        for _ in range(n_clut):
            cx, cy = rng.uniform(-20., 20., 2)
            if math.hypot(cx, cy) < MAX_RANGE:
                all_pts.append([cx, cy, 0.5])
                all_vel.append([0.0, 0.0, 0.0])

        def _stack(lst):
            return np.array(lst, dtype=np.float64).T if lst else np.zeros((3, 0))

        frames.append({
            "t":          t,
            "gt_objects": gt_objects,
            "xyz_w_all":  _stack(all_pts),
            "vel_w_all":  _stack(all_vel),
            "ego_pos_w":  ego_pos.copy(),
        })

    return frames


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def run_hungarian_tracker(frames: list,
                          xyz_key: str = "xyz_w_all",
                          vel_key: str = "vel_w_all") -> dict:
    """Run Hungarian EKF tracker over all frames."""
    EKFTrack._next_id = 0
    tracker   = HungarianTracker(birth_min=BIRTH_MIN)
    evaluator = MOTEvaluator()
    history   = []
    prev_t    = None

    for frame in frames:
        dt     = (frame["t"] - prev_t) if prev_t is not None else 0.5
        prev_t = frame["t"]

        clusters = cluster_radar_points(frame[xyz_key], frame[vel_key])
        tracks   = tracker.step(dt, clusters)
        evaluator.update(tracks, frame["gt_objects"])

        history.append({
            "t":          frame["t"],
            "tracks":     [(t.track_id, t.pos.copy()) for t in tracks],
            "gt_objects": [(g["instance_token"], g["pos_xy"].copy())
                           for g in frame["gt_objects"]],
            "ego_pos":    frame["ego_pos_w"].copy(),
        })

    return {"history": history, "evaluator": evaluator}


def run_jpda_tracker(frames: list,
                     xyz_key: str = "xyz_w_all",
                     vel_key: str = "vel_w_all") -> dict:
    """
    Run JPDA tracker over all frames.

    Returns:
      {history, evaluator, beta_history}
      beta_history: list of (t, beta [M x T], cluster_xys [M, 2])
    """
    EKFTrack._next_id = 0
    tracker      = JpdaTracker(birth_min=BIRTH_MIN)
    evaluator    = MOTEvaluator()
    history      = []
    beta_history = []
    prev_t       = None

    for frame in frames:
        dt     = (frame["t"] - prev_t) if prev_t is not None else 0.5
        prev_t = frame["t"]

        clusters = cluster_radar_points(frame[xyz_key], frame[vel_key])
        tracks, beta, cluster_xys = tracker.step(dt, clusters)
        evaluator.update(tracks, frame["gt_objects"])

        beta_history.append((frame["t"], beta.copy(), cluster_xys.copy()))

        history.append({
            "t":          frame["t"],
            "tracks":     [(t.track_id, t.pos.copy()) for t in tracks],
            "gt_objects": [(g["instance_token"], g["pos_xy"].copy())
                           for g in frame["gt_objects"]],
            "ego_pos":    frame["ego_pos_w"].copy(),
        })

    return {"history": history, "evaluator": evaluator,
            "beta_history": beta_history}


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------

def save_bev_plot(hun_results: dict, jpda_results: dict,
                  crossing_frame: int, path: str):
    """2-panel BEV: Hungarian (left) | JPDA (right)."""
    if not _MPL:
        return

    hs = hun_results["evaluator"].summary()
    js = jpda_results["evaluator"].summary()

    fig, axes = plt.subplots(1, 2, figsize=(16, 8))
    cmap = plt.get_cmap("tab10")

    for ax, res, res_s, label in [
        (axes[0], hun_results,  hs, f"Hungarian  IDSW={hs['IDSW']}"),
        (axes[1], jpda_results, js, f"JPDA       IDSW={js['IDSW']}"),
    ]:
        # GT paths (black dashed)
        gt_paths = {}
        for frame in res["history"]:
            for tok, pos in frame["gt_objects"]:
                gt_paths.setdefault(tok, []).append(pos)
        for tok, pts in gt_paths.items():
            arr = np.array(pts)
            ax.plot(arr[:, 0], arr[:, 1], "k--", lw=1.0, alpha=0.55, zorder=2)
            ax.plot(arr[-1, 0], arr[-1, 1], "kx", ms=7, zorder=3)

        # Track paths (colored by track_id)
        trk_paths = {}
        for frame in res["history"]:
            for tid, pos in frame["tracks"]:
                trk_paths.setdefault(tid, []).append(pos)
        for tid, pts in trk_paths.items():
            arr = np.array(pts)
            c   = cmap(tid % 10)
            ax.plot(arr[:, 0], arr[:, 1], "-", color=c, lw=1.6, alpha=0.85,
                    label=f"Trk{tid}", zorder=4)
            ax.plot(arr[-1, 0], arr[-1, 1], "o", color=c, ms=5, zorder=5)

        # Orange circle at crossing zone
        circle = plt.Circle((0., 0.), GATE_DIST, color="orange",
                             fill=False, lw=1.8, ls="--", alpha=0.75,
                             label="Crossing zone")
        ax.add_patch(circle)

        ax.set_title(
            f"{label}\n"
            f"MOTA={res_s['MOTA']:.3f}  MOTP={res_s['MOTP']:.2f}m  "
            f"FP={res_s['FP']}  FN={res_s['FN']}",
            fontsize=9,
        )
        ax.set_xlabel("X [m]")
        ax.set_ylabel("Y [m]")
        ax.legend(fontsize=6, loc="upper right", ncol=2)
        ax.grid(True, alpha=0.3)
        ax.set_aspect("equal", "box")

    plt.suptitle(
        f"Phase 21 -- JPDA vs Hungarian  (Bird's-Eye View)\n"
        f"Hungarian IDSW={hs['IDSW']}  |  JPDA IDSW={js['IDSW']}",
        fontsize=12,
    )
    plt.tight_layout()
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


def save_metrics_plot(hun_results: dict, jpda_results: dict,
                      frames: list, crossing_frame: int, path: str):
    """2-row timeline: MOTA/MOTP (row 0) + FP/FN stacked bars (row 1)."""
    if not _MPL:
        return

    t_arr = [f["t"] for f in frames]
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

    # --- Row 0: cumulative MOTA + mean MOTP ---------------------------------
    ax = axes[0]
    hun_mota  = hun_results["evaluator"].frame_mota
    jpda_mota = jpda_results["evaluator"].frame_mota

    ax.plot(t_arr[:len(hun_mota)],  hun_mota,  "b--", lw=1.8,
            label=f"Hungarian MOTA (final={hun_mota[-1]:.3f})" if hun_mota else "Hungarian MOTA")
    ax.plot(t_arr[:len(jpda_mota)], jpda_mota, "r-",  lw=1.8,
            label=f"JPDA      MOTA (final={jpda_mota[-1]:.3f})" if jpda_mota else "JPDA MOTA")

    def _finite(lst):
        return [x for x in lst if not math.isnan(x)]

    hun_motp_vals  = _finite(hun_results["evaluator"].frame_motp)
    jpda_motp_vals = _finite(jpda_results["evaluator"].frame_motp)

    if hun_motp_vals:
        avg = sum(hun_motp_vals) / len(hun_motp_vals)
        ax.axhline(avg, color="blue", lw=0.9, ls=":", alpha=0.6,
                   label=f"Hungarian MOTP avg={avg:.2f}m")
    if jpda_motp_vals:
        avg = sum(jpda_motp_vals) / len(jpda_motp_vals)
        ax.axhline(avg, color="red", lw=0.9, ls=":", alpha=0.6,
                   label=f"JPDA MOTP avg={avg:.2f}m")

    if crossing_frame is not None and crossing_frame < len(t_arr):
        ax.axvline(t_arr[crossing_frame], color="orange", lw=1.8, ls="--",
                   alpha=0.85, label=f"Crossing t={t_arr[crossing_frame]:.2f}s")

    ax.set_ylabel("MOTA / MOTP [m]")
    ax.set_title("Cumulative MOTA and mean MOTP: Hungarian vs JPDA")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # --- Row 1: FP / FN stacked bars ----------------------------------------
    ax    = axes[1]
    ev_h  = hun_results["evaluator"]
    ev_j  = jpda_results["evaluator"]
    t_h   = t_arr[:len(ev_h.frame_fp)]
    t_j   = t_arr[:len(ev_j.frame_fp)]
    bar_w = max((t_arr[1] - t_arr[0]) * 0.22 if len(t_arr) > 1 else 0.05, 0.02)

    ax.bar([t - bar_w for t in t_h], ev_h.frame_fp, width=bar_w,
           color="blue",   alpha=0.6, label="Hungarian FP")
    ax.bar([t - bar_w for t in t_h], ev_h.frame_fn, width=bar_w,
           bottom=ev_h.frame_fp,
           color="cyan",   alpha=0.6, label="Hungarian FN")
    ax.bar([t + bar_w for t in t_j], ev_j.frame_fp, width=bar_w,
           color="red",    alpha=0.6, label="JPDA FP")
    ax.bar([t + bar_w for t in t_j], ev_j.frame_fn, width=bar_w,
           bottom=ev_j.frame_fp,
           color="salmon", alpha=0.6, label="JPDA FN")

    if crossing_frame is not None and crossing_frame < len(t_arr):
        ax.axvline(t_arr[crossing_frame], color="orange", lw=1.8, ls="--",
                   alpha=0.85)

    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Count")
    ax.set_title("FP / FN per frame: Hungarian vs JPDA")
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)

    plt.suptitle("Phase 21 -- JPDA Tracker Metrics", fontsize=12)
    plt.tight_layout()
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


def save_assoc_plot(jpda_results: dict, frames: list,
                    crossing_frame: int, path: str):
    """
    Association weight heatmap for 5 frames around the crossing event.

    Each subplot shows beta matrix [M measurements x T tracks].
    Colormap: 0=white -> 1=dark red.
    """
    if not _MPL:
        return

    beta_history = jpda_results["beta_history"]
    n_bh = len(beta_history)
    if n_bh == 0:
        return

    # Select 5 frames centered on crossing (or mid-sequence for nuScenes)
    if crossing_frame is not None:
        center = min(max(crossing_frame, 2), n_bh - 3)
    else:
        # For nuScenes: choose 5 frames with largest M*T product
        sizes = [(beta_history[i][1].size, i) for i in range(n_bh)]
        sizes.sort(reverse=True)
        sel = sorted([sizes[k][1] for k in range(min(5, len(sizes)))])
        frame_indices = sel[:5]
        center = None   # already selected

    if center is not None:
        frame_indices = list(range(max(0, center - 2),
                                   min(n_bh, center + 3)))

    n_plots = len(frame_indices)
    if n_plots == 0:
        return

    fig, axes = plt.subplots(1, n_plots, figsize=(max(5, 3.5 * n_plots), 6))
    if n_plots == 1:
        axes = [axes]

    for ax, fi in zip(axes, frame_indices):
        t_val, beta, cluster_xys = beta_history[fi]
        M, T = beta.shape

        if M == 0 or T == 0:
            ax.text(0.5, 0.5,
                    f"t={t_val:.2f}s\nNo data\n(M={M}, T={T})",
                    ha="center", va="center", transform=ax.transAxes, fontsize=8)
            ax.axis("off")
            continue

        im = ax.imshow(beta, aspect="auto", vmin=0., vmax=1.,
                       cmap="Reds", interpolation="nearest")

        # Annotate cells with beta > 0.05
        for i in range(M):
            for j in range(T):
                v = beta[i, j]
                if v > 0.05:
                    txt_col = "white" if v > 0.55 else "black"
                    ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                            fontsize=6, color=txt_col)

        ax.set_xlabel("Track index", fontsize=7)
        ax.set_ylabel("Cluster index", fontsize=7)
        ax.set_title(f"t={t_val:.2f}s\n(frame {fi})", fontsize=8)
        ax.set_xticks(range(T))
        ax.set_yticks(range(M))
        ax.tick_params(labelsize=6)
        plt.colorbar(im, ax=ax, shrink=0.75, label="beta")

    plt.suptitle(
        "Phase 21 -- JPDA Association Weights (beta matrix)\n"
        "rows = measurements,  cols = tracks,  0=white -> 1=dark red",
        fontsize=10,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Phase 21 -- JPDA Tracker vs Hungarian EKF baseline"
    )
    parser.add_argument("--dataroot", default=None,
                        help="Path to nuScenes dataset root")
    parser.add_argument("--version",  default="v1.0-mini",
                        choices=["v1.0-mini", "v1.0-trainval"])
    parser.add_argument("--scene",    type=int, default=0,
                        help="Scene index (default: 0)")
    parser.add_argument("--synthetic", action="store_true",
                        help="Use synthetic crossing scene (no dataset required)")
    args = parser.parse_args()

    print("=" * 64)
    print("Phase 21 -- JPDA Tracker vs Hungarian EKF baseline")
    print("=" * 64)

    # -------------------------------------------------------------------------
    # Load / generate frames
    # -------------------------------------------------------------------------
    if args.synthetic or args.dataroot is None:
        print("\n[Mode] Synthetic crossing scene (JPDA stress test)")
        rng            = np.random.default_rng(42)
        frames         = make_jpda_synthetic_scene(n_frames=30, dt=0.25, rng=rng)
        scene_name     = "synthetic-jpda"
        crossing_frame = 16   # t = 4.0 s  (crossing_A and crossing_B at (1,0))
        print(f"  {len(frames)} frames  |  dt=0.25 s  |  4 targets")
        print(f"  crossing_A : (-15, -4) -> vx=+4, vy=+1 m/s")
        print(f"  crossing_B : (-15, +4) -> vx=+4, vy=-1 m/s")
        print(f"  Crossing at t=4.0 s (frame {crossing_frame}), separation <1 m")
        print(f"  steady_car : (+20,+10) -> vx=-2 m/s")
        print(f"  pedestrian : (+5, -12) -> vx=+0.5 m/s")

    else:
        try:
            from nuscenes.nuscenes import NuScenes
        except ImportError:
            print("[ERROR] nuscenes-devkit not installed: pip install nuscenes-devkit")
            sys.exit(1)

        print(f"\n[nuScenes] Loading {args.version} from {args.dataroot} ...")
        nusc       = NuScenes(version=args.version,
                              dataroot=args.dataroot, verbose=False)
        scene      = nusc.scene[args.scene]
        scene_name = scene["name"]
        print(f"  Scene [{args.scene}]: {scene_name}")

        keyframes = []
        tok = scene["first_sample_token"]
        while tok:
            s = nusc.get("sample", tok)
            keyframes.append((tok, s["timestamp"] / 1e6))
            tok = s["next"]

        print(f"  {len(keyframes)} keyframes  "
              f"({keyframes[-1][1] - keyframes[0][1]:.1f} s)")
        print("\n[Loading sensor data]")

        frames = []
        for sample_token, ts in keyframes:
            _, t_e2w  = get_ego_pose_world(nusc, sample_token)
            ego_pos_w = t_e2w[:2]
            radar_all = load_all_radars_world(nusc, sample_token)
            gt        = load_gt_world(nusc, sample_token, ego_pos_w)
            t_rel     = ts - keyframes[0][1]
            print(f"  t={t_rel:5.1f}s  "
                  f"pts={radar_all['n_kept']:>3}/{radar_all['n_total']}"
                  f"  GT={len(gt)}")
            frames.append({
                "t":          t_rel,
                "gt_objects": gt,
                "xyz_w_all":  radar_all["xyz_w"],
                "vel_w_all":  radar_all["vel_w"],
                "ego_pos_w":  ego_pos_w,
            })

        crossing_frame = None   # no defined crossing frame for nuScenes

    # -------------------------------------------------------------------------
    # Run both trackers
    # -------------------------------------------------------------------------
    print("\n[Running trackers]")
    print("  Hungarian EKF (baseline) ...")
    hun_results  = run_hungarian_tracker(frames, xyz_key="xyz_w_all",
                                         vel_key="vel_w_all")

    print("  JPDA tracker ...")
    jpda_results = run_jpda_tracker(frames, xyz_key="xyz_w_all",
                                    vel_key="vel_w_all")

    # -------------------------------------------------------------------------
    # Results table
    # -------------------------------------------------------------------------
    print("\n[Results]")
    print(f"  {'Metric':8s}  {'Hungarian':>12s}  {'JPDA':>12s}  {'Delta':>9s}")
    print("  " + "-" * 50)

    hs = hun_results["evaluator"].summary()
    js = jpda_results["evaluator"].summary()

    for key in ("MOTA", "MOTP", "FP", "FN", "IDSW"):
        hv, jv = hs[key], js[key]
        if isinstance(hv, float):
            delta = jv - hv
            print(f"  {key:8s}  {hv:>12.3f}  {jv:>12.3f}  {delta:>+9.3f}")
        else:
            delta = jv - hv
            print(f"  {key:8s}  {hv:>12d}  {jv:>12d}  {delta:>+9d}")

    print(f"\n  GT total: {hs['GT']}"
          f"   Matches(Hungarian): {hs['Matches']}"
          f"   Matches(JPDA): {js['Matches']}")

    # -------------------------------------------------------------------------
    # Save plots
    # -------------------------------------------------------------------------
    out_dir = os.path.dirname(os.path.abspath(__file__))
    print("\n[Saving plots]")

    save_bev_plot(
        hun_results, jpda_results, crossing_frame,
        os.path.join(out_dir, "nuscenes_jpda_bev.png"),
    )
    save_metrics_plot(
        hun_results, jpda_results, frames, crossing_frame,
        os.path.join(out_dir, "nuscenes_jpda_metrics.png"),
    )
    save_assoc_plot(
        jpda_results, frames, crossing_frame,
        os.path.join(out_dir, "nuscenes_jpda_assoc.png"),
    )

    print("\nDone.")


if __name__ == "__main__":
    main()
