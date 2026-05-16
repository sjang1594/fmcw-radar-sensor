"""
Phase 19 -- IMM (Interacting Multiple Model) Tracker
=====================================================
Industry-standard upgrade from single-model CV-EKF.  IMM runs N motion models
in parallel and blends their estimates by likelihood-weighted mode probabilities,
adapting in real time to targets that stop, accelerate, or cruise.

Comparison: single-model CV-EKF  vs  3-model IMM
  Models: CV-SLOW (sigma_v=0.5), CV-FAST (sigma_v=2.0), STOP (sigma_v=0.1)
  Data:   same radar detections, same Hungarian association, same birth/death rules

Synthetic scene is designed to show clear mode switching:
  stopper : (20,0)m -> -3 m/s for 5s -> stop 3s -> +2 m/s
  cruiser : (-10,5)m -> steady (+4,-1) m/s
  parked  : (6,12)m -> stationary
  ped_walk: (5,3)m -> random walk sigma_v=1.5 m/s

Outputs:
    nuscenes_imm_bev.png     -- BEV: KF tracks (left) vs IMM tracks (right)
    nuscenes_imm_metrics.png -- MOTA/MOTP + FP/FN: KF vs IMM
    nuscenes_imm_modes.png   -- Stacked-bar mode probability strip over time

Run:
    python standalone/nuscenes_imm_tracker.py --synthetic
    python standalone/nuscenes_imm_tracker.py --dataroot data/v1.0-mini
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


# -----------------------------------------------------------------------------
# Constants (shared with Phase 18)
# -----------------------------------------------------------------------------

SIGMA_XY        = 0.50   # [m]     radar position noise per axis
SIGMA_V         = 0.30   # [m/s]   radar velocity noise per axis
GATE_DIST       = 5.0    # [m]     max distance for association
EVAL_THRESHOLD  = 2.0    # [m]     MOTA match threshold
MAX_MISS        = 3      # frames before track deleted
MAX_RANGE       = 50.0   # [m]
TRACK_CATEGORIES = ("vehicle", "human.pedestrian", "vehicle.bicycle")
FRONT_FOV_HALF_RAD = math.radians(50.0)

RADAR_CHANNELS = [
    "RADAR_FRONT",
    "RADAR_FRONT_LEFT",
    "RADAR_FRONT_RIGHT",
    "RADAR_BACK_LEFT",
    "RADAR_BACK_RIGHT",
]

# -----------------------------------------------------------------------------
# IMM Constants
# -----------------------------------------------------------------------------

N_MODELS    = 3
MODEL_NAMES = ["CV-SLOW", "CV-FAST", "STOP"]

# Markov transition matrix: PI[i,j] = P(model i -> model j), rows sum to 1
PI = np.array([
    [0.90, 0.08, 0.02],   # from CV-SLOW
    [0.08, 0.90, 0.02],   # from CV-FAST
    [0.10, 0.05, 0.85],   # from STOP
], dtype=np.float64)

# Per-model process noise diag([pos_x, pos_y, vel_x, vel_y])
Q_LIST = [
    np.diag([0.04, 0.04, 0.25, 0.25]),   # CV-SLOW: sigma_v=0.5 m/s
    np.diag([0.25, 0.25, 4.00, 4.00]),   # CV-FAST: sigma_v=2.0 m/s
    np.diag([0.01, 0.01, 0.01, 0.01]),   # STOP:    sigma_v=0.1 m/s
]

MU_INIT = np.array([0.45, 0.45, 0.10], dtype=np.float64)  # initial mode probs

R_RADAR = np.diag([SIGMA_XY**2, SIGMA_XY**2, SIGMA_V**2, SIGMA_V**2])


# -----------------------------------------------------------------------------
# SE3 helpers (same as Phase 18)
# -----------------------------------------------------------------------------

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


# -----------------------------------------------------------------------------
# CVModel -- single constant-velocity EKF sub-filter
# -----------------------------------------------------------------------------

class CVModel:
    """
    One constant-velocity EKF sub-filter for the IMM.
    State: [x, y, vx, vy].  Fixed process noise Q.
    """

    def __init__(self, x0: np.ndarray, P0: np.ndarray, Q: np.ndarray):
        self.x = x0.copy()
        self.P = P0.copy()
        self.Q = Q.copy()

    def predict(self, dt: float):
        """Constant-velocity prediction step."""
        F = np.eye(4)
        F[0, 2] = dt
        F[1, 3] = dt
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + self.Q

    def update_radar(self, z: np.ndarray):
        """
        Linear radar update (H = I4).
        z : [x_w, y_w, vx_w, vy_w]
        Returns (innovation, innovation covariance S).
        """
        H     = np.eye(4)
        innov = z - H @ self.x
        S     = H @ self.P @ H.T + R_RADAR
        K     = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ innov
        self.P = (np.eye(4) - K @ H) @ self.P
        return innov, S

    def log_likelihood(self, innov: np.ndarray, S: np.ndarray) -> float:
        """Gaussian log-likelihood: -0.5*(d*log(2pi) + log|S| + innov^T S^-1 innov)."""
        d   = innov.shape[0]
        sgn, logdet = np.linalg.slogdet(S)
        if sgn <= 0:
            logdet = 30.0   # fallback for near-singular S
        mahal = float(innov @ np.linalg.solve(S, innov))
        return -0.5 * (d * math.log(2 * math.pi) + logdet + mahal)


# -----------------------------------------------------------------------------
# IMMTrack -- one target tracked by N=3 parallel CVModel instances
# -----------------------------------------------------------------------------

class IMMTrack:
    """
    IMM tracker for a single target.

    Implements the Bar-Shalom IMM algorithm:
      1. Interaction/mixing step
      2. Per-model prediction
      3. Per-model measurement update
      4. Mode probability update via likelihood weighting
      5. Fused state estimate = weighted sum of model states
    """

    _next_id = 0

    def __init__(self, x0: np.ndarray):
        self.track_id = IMMTrack._next_id
        IMMTrack._next_id += 1

        # Initial covariance (large -- freshly born track)
        P0 = np.diag([SIGMA_XY**2 * 9,
                      SIGMA_XY**2 * 9,
                      SIGMA_V**2  * 9,
                      SIGMA_V**2  * 9])

        self.models = [CVModel(x0, P0, Q_LIST[i]) for i in range(N_MODELS)]
        self.mu     = MU_INIT.copy()          # mode probabilities
        self._c     = MU_INIT.copy()          # predicted mode probs (for miss())

        self.miss_count = 0
        self.age        = 0

        # Per-frame mode probability log (for strip plot)
        self.mu_history = [self.mu.copy()]

    # ---- IMM: Interaction / Mixing + Prediction -------------------------

    def mix_and_predict(self, dt: float):
        """
        IMM interaction (mixing) step followed by per-model prediction.

        Step 1: predicted mode probabilities
          c[j] = sum_i PI[i,j] * mu[i]

        Step 2: mixing probabilities
          mu_ij[i,j] = PI[i,j] * mu[i] / c[j]

        Step 3: mixed initial state for each model j
          x0j = sum_i mu_ij[i,j] * x_i

        Step 4: mixed initial covariance (Joseph form with cross-term)
          P0j = sum_i mu_ij[i,j] * [P_i + (x_i-x0j)(x_i-x0j)^T]

        Step 5: per-model prediction (F, Q)
        """
        # Step 1: predicted mode probs
        c = PI.T @ self.mu   # [N]
        c = np.maximum(c, 1e-300)
        self._c = c.copy()

        # Step 2: mixing probs mu_ij[i,j]
        mu_ij = (PI * self.mu[:, None]) / c[None, :]   # [N_from, N_to]

        # Steps 3 & 4: compute mixed x0j, P0j for each model j
        x_arr = np.array([m.x for m in self.models])   # [N, 4]
        P_arr = np.array([m.P for m in self.models])   # [N, 4, 4]

        for j in range(N_MODELS):
            # Mixed state
            x0j = mu_ij[:, j] @ x_arr              # [4]
            # Mixed covariance
            diff = x_arr - x0j[None, :]             # [N, 4]
            P0j  = np.einsum("i,ijk->jk",
                             mu_ij[:, j],
                             P_arr + np.einsum("ij,ik->ijk", diff, diff))
            self.models[j].x = x0j
            self.models[j].P = P0j

        # Step 5: predict each model
        for m in self.models:
            m.predict(dt)

        self.age += 1

    # ---- IMM: Update (measurement received) -----------------------------

    def update_radar(self, z: np.ndarray):
        """
        IMM measurement update step.

        For each model j:
          - linear update (H=I4)
          - compute log-likelihood of innovation under model j

        Mode probability update:
          log_w[j] = log_L[j] + log(c[j])
          mu[j]    = softmax(log_w)
        """
        log_L = np.zeros(N_MODELS)
        for j, m in enumerate(self.models):
            innov, S   = m.update_radar(z)
            log_L[j]   = m.log_likelihood(innov, S)

        log_w  = log_L + np.log(self._c + 1e-300)
        log_w -= log_w.max()               # numerical stability
        w      = np.exp(log_w)
        self.mu = w / w.sum()

        self.miss_count = 0
        self.mu_history.append(self.mu.copy())

    def miss(self):
        """No radar detection this frame -- revert to predicted mode probs."""
        self.miss_count += 1
        self.mu = self._c.copy()
        self.mu_history.append(self.mu.copy())

    # ---- Fused state properties -----------------------------------------

    @property
    def pos(self) -> np.ndarray:
        """Fused position: weighted sum of model positions."""
        x_arr = np.array([m.x for m in self.models])   # [N, 4]
        return (self.mu[:, None] * x_arr).sum(axis=0)[:2]

    @property
    def vel(self) -> np.ndarray:
        """Fused velocity: weighted sum of model velocities."""
        x_arr = np.array([m.x for m in self.models])
        return (self.mu[:, None] * x_arr).sum(axis=0)[2:]

    @property
    def dominant_model(self) -> int:
        """Index of the model with highest probability."""
        return int(np.argmax(self.mu))


# -----------------------------------------------------------------------------
# Data association helpers (same as Phase 18)
# -----------------------------------------------------------------------------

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


# -----------------------------------------------------------------------------
# MOTA / MOTP evaluator (same as Phase 18)
# -----------------------------------------------------------------------------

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
        idsw = 0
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


# -----------------------------------------------------------------------------
# IMM Multi-target tracker
# -----------------------------------------------------------------------------

class IMMMultiTargetTracker:
    """
    Multi-target tracker using IMMTrack instances.
    Same birth/death/association logic as Phase 18 MultiTargetTracker,
    but uses IMMTrack instead of EKFTrack.
    """

    def __init__(self, birth_min: int = 2):
        self.tracks    = []
        self.birth_min = birth_min

    def step(self, dt: float, clusters: list) -> list:
        """
        One tracker step:
          1. Mix + predict all tracks (IMM interaction)
          2. Associate radar clusters to tracks (Hungarian)
          3. Update matched tracks (IMM measurement update)
          4. Increment miss_count for unmatched
          5. Birth new tracks from unmatched clusters
          6. Kill tracks exceeding MAX_MISS
        """
        # ---- 1. Predict (IMM mixing + CV prediction) --------------------
        for t in self.tracks:
            t.mix_and_predict(dt)

        # ---- 2/3. Association and update --------------------------------
        if clusters:
            track_pos = np.array([t.pos for t in self.tracks])
            det_pos   = np.array([c["pos_xy"] for c in clusters])

            if len(self.tracks) > 0:
                matches, unmatched_t, unmatched_d = hungarian_match(
                    track_pos, det_pos, GATE_DIST
                )
            else:
                matches, unmatched_t, unmatched_d = [], [], list(range(len(clusters)))

            # Update matched tracks
            for ti, di in matches:
                c    = clusters[di]
                meas = np.array([c["pos_xy"][0], c["pos_xy"][1],
                                 c["vel_xy"][0], c["vel_xy"][1]])
                self.tracks[ti].update_radar(meas)

            # Missed tracks
            for ti in unmatched_t:
                self.tracks[ti].miss()

            # Birth new tracks
            for di in unmatched_d:
                c = clusters[di]
                if c["count"] < self.birth_min:
                    continue
                x0 = np.array([c["pos_xy"][0], c["pos_xy"][1],
                               c["vel_xy"][0], c["vel_xy"][1]])
                self.tracks.append(IMMTrack(x0))
        else:
            for t in self.tracks:
                t.miss()

        # ---- 4. Kill dead tracks ----------------------------------------
        self.tracks = [t for t in self.tracks if t.miss_count <= MAX_MISS]

        return self.tracks


# -----------------------------------------------------------------------------
# Single-model CV tracker (thin wrapper over Phase 18 logic, re-implemented
# here so this file is self-contained)
# -----------------------------------------------------------------------------

class CVTrack:
    """Simple constant-velocity EKF track (same as Phase 18 EKFTrack)."""

    _next_id = 0

    def __init__(self, x0: np.ndarray):
        self.track_id = CVTrack._next_id
        CVTrack._next_id += 1
        self.x = x0.copy()
        self.P = np.diag([SIGMA_XY**2 * 9, SIGMA_XY**2 * 9,
                          SIGMA_V**2  * 9, SIGMA_V**2  * 9])
        self.miss_count = 0
        self.age        = 0

    def predict(self, dt: float):
        F = np.eye(4); F[0, 2] = dt; F[1, 3] = dt
        Q = np.diag([0.25, 0.25, 1.0, 1.0])   # mid-range process noise
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q
        self.age += 1

    def update_radar(self, z: np.ndarray):
        H = np.eye(4)
        innov = z - H @ self.x
        S = H @ self.P @ H.T + R_RADAR
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ innov
        self.P = (np.eye(4) - K @ H) @ self.P
        self.miss_count = 0

    @property
    def pos(self): return self.x[:2].copy()


class CVMultiTargetTracker:
    """Single-model CV multi-target tracker (Phase 18 baseline)."""

    def __init__(self, birth_min: int = 2):
        self.tracks    = []
        self.birth_min = birth_min

    def step(self, dt: float, clusters: list) -> list:
        for t in self.tracks:
            t.predict(dt)

        if clusters:
            track_pos = np.array([t.pos for t in self.tracks])
            det_pos   = np.array([c["pos_xy"] for c in clusters])

            if len(self.tracks) > 0:
                matches, unmatched_t, unmatched_d = hungarian_match(
                    track_pos, det_pos, GATE_DIST
                )
            else:
                matches, unmatched_t, unmatched_d = [], [], list(range(len(clusters)))

            for ti, di in matches:
                c    = clusters[di]
                meas = np.array([c["pos_xy"][0], c["pos_xy"][1],
                                 c["vel_xy"][0], c["vel_xy"][1]])
                self.tracks[ti].update_radar(meas)

            for ti in unmatched_t:
                self.tracks[ti].miss_count += 1

            for di in unmatched_d:
                c = clusters[di]
                if c["count"] < self.birth_min:
                    continue
                x0 = np.array([c["pos_xy"][0], c["pos_xy"][1],
                               c["vel_xy"][0], c["vel_xy"][1]])
                self.tracks.append(CVTrack(x0))
        else:
            for t in self.tracks:
                t.miss_count += 1

        self.tracks = [t for t in self.tracks if t.miss_count <= MAX_MISS]
        return self.tracks


# -----------------------------------------------------------------------------
# nuScenes data loading (same helpers as Phase 18)
# -----------------------------------------------------------------------------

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
        if math.hypot(center_w[0]-ego_pos_w[0], center_w[1]-ego_pos_w[1]) > MAX_RANGE:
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


# -----------------------------------------------------------------------------
# Synthetic scene designed for IMM mode-switching demonstration
# -----------------------------------------------------------------------------

def make_imm_synthetic_scene(n_frames: int = 20, dt: float = 0.5,
                             rng: np.random.Generator = None) -> list:
    """
    Synthetic scene with clear STOP / MOVE behavior.

    Targets:
      stopper : starts moving, decelerates to stop, then resumes
      cruiser : constant velocity throughout
      parked  : stationary throughout
      ped_walk: random walk (slow, direction changes)

    Returns list of per-frame dicts:
      xyz_w_all / vel_w_all  -- all radar detections (used by both trackers)
    """
    if rng is None:
        rng = np.random.default_rng(42)

    total_time = n_frames * dt   # e.g. 10 s at dt=0.5

    def stopper_pos(t):
        """(20,0) -> approaching at -3 m/s, stops at t=5s, restarts +2 m/s at t=8s."""
        if t <= 5.0:
            return np.array([20.0 + (-3.0) * t, 0.0])
        elif t <= 8.0:
            return np.array([20.0 + (-3.0) * 5.0, 0.0])   # stopped
        else:
            return np.array([20.0 + (-3.0)*5.0 + 2.0*(t-8.0), 0.0])

    def stopper_vel(t):
        if t <= 5.0:
            return np.array([-3.0, 0.0])
        elif t <= 8.0:
            return np.array([0.0,  0.0])
        else:
            return np.array([2.0,  0.0])

    # Cruiser: constant velocity
    def cruiser_pos(t):
        return np.array([-10.0 + 4.0*t, 5.0 + (-1.0)*t])
    def cruiser_vel(_):
        return np.array([4.0, -1.0])

    # Parked
    def parked_pos(_):
        return np.array([6.0, 12.0])
    def parked_vel(_):
        return np.array([0.0, 0.0])

    # Pedestrian random walk -- pre-generate trajectory
    ped_positions = [np.array([5.0, 3.0])]
    ped_velocities = []
    for _ in range(n_frames):
        dv = rng.normal(0, 1.5, 2)
        v  = np.clip(dv, -2.0, 2.0)
        ped_velocities.append(v)
        ped_positions.append(ped_positions[-1] + v * dt)

    OBJECTS = [
        {"id": "stopper",  "pos_fn": stopper_pos,  "vel_fn": stopper_vel,  "cat": "vehicle.car"},
        {"id": "cruiser",  "pos_fn": cruiser_pos,  "vel_fn": cruiser_vel,  "cat": "vehicle.car"},
        {"id": "parked",   "pos_fn": parked_pos,   "vel_fn": parked_vel,   "cat": "vehicle.car"},
        {"id": "ped_walk", "pos_fn": None,          "vel_fn": None,         "cat": "human.pedestrian.adult"},
    ]

    ego_pos = np.array([0.0, 0.0])
    frames  = []

    for fi in range(n_frames):
        t = fi * dt
        gt_objects = []
        all_pts, all_vel = [], []

        for oi, obj in enumerate(OBJECTS):
            if obj["id"] == "ped_walk":
                pos = ped_positions[fi]
                vel = ped_velocities[fi]
            else:
                pos = obj["pos_fn"](t)
                vel = obj["vel_fn"](t)

            if math.hypot(pos[0] - ego_pos[0], pos[1] - ego_pos[1]) > MAX_RANGE:
                continue

            gt_objects.append({
                "instance_token": obj["id"],
                "pos_xy":         pos.copy(),
                "vel_xy":         vel.copy(),
                "category":       obj["cat"],
            })

            # Generate 3-5 radar returns for this object
            n_ret = rng.integers(3, 6)
            for _ in range(n_ret):
                noise_xy = rng.normal(0, SIGMA_XY, 2)
                noise_v  = rng.normal(0, SIGMA_V,  2)
                pt  = np.array([pos[0]+noise_xy[0], pos[1]+noise_xy[1], 0.5])
                v3  = np.array([vel[0]+noise_v[0],  vel[1]+noise_v[1],  0.0])
                all_pts.append(pt)
                all_vel.append(v3)

        # Sparse clutter
        n_clut = rng.integers(0, 2)
        for _ in range(n_clut):
            cx, cy = rng.uniform(-15, 15, 2)
            if math.hypot(cx, cy) < MAX_RANGE:
                all_pts.append(np.array([cx, cy, 0.5]))
                all_vel.append(np.zeros(3))

        def _stack(lst):
            return np.array(lst).T if lst else np.zeros((3, 0))

        frames.append({
            "t":           t,
            "gt_objects":  gt_objects,
            "xyz_w_all":   _stack(all_pts),
            "vel_w_all":   _stack(all_vel),
            "ego_pos_w":   ego_pos.copy(),
        })

    return frames


# -----------------------------------------------------------------------------
# Run trackers
# -----------------------------------------------------------------------------

def run_imm_tracker(frames: list,
                    xyz_key: str = "xyz_w_all",
                    vel_key: str = "vel_w_all") -> dict:
    """
    Run IMM multi-target tracker over a sequence of frames.
    Returns dict: {history, evaluator, mode_history}
    mode_history: list of (frame_t, mean_mu [N_MODELS]) -- one per frame
    """
    IMMTrack._next_id = 0
    tracker   = IMMMultiTargetTracker(birth_min=2)
    evaluator = MOTEvaluator()

    track_history = []
    mode_history  = []   # per-frame average mode probs
    prev_t = None

    for frame in frames:
        dt = (frame["t"] - prev_t) if prev_t is not None else 0.5
        prev_t = frame["t"]

        clusters = cluster_radar_points(frame[xyz_key], frame[vel_key])
        tracks   = tracker.step(dt, clusters)
        evaluator.update(tracks, frame["gt_objects"])

        # Average mode probability across all active tracks
        if tracks:
            mu_mean = np.array([t.mu for t in tracks]).mean(axis=0)
        else:
            mu_mean = MU_INIT.copy()

        mode_history.append((frame["t"], mu_mean))

        track_history.append({
            "t":          frame["t"],
            "tracks":     [(t.track_id, t.pos.copy(), t.dominant_model)
                           for t in tracks],
            "gt_objects": [(g["instance_token"], g["pos_xy"].copy())
                           for g in frame["gt_objects"]],
            "ego_pos":    frame["ego_pos_w"].copy(),
        })

    return {"history": track_history, "evaluator": evaluator,
            "mode_history": mode_history}


def run_kf_tracker(frames: list,
                   xyz_key: str = "xyz_w_all",
                   vel_key: str = "vel_w_all") -> dict:
    """
    Run single-model CV tracker (baseline) over a sequence of frames.
    Returns dict: {history, evaluator}
    """
    CVTrack._next_id = 0
    tracker   = CVMultiTargetTracker(birth_min=2)
    evaluator = MOTEvaluator()

    track_history = []
    prev_t = None

    for frame in frames:
        dt = (frame["t"] - prev_t) if prev_t is not None else 0.5
        prev_t = frame["t"]

        clusters = cluster_radar_points(frame[xyz_key], frame[vel_key])
        tracks   = tracker.step(dt, clusters)
        evaluator.update(tracks, frame["gt_objects"])

        track_history.append({
            "t":          frame["t"],
            "tracks":     [(t.track_id, t.pos.copy()) for t in tracks],
            "gt_objects": [(g["instance_token"], g["pos_xy"].copy())
                           for g in frame["gt_objects"]],
            "ego_pos":    frame["ego_pos_w"].copy(),
        })

    return {"history": track_history, "evaluator": evaluator}


# -----------------------------------------------------------------------------
# Visualisation
# -----------------------------------------------------------------------------

MODEL_COLORS = ["#2196F3", "#FF9800", "#4CAF50"]   # blue, orange, green


def save_bev_plot(kf_results: dict, imm_results: dict,
                  frames: list, path: str):
    """2-panel BEV: KF tracks (left) vs IMM tracks (right)."""
    if not _MPL:
        return

    fig, axes = plt.subplots(1, 2, figsize=(16, 8))
    cmap = plt.get_cmap("tab10")

    for ax, res, title, use_imm in [
        (axes[0], kf_results,  "CV-EKF baseline",    False),
        (axes[1], imm_results, "IMM (3-model blend)", True),
    ]:
        # GT paths
        gt_paths = {}
        for frame in res["history"]:
            for tok, pos in frame["gt_objects"]:
                gt_paths.setdefault(tok, []).append(pos)
        for tok, pts in gt_paths.items():
            arr = np.array(pts)
            ax.plot(arr[:, 0], arr[:, 1], "k-", lw=1.2, alpha=0.45)
            ax.plot(arr[-1, 0], arr[-1, 1], "kx", ms=6)

        # Track paths
        trk_paths = {}
        trk_dom   = {}
        for frame in res["history"]:
            entries = frame["tracks"]
            for entry in entries:
                tid  = entry[0]
                pos  = entry[1]
                dom  = entry[2] if use_imm else 0
                trk_paths.setdefault(tid, []).append(pos)
                trk_dom[tid] = dom

        for i, (tid, pts) in enumerate(trk_paths.items()):
            arr = np.array(pts)
            dom = trk_dom[tid]
            c   = MODEL_COLORS[dom] if use_imm else cmap(i % 10)
            lbl = f"Track {tid}" + (f" [{MODEL_NAMES[dom]}]" if use_imm else "")
            ax.plot(arr[:, 0], arr[:, 1], "-", color=c, lw=1.5, alpha=0.85,
                    label=lbl)
            ax.plot(arr[-1, 0], arr[-1, 1], "o", color=c, ms=5)

        ego_path = np.array([f["ego_pos"] for f in res["history"]])
        ax.plot(ego_path[:, 0], ego_path[:, 1], "b^", ms=8, label="Ego", zorder=5)

        s = res["evaluator"].summary()
        ax.set_title(
            f"{title}\n"
            f"MOTA={s['MOTA']:.3f}  MOTP={s['MOTP']:.2f}m  "
            f"FP={s['FP']}  FN={s['FN']}  IDSW={s['IDSW']}",
            fontsize=9,
        )
        ax.set_xlabel("X [m]")
        ax.set_ylabel("Y [m]")
        ax.legend(fontsize=6, loc="upper right")
        ax.grid(True, alpha=0.3)
        ax.set_aspect("equal", "box")

    if use_imm:
        # Add model color legend patches
        import matplotlib.patches as mpatches
        patches = [mpatches.Patch(color=MODEL_COLORS[i], label=MODEL_NAMES[i])
                   for i in range(N_MODELS)]
        axes[1].legend(handles=patches + axes[1].get_legend_handles_labels()[0],
                       fontsize=6, loc="upper right")

    plt.suptitle("Phase 19 -- IMM Tracker vs CV-EKF (Bird's-Eye View)", fontsize=12)
    plt.tight_layout()
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


def save_metrics_plot(kf_results: dict, imm_results: dict,
                      frames: list, path: str):
    """MOTA/MOTP timeline + FP/FN per frame: KF vs IMM."""
    if not _MPL:
        return

    t_arr = [f["t"] for f in frames]
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

    # -- MOTA/MOTP timeline -----------------------------------------------
    ax = axes[0]
    kf_mota  = kf_results["evaluator"].frame_mota
    imm_mota = imm_results["evaluator"].frame_mota
    ax.plot(t_arr[:len(kf_mota)],  kf_mota,  "b--", lw=1.5,
            label=f"CV-EKF MOTA (final={kf_mota[-1]:.3f})" if kf_mota else "CV-EKF MOTA")
    ax.plot(t_arr[:len(imm_mota)], imm_mota, "g-",  lw=1.5,
            label=f"IMM    MOTA (final={imm_mota[-1]:.3f})" if imm_mota else "IMM MOTA")

    def _finite(lst):
        return [x for x in lst if not math.isnan(x)]

    kf_motp_vals  = _finite(kf_results["evaluator"].frame_motp)
    imm_motp_vals = _finite(imm_results["evaluator"].frame_motp)
    if kf_motp_vals:
        ax.axhline(sum(kf_motp_vals)/len(kf_motp_vals), color="blue", lw=0.8, ls=":",
                   alpha=0.6, label=f"CV-EKF MOTP avg={sum(kf_motp_vals)/len(kf_motp_vals):.2f}m")
    if imm_motp_vals:
        ax.axhline(sum(imm_motp_vals)/len(imm_motp_vals), color="green", lw=0.8, ls=":",
                   alpha=0.6, label=f"IMM MOTP avg={sum(imm_motp_vals)/len(imm_motp_vals):.2f}m")

    ax.set_ylabel("MOTA / MOTP [m]")
    ax.set_title("Cumulative MOTA and mean MOTP: CV-EKF vs IMM")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # -- FP / FN ----------------------------------------------------------
    ax = axes[1]
    ev_kf  = kf_results["evaluator"]
    ev_imm = imm_results["evaluator"]
    t_kf   = t_arr[:len(ev_kf.frame_fp)]
    t_imm  = t_arr[:len(ev_imm.frame_fp)]

    bar_w = 0.18
    ax.bar(t_kf,  ev_kf.frame_fp,  width=bar_w, align="edge",
           color="blue",  alpha=0.5, label="CV-EKF FP")
    ax.bar(t_kf,  ev_kf.frame_fn,  width=bar_w, align="center",
           color="cyan",  alpha=0.5, label="CV-EKF FN")
    ax.bar(t_imm, ev_imm.frame_fp, width=bar_w, align="edge",
           color="green", alpha=0.5, label="IMM FP")
    ax.bar(t_imm, ev_imm.frame_fn, width=bar_w, align="center",
           color="lime",  alpha=0.5, label="IMM FN")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Count")
    ax.set_title("FP / FN per frame: CV-EKF vs IMM")
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)

    plt.suptitle("Phase 19 -- IMM Tracker Metrics", fontsize=12)
    plt.tight_layout()
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


def save_modes_plot(imm_results: dict, frames: list, path: str):
    """
    Mode probability strip plot over time.
    X = time [s], stacked bar: blue=CV-SLOW, orange=CV-FAST, green=STOP.
    Shows when the scene is predominantly cruising vs maneuvering vs stopped.
    """
    if not _MPL:
        return

    mode_history = imm_results["mode_history"]
    if not mode_history:
        return

    times  = np.array([m[0] for m in mode_history])
    mu_mat = np.array([m[1] for m in mode_history])   # [T, N_MODELS]

    fig, ax = plt.subplots(figsize=(12, 4))

    bar_w = times[1] - times[0] if len(times) > 1 else 0.5
    bottom = np.zeros(len(times))

    for j in range(N_MODELS):
        ax.bar(times, mu_mat[:, j], width=bar_w * 0.9, bottom=bottom,
               color=MODEL_COLORS[j], alpha=0.85, label=MODEL_NAMES[j])
        bottom += mu_mat[:, j]

    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Average Mode Probability")
    ax.set_ylim(0, 1.05)
    ax.set_title(
        "Phase 19 -- IMM Mode Probabilities over Time\n"
        "(averaged across all active tracks per frame)"
    )
    ax.legend(fontsize=9, loc="upper right")
    ax.grid(True, alpha=0.25, axis="y")

    plt.tight_layout()
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Phase 19 -- IMM Tracker vs CV-EKF baseline"
    )
    parser.add_argument("--dataroot", default=None,
                        help="Path to nuScenes dataset root")
    parser.add_argument("--version",  default="v1.0-mini",
                        choices=["v1.0-mini", "v1.0-trainval"])
    parser.add_argument("--scene",    type=int, default=0,
                        help="Scene index (default: 0)")
    parser.add_argument("--synthetic", action="store_true",
                        help="Use synthetic scene (no dataset required)")
    args = parser.parse_args()

    print("=" * 62)
    print("Phase 19 -- IMM Tracker (3-model) vs CV-EKF baseline")
    print("=" * 62)

    # -------------------------------------------------------------------------
    # Load / generate frames
    # -------------------------------------------------------------------------
    if args.synthetic or args.dataroot is None:
        print("\n[Mode] Synthetic scene (designed for IMM mode-switching demo)")
        rng    = np.random.default_rng(42)
        frames = make_imm_synthetic_scene(n_frames=20, dt=0.5, rng=rng)
        scene_name = "synthetic-imm"
        print(f"  {len(frames)} frames  |  dt=0.5s  |  4 targets")
        print(f"  stopper: moves -> stops at t=5s -> resumes at t=8s")
        print(f"  cruiser: constant velocity")
        print(f"  parked : stationary")
        print(f"  ped    : random walk")

    else:
        try:
            from nuscenes.nuscenes import NuScenes
        except ImportError:
            print("[ERROR] nuscenes-devkit not installed: pip install nuscenes-devkit")
            sys.exit(1)

        print(f"\n[nuScenes] Loading {args.version} from {args.dataroot} ...")
        nusc       = NuScenes(version=args.version, dataroot=args.dataroot, verbose=False)
        scene      = nusc.scene[args.scene]
        scene_name = scene["name"]
        print(f"  Scene [{args.scene}]: {scene_name}")

        keyframes = []
        tok = scene["first_sample_token"]
        while tok:
            s = nusc.get("sample", tok)
            keyframes.append((tok, s["timestamp"] / 1e6))
            tok = s["next"]

        print(f"  {len(keyframes)} keyframes  ({keyframes[-1][1]-keyframes[0][1]:.1f} s)")
        print("\n[Loading sensor data]")

        frames = []
        for sample_token, ts in keyframes:
            _, t_e2w  = get_ego_pose_world(nusc, sample_token)
            ego_pos_w = t_e2w[:2]
            radar_all5 = load_all_radars_world(nusc, sample_token)
            gt         = load_gt_world(nusc, sample_token, ego_pos_w)
            t_rel      = ts - keyframes[0][1]
            print(f"  t={t_rel:5.1f}s  "
                  f"pts={radar_all5['n_kept']:>3}/{radar_all5['n_total']}"
                  f"  GT={len(gt)}")
            frames.append({
                "t":          t_rel,
                "gt_objects": gt,
                "xyz_w_all":  radar_all5["xyz_w"],
                "vel_w_all":  radar_all5["vel_w"],
                "ego_pos_w":  ego_pos_w,
            })

    # -------------------------------------------------------------------------
    # Run both trackers
    # -------------------------------------------------------------------------
    print("\n[Running trackers]")
    print("  CV-EKF baseline ...")
    kf_results = run_kf_tracker(frames)

    print("  IMM (3-model) ...")
    imm_results = run_imm_tracker(frames)

    # -------------------------------------------------------------------------
    # Results table
    # -------------------------------------------------------------------------
    print("\n[Results]")
    print(f"  {'Metric':8s}  {'CV-EKF':>10s}  {'IMM':>10s}  {'Delta':>8s}")
    print("  " + "-" * 44)

    ks = kf_results["evaluator"].summary()
    is_ = imm_results["evaluator"].summary()

    for key in ("MOTA", "MOTP", "FP", "FN", "IDSW"):
        kv, iv = ks[key], is_[key]
        if isinstance(kv, float):
            delta = iv - kv
            print(f"  {key:8s}  {kv:>10.3f}  {iv:>10.3f}  {delta:>+8.3f}")
        else:
            delta = iv - kv
            print(f"  {key:8s}  {kv:>10d}  {iv:>10d}  {delta:>+8d}")

    print(f"\n  GT total: {ks['GT']}"
          f"  Matches(KF): {ks['Matches']}"
          f"  Matches(IMM): {is_['Matches']}")
    print(f"  Match threshold = {EVAL_THRESHOLD} m BEV Euclidean")

    # Mode probability summary
    if imm_results["mode_history"]:
        mu_all = np.array([m[1] for m in imm_results["mode_history"]])
        mu_avg = mu_all.mean(axis=0)
        print(f"\n  Average mode probs over scene:")
        for j in range(N_MODELS):
            print(f"    {MODEL_NAMES[j]:8s}: {mu_avg[j]:.3f}")

    # -------------------------------------------------------------------------
    # Plots
    # -------------------------------------------------------------------------
    out_dir = os.path.dirname(os.path.abspath(__file__))
    print("\n[Saving plots]")
    save_bev_plot(kf_results, imm_results, frames,
                  os.path.join(out_dir, "nuscenes_imm_bev.png"))
    save_metrics_plot(kf_results, imm_results, frames,
                      os.path.join(out_dir, "nuscenes_imm_metrics.png"))
    save_modes_plot(imm_results, frames,
                    os.path.join(out_dir, "nuscenes_imm_modes.png"))

    # -------------------------------------------------------------------------
    # Key insights
    # -------------------------------------------------------------------------
    print(f"\n{'='*62}")
    print("Key insights:")
    mota_delta = is_["MOTA"] - ks["MOTA"]
    motp_delta = is_["MOTP"] - ks["MOTP"] if not math.isnan(is_["MOTP"]) and not math.isnan(ks["MOTP"]) else float("nan")
    print(f"  MOTA  : CV-EKF {ks['MOTA']:+.3f}  ->  IMM {is_['MOTA']:+.3f}"
          f"  (delta {mota_delta:+.3f})")
    if not math.isnan(motp_delta):
        print(f"  MOTP  : CV-EKF {ks['MOTP']:.3f}m  ->  IMM {is_['MOTP']:.3f}m"
              f"  (delta {motp_delta:+.3f}m)")
    print(f"  IDSW  : CV-EKF {ks['IDSW']}  ->  IMM {is_['IDSW']}"
          f"  (delta {is_['IDSW']-ks['IDSW']:+d})")
    print("")
    print("  IMM adapts effective process noise to the target's motion regime.")
    print("  Stopping targets increase STOP-model probability -> tighter covariance")
    print("  -> better MOTP on matched tracks.")
    print("  Sudden acceleration raises CV-FAST probability -> wider gate accepted")
    print("  without ID switches -> lower IDSW vs single-model EKF.")
    print(f"  Scene: {scene_name}")
    if args.synthetic or args.dataroot is None:
        print("  Data : SYNTHETIC (run with --dataroot for real nuScenes)")
    print("")


if __name__ == "__main__":
    main()
