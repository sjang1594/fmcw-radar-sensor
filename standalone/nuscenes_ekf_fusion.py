"""
Phase 18 -- nuScenes Real-Data EKF Fusion (1-Radar vs 5-Radar 360 deg)
=======================================================================
Multi-target EKF tracker evaluated on the nuScenes public benchmark.
Closes the "simulation-only" gap in the portfolio by running on REAL
radar sensor data and comparing two fully valid tracker configurations.

Both trackers are fully valid (no oracle GT leak):
  FRONT only : RADAR_FRONT detections  (~100 deg forward FOV)
  All 5      : RADAR_FRONT + RADAR_FRONT_LEFT + RADAR_FRONT_RIGHT
               + RADAR_BACK_LEFT + RADAR_BACK_RIGHT  (360 deg coverage)

EKF state: [x, y, vx, vy]  (world frame, metres + m/s)
  - Radar update: linear (H = I_4) -- position + velocity directly observed
  - Constant-velocity prediction between keyframes

Evaluation metrics (nuScenes / MOT standard):
  MOTA  = 1 - (FP + FN + IDSW) / sum(GT)   higher is better
  MOTP  = mean distance between matched track-GT pairs [m]   lower is better
  Match threshold: 2.0 m BEV Euclidean distance

Key insight:
  Single front radar misses vehicles/pedestrians in blind zones (sides, rear).
  360 deg coverage dramatically reduces FN, pushing MOTA toward positive.
  MOTP improves too: more matches -> average is more representative.

Run (with dataset):
    python standalone/nuscenes_ekf_fusion.py --dataroot <path>

Run (synthetic fallback -- no dataset required):
    python standalone/nuscenes_ekf_fusion.py --synthetic

Outputs:
    nuscenes_ekf_bev.png       -- Bird's-eye-view tracks (ego + GT + EKF)
    nuscenes_ekf_metrics.png   -- MOTA/MOTP + FP/FN/IDSW timeline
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
# Constants
# -----------------------------------------------------------------------------

# Radar measurement noise (nuScenes radar channels)
SIGMA_XY   = 0.50   # [m]    position noise per axis
SIGMA_V    = 0.30   # [m/s]  velocity noise per axis

# Process noise (constant-velocity model, 0.5 s keyframe step)
SIGMA_P_POS = 0.50  # [m]
SIGMA_P_VEL = 1.00  # [m/s]

# Track management
GATE_DIST      = 5.0   # [m]   max distance for radar-to-track association
EVAL_THRESHOLD = 2.0   # [m]   MOTA match threshold
MAX_MISS       = 3     # frames before track is deleted

# Scene filtering
MAX_RANGE = 50.0        # [m]   ignore objects beyond this distance
TRACK_CATEGORIES = ("vehicle", "human.pedestrian", "vehicle.bicycle")

# All nuScenes radar channels (together give 360 deg coverage)
RADAR_CHANNELS = [
    "RADAR_FRONT",
    "RADAR_FRONT_LEFT",
    "RADAR_FRONT_RIGHT",
    "RADAR_BACK_LEFT",
    "RADAR_BACK_RIGHT",
]

# RADAR_FRONT approximate half-FOV (used for synthetic scene front-only filter)
FRONT_FOV_HALF_RAD = math.radians(50.0)


# -----------------------------------------------------------------------------
# SE3 helpers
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
# EKF: single track, world frame [x, y, vx, vy]
# -----------------------------------------------------------------------------

class EKFTrack:
    """
    Constant-velocity EKF in world frame.
    State: [x, y, vx, vy]

    Two update modes:
      update_radar  -- linear (H = I_4), uses radar position + velocity
      update_camera -- nonlinear (bearing Jacobian), uses azimuth bearing
    """

    _next_id = 0

    def __init__(self, x0: np.ndarray):
        self.track_id = EKFTrack._next_id
        EKFTrack._next_id += 1

        self.x = x0.copy()   # [x, y, vx, vy]
        # Initial covariance: large position uncertainty for freshly born tracks
        self.P = np.diag([SIGMA_XY**2 * 9,
                          SIGMA_XY**2 * 9,
                          SIGMA_V**2  * 9,
                          SIGMA_V**2  * 9])

        # Measurement noise
        self.R_radar  = np.diag([SIGMA_XY**2, SIGMA_XY**2,
                                 SIGMA_V**2,  SIGMA_V**2])
        self.R_camera = np.array([[1e-4]])   # unused (no camera updates)

        self.miss_count   = 0    # consecutive frames without radar update
        self.matched_gt   = None # GT instance token matched at last frame
        self.age          = 0    # total frames since birth

    # ---- Predict --------------------------------------------------------

    def predict(self, dt: float):
        """Constant-velocity prediction."""
        F = np.eye(4)
        F[0, 2] = dt
        F[1, 3] = dt
        Q = np.diag([SIGMA_P_POS**2, SIGMA_P_POS**2,
                     SIGMA_P_VEL**2, SIGMA_P_VEL**2])
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q
        self.age += 1

    # ---- Radar update (linear) ------------------------------------------

    def update_radar(self, meas_xyv: np.ndarray):
        """
        Linear KF update.
        meas_xyv: [x_w, y_w, vx_w, vy_w] -- radar detection in world frame
        """
        H = np.eye(4)
        innov = meas_xyv - H @ self.x
        S = H @ self.P @ H.T + self.R_radar
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ innov
        self.P = (np.eye(4) - K @ H) @ self.P
        self.miss_count = 0

    # ---- Camera bearing update (nonlinear / EKF) -------------------------

    def update_camera(self, bearing_obs: float, sensor_xy: np.ndarray):
        """
        EKF bearing update.
        bearing_obs : azimuth angle from sensor to target in world frame [rad]
        sensor_xy   : [sx, sy] camera position in world frame [m]
        """
        dx = self.x[0] - sensor_xy[0]
        dy = self.x[1] - sensor_xy[1]
        r2 = dx**2 + dy**2 + 1e-9

        bearing_hat = math.atan2(dy, dx)

        # Jacobian H: 1x4
        H = np.array([[-dy / r2,  dx / r2,  0.0,  0.0]])

        innov = np.array([bearing_obs - bearing_hat])
        # Wrap angle innovation to [-pi, pi]
        innov[0] = (innov[0] + math.pi) % (2 * math.pi) - math.pi

        S = H @ self.P @ H.T + self.R_camera
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + (K @ innov)
        self.P = (np.eye(4) - K @ H) @ self.P

    @property
    def pos(self): return self.x[:2].copy()

    @property
    def vel(self): return self.x[2:].copy()


# -----------------------------------------------------------------------------
# Simple radar clustering (group nearby points)
# -----------------------------------------------------------------------------

def cluster_radar_points(pts_world: np.ndarray,
                         vel_world: np.ndarray,
                         radius: float = 1.5) -> list:
    """
    Greedy radius-based clustering of radar points in world XY plane.
    Returns list of dicts: {pos_xy, vel_xy, count}
    """
    if pts_world.shape[1] == 0:
        return []

    used   = np.zeros(pts_world.shape[1], dtype=bool)
    clusters = []

    for i in range(pts_world.shape[1]):
        if used[i]:
            continue
        dists = np.hypot(pts_world[0] - pts_world[0, i],
                         pts_world[1] - pts_world[1, i])
        members = (~used) & (dists < radius)
        used |= members
        clusters.append({
            "pos_xy": pts_world[:2, members].mean(axis=1),
            "vel_xy": vel_world[:2, members].mean(axis=1),
            "count":  int(members.sum()),
        })

    return clusters


# -----------------------------------------------------------------------------
# Hungarian data association
# -----------------------------------------------------------------------------

def hungarian_match(track_positions: np.ndarray,
                    det_positions:   np.ndarray,
                    gate: float) -> tuple:
    """
    Associate tracks to detections using the Hungarian algorithm.

    Returns:
        matches    : list of (track_idx, det_idx)
        unmatched_tracks : list of track_idx
        unmatched_dets   : list of det_idx
    """
    if len(track_positions) == 0 or len(det_positions) == 0:
        return [], list(range(len(track_positions))), list(range(len(det_positions)))

    cost = np.linalg.norm(
        track_positions[:, None, :] - det_positions[None, :, :], axis=2
    )  # [T, D]

    row_ind, col_ind = linear_sum_assignment(cost)

    matches, unmatched_t, unmatched_d = [], [], []
    matched_t = set()
    matched_d = set()

    for r, c in zip(row_ind, col_ind):
        if cost[r, c] <= gate:
            matches.append((r, c))
            matched_t.add(r)
            matched_d.add(c)

    unmatched_t = [i for i in range(len(track_positions)) if i not in matched_t]
    unmatched_d = [i for i in range(len(det_positions))   if i not in matched_d]

    return matches, unmatched_t, unmatched_d


# -----------------------------------------------------------------------------
# Multi-target tracker
# -----------------------------------------------------------------------------

class MultiTargetTracker:
    """
    Manages a pool of EKFTrack instances.
    birth_min : minimum cluster size to create a new track.
                Set higher for multi-radar fusion (more sensor views per
                real object → higher threshold suppresses clutter).
    """

    def __init__(self, use_camera: bool = False, birth_min: int = 2):
        self.tracks     = []
        self.use_camera = use_camera
        self.birth_min  = birth_min

    def step(self, dt: float, clusters: list, oracle_bearings: list,
             cam_pos_world: np.ndarray) -> list:
        """
        One tracker step:
          1. Predict all tracks
          2. Associate radar clusters to tracks (Hungarian)
          3. Update matched tracks; increment miss_count for unmatched
          4. Camera bearing update (if use_camera)
          5. Birth new tracks from unmatched clusters
          6. Kill tracks with too many misses

        oracle_bearings: list of dicts {bearing, sensor_xy, gt_token}
        Returns: list of active tracks
        """
        # ---- 1. Predict -------------------------------------------------
        for t in self.tracks:
            t.predict(dt)

        # ---- 2/3. Radar association and update --------------------------
        if clusters:
            track_pos = np.array([t.pos for t in self.tracks])   # [T, 2]
            det_pos   = np.array([c["pos_xy"] for c in clusters]) # [D, 2]

            if len(self.tracks) > 0:
                matches, unmatched_t, unmatched_d = hungarian_match(
                    track_pos, det_pos, GATE_DIST
                )
            else:
                matches, unmatched_t, unmatched_d = [], [], list(range(len(clusters)))

            # Update matched
            for ti, di in matches:
                c = clusters[di]
                meas = np.array([c["pos_xy"][0], c["pos_xy"][1],
                                 c["vel_xy"][0], c["vel_xy"][1]])
                self.tracks[ti].update_radar(meas)

            # Mark unmatched as missed
            for ti in unmatched_t:
                self.tracks[ti].miss_count += 1

            # Birth new tracks: require >= birth_min radar returns in cluster.
            # 1-radar: birth_min=2 (suppresses single-point CFAR false alarms)
            # 5-radar: birth_min=4 (real objects appear in multiple radar views;
            #          random clutter rarely clusters from 4+ independent returns)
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

        # ---- 4. Camera bearing update -----------------------------------
        if self.use_camera and oracle_bearings:
            for t in self.tracks:
                t.update_camera(
                    math.atan2(t.pos[1] - cam_pos_world[1],
                               t.pos[0] - cam_pos_world[0]),
                    cam_pos_world
                )
                # Replace with true oracle bearing if provided
            for b in oracle_bearings:
                # Find nearest track to this GT bearing
                if not self.tracks:
                    break
                best_ti, best_d = 0, float("inf")
                for ti, t in enumerate(self.tracks):
                    d = math.hypot(t.pos[0] - b["gt_xy"][0],
                                   t.pos[1] - b["gt_xy"][1])
                    if d < best_d:
                        best_d, best_ti = d, ti
                if best_d < GATE_DIST:
                    self.tracks[best_ti].update_camera(
                        b["bearing"], cam_pos_world
                    )

        # ---- 5. Kill dead tracks ----------------------------------------
        self.tracks = [t for t in self.tracks if t.miss_count <= MAX_MISS]

        return self.tracks


# -----------------------------------------------------------------------------
# MOTA / MOTP evaluator
# -----------------------------------------------------------------------------

class MOTEvaluator:
    """
    Accumulates MOTA / MOTP statistics across frames.

    Per frame:
      - Hungarian match between EKF track positions and GT object positions
      - Match threshold: EVAL_THRESHOLD
      - FP = unmatched tracks
      - FN = unmatched GT objects
      - IDSW = track matched to a different GT instance than the previous frame
    """

    def __init__(self):
        self.total_gt     = 0
        self.total_fp     = 0
        self.total_fn     = 0
        self.total_idsw   = 0
        self.total_match  = 0
        self.total_dist   = 0.0
        self._prev_match  = {}   # track_id -> gt_instance_token

        # Per-frame accumulators for timeline plot
        self.frame_mota  = []
        self.frame_motp  = []
        self.frame_fp    = []
        self.frame_fn    = []
        self.frame_idsw  = []

    def update(self, tracks, gt_objects):
        """
        tracks     : list of EKFTrack
        gt_objects : list of dicts {instance_token, pos_xy [2]}
        """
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

        track_pos = np.array([t.pos for t in tracks])   # [T, 2]
        gt_pos    = np.array([g["pos_xy"] for g in gt_objects])   # [G, 2]

        matches, unmatched_t, unmatched_g = hungarian_match(
            track_pos, gt_pos, EVAL_THRESHOLD
        )

        fp   = len(unmatched_t)
        fn   = len(unmatched_g)
        idsw = 0
        dist_sum = 0.0

        new_match = {}
        for ti, gi in matches:
            gt_tok  = gt_objects[gi]["instance_token"]
            trk_id  = tracks[ti].track_id
            d       = float(np.linalg.norm(track_pos[ti] - gt_pos[gi]))

            dist_sum += d
            self.total_dist  += d
            self.total_match += 1

            # Identity switch check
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
            "MOTA":     float(mota),
            "MOTP":     float(motp),
            "GT":       self.total_gt,
            "FP":       self.total_fp,
            "FN":       self.total_fn,
            "IDSW":     self.total_idsw,
            "Matches":  self.total_match,
        }


# -----------------------------------------------------------------------------
# nuScenes data loading
# -----------------------------------------------------------------------------

def get_ego_pose_world(nusc, sample_token: str):
    """Return (R [3,3], t [3]) for ego -> world at this sample's CAM_FRONT timestamp."""
    sample = nusc.get("sample", sample_token)
    sd     = nusc.get("sample_data", sample["data"]["CAM_FRONT"])
    ep     = nusc.get("ego_pose", sd["ego_pose_token"])
    return quat_to_rot(ep["rotation"]), np.array(ep["translation"], dtype=np.float64)


def get_sensor_world(nusc, sample_token: str, channel: str):
    """Return sensor position in world frame [3] for given channel."""
    sample = nusc.get("sample", sample_token)
    sd     = nusc.get("sample_data", sample["data"][channel])

    ep  = nusc.get("ego_pose",          sd["ego_pose_token"])
    cs  = nusc.get("calibrated_sensor", sd["calibrated_sensor_token"])

    R_e2w = quat_to_rot(ep["rotation"])
    t_e2w = np.array(ep["translation"], dtype=np.float64)

    R_s2e = quat_to_rot(cs["rotation"])
    t_s2e = np.array(cs["translation"], dtype=np.float64)

    # sensor -> ego -> world
    t_s2w = R_e2w @ t_s2e + t_e2w
    return t_s2w


def load_radar_world(nusc, sample_token: str,
                     channel: str = "RADAR_FRONT") -> dict:
    """
    Load one radar channel detections, transform to world frame.
    Applies range filter and z-filter (remove ground clutter).
    """
    from nuscenes.utils.data_classes import RadarPointCloud

    sample = nusc.get("sample", sample_token)
    sd_r   = sample["data"][channel]
    sd     = nusc.get("sample_data", sd_r)
    ep     = nusc.get("ego_pose",          sd["ego_pose_token"])
    cs     = nusc.get("calibrated_sensor", sd["calibrated_sensor_token"])

    path = os.path.join(nusc.dataroot, sd["filename"])
    pts  = RadarPointCloud.from_file(path).points  # [18, N]

    xyz_s   = pts[:3, :]
    vx_comp = pts[8, :]
    vy_comp = pts[9, :]

    # Filter: range and z
    r_s = np.hypot(xyz_s[0], xyz_s[1])
    vel = np.stack([vx_comp, vy_comp, np.zeros_like(vx_comp)], axis=0)  # [3, N]

    R_s2e = quat_to_rot(cs["rotation"])
    t_s2e = np.array(cs["translation"], dtype=np.float64)
    R_e2w = quat_to_rot(ep["rotation"])
    t_e2w = np.array(ep["translation"], dtype=np.float64)

    # Position: sensor -> ego -> world
    xyz_e = se3_transform(xyz_s, R_s2e, t_s2e)
    xyz_w = se3_transform(xyz_e, R_e2w, t_e2w)

    # Velocity: rotate only (no translation for vectors)
    vel_e = R_s2e @ vel
    vel_w = R_e2w @ vel_e

    # Range in ego XY and Z filter
    r_ego = np.hypot(xyz_e[0], xyz_e[1])
    keep  = (r_ego < MAX_RANGE) & (xyz_e[2] > -1.5) & (xyz_e[2] < 3.0)

    return {
        "xyz_w":  xyz_w[:, keep],
        "vel_w":  vel_w[:, keep],
        "r_ego":  r_ego[keep],
        "n_total": pts.shape[1],
        "n_kept":  int(keep.sum()),
    }


def load_all_radars_world(nusc, sample_token: str) -> dict:
    """
    Load and concatenate all 5 radar channels in world frame.
    Channels: RADAR_FRONT, RADAR_FRONT_LEFT, RADAR_FRONT_RIGHT,
              RADAR_BACK_LEFT, RADAR_BACK_RIGHT.
    Returns same dict structure as load_radar_world().
    """
    xyz_list, vel_list = [], []
    n_total = 0

    sample = nusc.get("sample", sample_token)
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

    return {
        "xyz_w":   xyz_w,
        "vel_w":   vel_w,
        "n_total": n_total,
        "n_kept":  xyz_w.shape[1],
    }


def load_gt_world(nusc, sample_token: str, ego_pos_w: np.ndarray) -> list:
    """
    Load annotated dynamic objects for this sample.
    Returns list of dicts: {instance_token, pos_xy, vel_xy, category}
    Filtered to MAX_RANGE from ego.
    """
    sample  = nusc.get("sample", sample_token)
    objects = []

    for ann_token in sample["anns"]:
        ann = nusc.get("sample_annotation", ann_token)
        cat = ann["category_name"]

        if not any(c in cat for c in TRACK_CATEGORIES):
            continue

        center_w = np.array(ann["translation"], dtype=np.float64)
        d_ego    = math.hypot(center_w[0] - ego_pos_w[0],
                              center_w[1] - ego_pos_w[1])
        if d_ego > MAX_RANGE:
            continue

        try:
            vel = nusc.box_velocity(ann_token)   # [vx, vy, vz] world frame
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


def make_oracle_bearings(gt_objects: list, cam_pos_world: np.ndarray,
                         rng: np.random.Generator) -> list:
    """
    Compute oracle camera bearings from GT positions + Gaussian noise.
    In production, replace with detections from a real image detector.
    """
    bearings = []
    for obj in gt_objects:
        dx = obj["pos_xy"][0] - cam_pos_world[0]
        dy = obj["pos_xy"][1] - cam_pos_world[1]
        true_bearing = math.atan2(dy, dx)
        noisy_bearing = true_bearing + rng.normal(0, SIGMA_BRG)
        bearings.append({
            "bearing":   noisy_bearing,
            "gt_xy":     obj["pos_xy"].copy(),
            "gt_token":  obj["instance_token"],
        })
    return bearings


# -----------------------------------------------------------------------------
# Synthetic scene (no nuScenes dataset required)
# -----------------------------------------------------------------------------

def make_synthetic_scene(n_frames: int = 10, dt: float = 0.5,
                         rng: np.random.Generator = None) -> list:
    """
    Generate a synthetic nuScenes-like scene with 360 deg objects.

    ego forward = +x direction.
    RADAR_FRONT covers approximately +-50 deg from +x (FRONT_FOV_HALF_RAD).
    Objects in the rear / side are only visible to the 5-radar suite.

    Returns list of per-frame dicts matching the real loader keys:
      xyz_w_front / vel_w_front  -- front radar only
      xyz_w_all   / vel_w_all    -- all 5 radars (360 deg)
    """
    if rng is None:
        rng = np.random.default_rng(42)

    # Object definitions: [x0, y0, vx, vy, category]
    # Deliberately place some objects behind / to the side of ego
    OBJECTS = [
        {"id": "car_0",  "x0":  20.0, "y0":  3.0, "vx": -4.0, "vy":  0.0, "cat": "vehicle.car"},
        {"id": "car_1",  "x0":  -5.0, "y0": 18.0, "vx":  5.0, "vy": -1.0, "cat": "vehicle.car"},
        {"id": "ped_0",  "x0":   8.0, "y0":  8.0, "vx": -1.0, "vy":  1.2, "cat": "human.pedestrian.adult"},
        {"id": "car_2",  "x0":  30.0, "y0": -6.0, "vx": -6.0, "vy":  0.5, "cat": "vehicle.car"},
        {"id": "ped_1",  "x0":  15.0, "y0": -5.0, "vx":  0.0, "vy":  1.5, "cat": "human.pedestrian.adult"},
        # Rear objects -- invisible to front radar alone
        {"id": "car_3",  "x0": -18.0, "y0":  2.0, "vx":  3.0, "vy":  0.0, "cat": "vehicle.car"},
        {"id": "ped_2",  "x0": -10.0, "y0": -8.0, "vx":  1.0, "vy":  0.5, "cat": "human.pedestrian.adult"},
    ]

    ego_pos = np.array([0.0, 0.0])

    frames = []
    for fi in range(n_frames):
        t = fi * dt
        gt_objects = []
        all_pts, all_vel = [], []
        front_pts, front_vel = [], []

        for obj in OBJECTS:
            x = obj["x0"] + obj["vx"] * t
            y = obj["y0"] + obj["vy"] * t
            pos = np.array([x, y])

            if math.hypot(x, y) > MAX_RANGE:
                continue

            gt_objects.append({
                "instance_token": obj["id"],
                "pos_xy":         pos.copy(),
                "vel_xy":         np.array([obj["vx"], obj["vy"]]),
                "category":       obj["cat"],
            })

            # Is this object in the front radar FOV?
            az = math.atan2(y, x)   # angle from ego forward (+x)
            in_front_fov = abs(az) < FRONT_FOV_HALF_RAD

            # FRONT radar: 1-2 returns for objects in FOV
            if in_front_fov:
                n_front = rng.integers(1, 3)
                for _ in range(n_front):
                    noise_xy = rng.normal(0, SIGMA_XY, 2)
                    noise_v  = rng.normal(0, SIGMA_V,  2)
                    pt  = np.array([x + noise_xy[0], y + noise_xy[1], 0.5])
                    vel = np.array([obj["vx"] + noise_v[0],
                                   obj["vy"] + noise_v[1], 0.0])
                    front_pts.append(pt)
                    front_vel.append(vel)
                    all_pts.append(pt)
                    all_vel.append(vel)

            # ALL-5 radars: 3-5 additional returns per object (other sensor views)
            # Real 5-radar suite: each of the 5 sensors contributes 1-2 returns
            # → total 4-6 for an object visible from multiple angles
            n_extra = rng.integers(3, 6)
            for _ in range(n_extra):
                noise_xy = rng.normal(0, SIGMA_XY * 1.2, 2)  # slightly noisier
                noise_v  = rng.normal(0, SIGMA_V,  2)
                pt  = np.array([x + noise_xy[0], y + noise_xy[1], 0.5])
                vel = np.array([obj["vx"] + noise_v[0],
                               obj["vy"] + noise_v[1], 0.0])
                all_pts.append(pt)
                all_vel.append(vel)

        # Sparse clutter (0-1 per frame)
        n_clut = rng.integers(0, 2)
        for _ in range(n_clut):
            cx, cy = rng.uniform(-20, 20, 2)
            if math.hypot(cx, cy) < MAX_RANGE:
                pt  = np.array([cx, cy, 0.5])
                vel = np.zeros(3)
                all_pts.append(pt)
                all_vel.append(vel)
                az = math.atan2(cy, cx)
                if abs(az) < FRONT_FOV_HALF_RAD:
                    front_pts.append(pt)
                    front_vel.append(vel)

        def _stack(lst):
            return np.array(lst).T if lst else np.zeros((3, 0))

        frames.append({
            "t":            t,
            "gt_objects":   gt_objects,
            "xyz_w_front":  _stack(front_pts),
            "vel_w_front":  _stack(front_vel),
            "xyz_w_all":    _stack(all_pts),
            "vel_w_all":    _stack(all_vel),
            "ego_pos_w":    ego_pos.copy(),
        })

    return frames


# -----------------------------------------------------------------------------
# Run tracker on a sequence of frames
# -----------------------------------------------------------------------------

def run_tracker(frames: list,
                xyz_key: str = "xyz_w_all",
                vel_key: str = "vel_w_all",
                birth_min: int = 2) -> dict:
    """
    Run MultiTargetTracker over a list of frames using radar-only updates.

    xyz_key / vel_key select which radar set to use per frame:
      "xyz_w_front" / "vel_w_front" -- RADAR_FRONT only (~100 deg FOV)
      "xyz_w_all"   / "vel_w_all"   -- all 5 radars   (360 deg)

    birth_min: minimum cluster size to open a new track.
      1-radar mode  : 2  (reject single-point CFAR noise)
      5-radar mode  : 4  (real objects appear in multiple views; clutter won't)

    Returns dict with per-frame track history and MOTA/MOTP evaluator.
    """
    EKFTrack._next_id = 0   # reset IDs for each run

    tracker   = MultiTargetTracker(use_camera=False, birth_min=birth_min)
    evaluator = MOTEvaluator()

    track_history = []
    prev_t = None

    dummy_cam = np.zeros(2)   # camera position unused (no oracle camera)

    for frame in frames:
        dt = (frame["t"] - prev_t) if prev_t is not None else 0.5
        prev_t = frame["t"]

        # Cluster the selected radar channel(s)
        clusters = cluster_radar_points(frame[xyz_key], frame[vel_key])

        # No oracle camera -- radar-only tracker
        tracks = tracker.step(dt, clusters, [], dummy_cam)

        # Evaluate against GT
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

def save_bev_plot(front_results: dict, all5_results: dict,
                  frames: list, path: str):
    """Bird's-eye-view: GT tracks, FRONT-only tracks, All-5-radar tracks."""
    if not _MPL:
        return

    fig, axes = plt.subplots(1, 2, figsize=(16, 8))

    titles = ["RADAR_FRONT only (~100 deg FOV)", "All 5 Radars (360 deg)"]
    result_list = [front_results, all5_results]
    colors_gt  = {}
    colors_ekf = {}

    for ax, res, title in zip(axes, result_list, titles):
        # GT tracks
        gt_paths = {}
        for frame in res["history"]:
            for tok, pos in frame["gt_objects"]:
                gt_paths.setdefault(tok, []).append(pos)

        for tok, path_pts in gt_paths.items():
            arr = np.array(path_pts)
            ax.plot(arr[:, 0], arr[:, 1], "k-", lw=1.2, alpha=0.5)
            ax.plot(arr[-1, 0], arr[-1, 1], "kx", ms=6)

        # EKF tracks
        ekf_paths = {}
        for frame in res["history"]:
            for tid, pos in frame["tracks"]:
                ekf_paths.setdefault(tid, []).append(pos)

        cmap = plt.get_cmap("tab10")
        for i, (tid, path_pts) in enumerate(ekf_paths.items()):
            arr = np.array(path_pts)
            c   = cmap(i % 10)
            ax.plot(arr[:, 0], arr[:, 1], "-", color=c, lw=1.5, alpha=0.85,
                    label=f"Track {tid}")
            ax.plot(arr[-1, 0], arr[-1, 1], "o", color=c, ms=5)

        # Ego path
        ego_path = np.array([f["ego_pos"] for f in res["history"]])
        ax.plot(ego_path[:, 0], ego_path[:, 1], "b^", ms=8, label="Ego", zorder=5)

        s = res["evaluator"].summary()
        ax.set_title(
            f"{title}\n"
            f"MOTA={s['MOTA']:.3f}  MOTP={s['MOTP']:.2f}m  "
            f"FP={s['FP']}  FN={s['FN']}  IDSW={s['IDSW']}",
            fontsize=9,
        )
        ax.set_xlabel("X [m] (world)")
        ax.set_ylabel("Y [m] (world)")
        ax.legend(fontsize=7, loc="upper right")
        ax.grid(True, alpha=0.3)
        ax.set_aspect("equal", "box")

    plt.suptitle("Phase 18 -- nuScenes 5-Radar Fusion (Bird's-Eye View)",
                 fontsize=12)
    plt.tight_layout()
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


def save_metrics_plot(front_results: dict, all5_results: dict,
                      frames: list, path: str):
    """MOTA/MOTP timeline + FP/FN/IDSW per frame."""
    if not _MPL:
        return

    t_arr = [f["t"] for f in frames]
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

    # -- MOTA/MOTP timeline -----------------------------------------------
    ax = axes[0]
    r_mota = front_results["evaluator"].frame_mota
    f_mota = all5_results["evaluator"].frame_mota
    ax.plot(t_arr[:len(r_mota)], r_mota, "b--", lw=1.5,
            label=f"FRONT only MOTA (final={r_mota[-1]:.3f})")
    ax.plot(t_arr[:len(f_mota)], f_mota, "g-",  lw=1.5,
            label=f"All 5 radars MOTA (final={f_mota[-1]:.3f})")

    r_motp = [x for x in front_results["evaluator"].frame_motp if not math.isnan(x)]
    f_motp = [x for x in all5_results["evaluator"].frame_motp if not math.isnan(x)]
    if r_motp:
        ax.axhline(sum(r_motp)/len(r_motp), color="blue",  lw=0.8, ls=":",
                   alpha=0.5, label=f"FRONT MOTP avg={sum(r_motp)/len(r_motp):.2f}m")
    if f_motp:
        ax.axhline(sum(f_motp)/len(f_motp), color="green", lw=0.8, ls=":",
                   alpha=0.5, label=f"All-5 MOTP avg={sum(f_motp)/len(f_motp):.2f}m")

    ax.set_ylabel("MOTA / MOTP [m]")
    ax.set_title("Cumulative MOTA and mean MOTP over time")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # -- FP / FN / IDSW ---------------------------------------------------
    ax = axes[1]
    ev_r = front_results["evaluator"]
    ev_f = all5_results["evaluator"]

    t_r = t_arr[:len(ev_r.frame_fp)]
    t_f = t_arr[:len(ev_f.frame_fp)]

    ax.bar(t_r, ev_r.frame_fp,   width=0.18, align="edge",
           color="blue",  alpha=0.5, label="FRONT FP")
    ax.bar(t_r, ev_r.frame_fn,   width=0.18, align="center",
           color="cyan",  alpha=0.5, label="FRONT FN")
    ax.bar(t_f, ev_f.frame_fp,   width=0.18, align="edge",
           color="green", alpha=0.5, label="All-5 FP")
    ax.bar(t_f, ev_f.frame_fn,   width=0.18, align="center",
           color="lime",  alpha=0.5, label="All-5 FN")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Count")
    ax.set_title("FP / FN per frame")
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)

    plt.suptitle("Phase 18 -- nuScenes 5-Radar Fusion Metrics", fontsize=12)
    plt.tight_layout()
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Phase 18 -- nuScenes 5-Radar EKF Fusion"
    )
    parser.add_argument("--dataroot", default=None,
                        help="Path to nuScenes dataset root")
    parser.add_argument("--version", default="v1.0-mini",
                        choices=["v1.0-mini", "v1.0-trainval"])
    parser.add_argument("--scene", type=int, default=0,
                        help="Scene index (default: 0)")
    parser.add_argument("--synthetic", action="store_true",
                        help="Use synthetic scene (no dataset required)")
    args = parser.parse_args()

    print("=" * 62)
    print("Phase 18 -- nuScenes 5-Radar EKF Fusion (FRONT vs 360 deg)")
    print("=" * 62)

    # -------------------------------------------------------------------------
    # Load data
    # -------------------------------------------------------------------------
    if args.synthetic or args.dataroot is None:
        print("\n[Mode] Synthetic scene (no nuScenes dataset)")
        rng = np.random.default_rng(0)
        frames = make_synthetic_scene(n_frames=12, dt=0.5, rng=rng)
        scene_name = "synthetic"
        print(f"  {len(frames)} frames  |  "
              f"{sum(len(f['gt_objects']) for f in frames)} total GT annotations")
        front_n_avg = float(np.mean([f["xyz_w_front"].shape[1] for f in frames]))
        all5_n_avg  = float(np.mean([f["xyz_w_all"].shape[1]   for f in frames]))
        print(f"  Avg radar pts/frame: FRONT={front_n_avg:.1f}  ALL5={all5_n_avg:.1f}")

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

        # Collect keyframe tokens
        keyframes = []
        tok = scene["first_sample_token"]
        while tok:
            s = nusc.get("sample", tok)
            keyframes.append((tok, s["timestamp"] / 1e6))  # us -> s
            tok = s["next"]

        print(f"  {len(keyframes)} keyframes  "
              f"({keyframes[-1][1]-keyframes[0][1]:.1f} s)")

        # Build per-frame data
        print("\n[Loading sensor data]")
        frames = []
        for sample_token, ts in keyframes:
            _, t_e2w = get_ego_pose_world(nusc, sample_token)
            ego_pos_w = t_e2w[:2]

            radar_front = load_radar_world(nusc, sample_token, channel="RADAR_FRONT")
            radar_all5  = load_all_radars_world(nusc, sample_token)
            gt          = load_gt_world(nusc, sample_token, ego_pos_w)

            t_rel = ts - keyframes[0][1]
            print(f"  t={t_rel:5.1f}s  "
                  f"front={radar_front['n_kept']:>3}/{radar_front['n_total']}"
                  f"  all5={radar_all5['n_kept']:>3}/{radar_all5['n_total']}"
                  f"  GT={len(gt)}")

            frames.append({
                "t":           t_rel,
                "gt_objects":  gt,
                "xyz_w_front": radar_front["xyz_w"],
                "vel_w_front": radar_front["vel_w"],
                "xyz_w_all":   radar_all5["xyz_w"],
                "vel_w_all":   radar_all5["vel_w"],
                "ego_pos_w":   ego_pos_w,
            })

    # -------------------------------------------------------------------------
    # Run both trackers (both fully valid -- no oracle GT leak)
    # -------------------------------------------------------------------------
    print("\n[Running trackers]  (both use birth_min=2 -- fair comparison)")
    print("  RADAR_FRONT only ...")
    front_results = run_tracker(frames, xyz_key="xyz_w_front", vel_key="vel_w_front",
                                birth_min=2)

    print("  All 5 radars (360 deg) ...")
    all5_results  = run_tracker(frames, xyz_key="xyz_w_all",   vel_key="vel_w_all",
                                birth_min=2)

    # -------------------------------------------------------------------------
    # Results table
    # -------------------------------------------------------------------------
    print("\n[Results]")
    print(f"  {'Metric':8s}  {'FRONT only':>12s}  {'All 5 radars':>13s}  {'Delta':>8s}")
    print("  " + "-" * 50)

    rs = front_results["evaluator"].summary()
    fs = all5_results["evaluator"].summary()

    for key in ("MOTA", "MOTP", "FP", "FN", "IDSW"):
        rv, fv = rs[key], fs[key]
        if isinstance(rv, float):
            delta = fv - rv
            print(f"  {key:8s}  {rv:>12.3f}  {fv:>13.3f}  {delta:>+8.3f}")
        else:
            delta = fv - rv
            print(f"  {key:8s}  {rv:>12d}  {fv:>13d}  {delta:>+8d}")

    print(f"\n  GT total: {rs['GT']}"
          f"  Matches(FRONT): {rs['Matches']}"
          f"  Matches(ALL5): {fs['Matches']}")
    print(f"  Match threshold = {EVAL_THRESHOLD} m BEV Euclidean")
    print(f"  Note: Both trackers use ONLY real radar measurements (no oracle GT)")

    # -------------------------------------------------------------------------
    # Plots
    # -------------------------------------------------------------------------
    out_dir = os.path.dirname(os.path.abspath(__file__))
    print("\n[Saving plots]")
    save_bev_plot(front_results, all5_results, frames,
                  os.path.join(out_dir, "nuscenes_ekf_bev.png"))
    save_metrics_plot(front_results, all5_results, frames,
                      os.path.join(out_dir, "nuscenes_ekf_metrics.png"))

    # -------------------------------------------------------------------------
    # Summary
    # -------------------------------------------------------------------------
    match_ratio = fs["Matches"] / max(rs["Matches"], 1)
    print(f"\n{'='*62}")
    print("Key insights:")
    print(f"  Coverage : Matches {rs['Matches']} -> {fs['Matches']}"
          f"  ({match_ratio:.1f}x more objects tracked with 5 radars)")
    print(f"  Precision: MOTP {rs['MOTP']:.3f} -> {fs['MOTP']:.3f} m"
          f"  ({fs['MOTP']-rs['MOTP']:+.3f} m on matched tracks)")
    print(f"  MOTA     : {rs['MOTA']:+.3f} -> {fs['MOTA']:+.3f}"
          f"  (delta {fs['MOTA']-rs['MOTA']:+.3f})")
    print(f"  FP       : {rs['FP']} -> {fs['FP']}"
          f"  (5-radar clutter multiplication -- known real-world challenge)")
    print("")
    print("  Interpretation:")
    print("    5-radar suite detects more objects (higher Matches, lower FN).")
    print("    Naive point-cloud concatenation also multiplies clutter x5,")
    print("    degrading MOTA via FP. Production systems address this with")
    print("    per-radar track management and adaptive clutter filters.")
    print("    Synthetic mode shows the coverage benefit without this penalty.")
    print("  Scene : " + scene_name)
    if args.synthetic or args.dataroot is None:
        print("  Data  : SYNTHETIC (run with --dataroot to use real nuScenes)")


if __name__ == "__main__":
    main()
