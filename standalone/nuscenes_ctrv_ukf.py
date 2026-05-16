"""
Phase 25 -- CTRV-UKF Tracker
==============================
Constant Turn Rate and Velocity (CTRV) motion model with Unscented Kalman Filter.

Motivation
----------
Phases 18-24 use a Constant Velocity (CV) model: state = [x, y, vx, vy].
CV assumes straight-line motion -- when a vehicle turns, the model mis-predicts
position, widens the covariance, and may cause ID switches or track loss.

CTRV state = [px, py, v, psi, omega]
  px, py  : world position [m]
  v       : speed (scalar) [m/s]
  psi     : heading angle [rad]
  omega   : yaw rate [rad/s]

CTRV process model (exact integral of arc motion):
  if |omega| > eps:
    px' = px + v/omega * (sin(psi + omega*dt) - sin(psi))
    py' = py + v/omega * (-cos(psi + omega*dt) + cos(psi))
  else (straight):
    px' = px + v*cos(psi)*dt
    py' = py + v*sin(psi)*dt
  v'  = v,  psi' = psi + omega*dt,  omega' = omega

Because CTRV is nonlinear in psi, linearisation (EKF Jacobian) introduces error
at high curvature.  The Unscented Kalman Filter (UKF) avoids linearisation:
  1. Generate 2n+1 = 11 sigma points spanning the state distribution.
  2. Propagate each sigma point through the nonlinear CTRV function.
  3. Recover predicted mean/covariance as weighted sum of propagated points.
  4. Update using standard Kalman gain (measurement is linear: z = [px, py]).

This accurately captures how heading uncertainty propagates through a turn.

Comparison: CV-EKF (Phase 18 baseline) vs CTRV-UKF (Phase 25)

Synthetic scene: 4 targets with curved trajectories designed to expose CV failure:
  arc_car    -- circular arc at omega=0.08 rad/s (vehicle turning corner)
  s_curve    -- S-curve: omega reverses sign at mid-sequence (lane change)
  straight   -- constant velocity (control: both models should match)
  turning_ped-- slow pedestrian making a gradual turn

Outputs:
    nuscenes_ctrv_bev.png     -- BEV: CV-EKF (left) | CTRV-UKF (right), arc GT paths
    nuscenes_ctrv_metrics.png -- MOTA/MOTP timeline + FP/FN bars
    nuscenes_ctrv_heading.png -- Heading psi(t) per track: GT vs CV (derived) vs UKF (direct)

Run:
    python standalone/nuscenes_ctrv_ukf.py --synthetic
    python standalone/nuscenes_ctrv_ukf.py --dataroot data/v1.0-mini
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
# Constants (shared with Phases 18-24)
# ---------------------------------------------------------------------------

SIGMA_XY       = 0.50
SIGMA_V        = 0.30
GATE_DIST      = 5.0
EVAL_THRESHOLD = 2.0
MAX_MISS       = 3
MAX_RANGE      = 50.0

BIRTH_MIN          = 2          # consecutive frames before confirming a track
TRACK_CATEGORIES   = ("vehicle", "human.pedestrian", "vehicle.bicycle")
FRONT_FOV_HALF_RAD = math.radians(50.0)

RADAR_CHANNELS = [
    "RADAR_FRONT", "RADAR_FRONT_LEFT", "RADAR_FRONT_RIGHT",
    "RADAR_BACK_LEFT", "RADAR_BACK_RIGHT",
]

# ---------------------------------------------------------------------------
# CV-EKF matrices (Phase 18 baseline)
# ---------------------------------------------------------------------------

_H_CV = np.array([[1., 0., 0., 0.],
                   [0., 1., 0., 0.]])
_R_CV = np.diag([SIGMA_XY**2, SIGMA_XY**2])
_Q_CV = np.diag([0.25, 0.25, 1.0, 1.0])        # process noise [x,y,vx,vy]

# ---------------------------------------------------------------------------
# CTRV-UKF constants
# ---------------------------------------------------------------------------

N_STATE   = 5        # [px, py, v, psi, omega]
UKF_ALPHA = 0.1
UKF_BETA  = 2.0
UKF_KAPPA = 0.0

# Process noise Q for CTRV state
SIGMA_PROC_XY    = 0.10   # [m]      position  (small -- CTRV predicts well)
SIGMA_PROC_V     = 0.50   # [m/s]   speed jitter
SIGMA_PROC_PSI   = 0.05   # [rad]   heading jitter
SIGMA_PROC_OMEGA = 0.02   # [rad/s] yaw-rate jitter

_Q_CTRV = np.diag([SIGMA_PROC_XY**2, SIGMA_PROC_XY**2,
                    SIGMA_PROC_V**2, SIGMA_PROC_PSI**2, SIGMA_PROC_OMEGA**2])
_R_MEAS = np.diag([SIGMA_XY**2, SIGMA_XY**2])  # [px, py] measurement noise

# Birth covariance for CTRV track
_P_CTRV_BIRTH = np.diag([0.5**2, 0.5**2,   # px, py  [m]
                           2.0**2,            # v       [m/s]
                           0.5**2,            # psi     [rad]
                           0.1**2])           # omega   [rad/s]

# Birth covariance for CV track
_P_CV_BIRTH = np.diag([SIGMA_XY**2*9, SIGMA_XY**2*9,
                        SIGMA_V**2*9,  SIGMA_V**2*9])


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _normalize_angle(a: float) -> float:
    """Wrap angle to [-pi, pi]."""
    return float((a + math.pi) % (2 * math.pi) - math.pi)


def quat_to_rot(q) -> np.ndarray:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return np.array([
        [1-2*(y*y+z*z),   2*(x*y-z*w),   2*(x*z+y*w)],
        [  2*(x*y+z*w), 1-2*(x*x+z*z),   2*(y*z-x*w)],
        [  2*(x*z-y*w),   2*(y*z+x*w), 1-2*(x*x+y*y)],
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
        dists   = np.hypot(pts_world[0]-pts_world[0,i], pts_world[1]-pts_world[1,i])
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
    cost = np.linalg.norm(track_pos[:, None, :] - det_pos[None, :, :], axis=2)
    ri, ci = linear_sum_assignment(cost)
    matches, mt, md = [], set(), set()
    for r, c in zip(ri, ci):
        if cost[r, c] <= gate:
            matches.append((r, c)); mt.add(r); md.add(c)
    return matches, [i for i in range(len(track_pos)) if i not in mt], \
                    [i for i in range(len(det_pos))   if i not in md]


# ---------------------------------------------------------------------------
# MOTEvaluator
# ---------------------------------------------------------------------------

class MOTEvaluator:
    def __init__(self):
        self.total_gt    = 0
        self.total_fp    = 0
        self.total_fn    = 0
        self.total_idsw  = 0
        self.total_match = 0
        self.total_dist  = 0.0
        self._prev_match = {}
        self.frame_mota  = []
        self.frame_motp  = []
        self.frame_fp    = []
        self.frame_fn    = []

    def update(self, tracks, gt_objects):
        n_gt = len(gt_objects)
        self.total_gt += n_gt
        if not tracks or not gt_objects:
            fp = len(tracks)
            fn = n_gt
            self.total_fp += fp
            self.total_fn += fn
            self._frame_record(fp, fn, float("nan"))
            self._prev_match = {}
            return
        track_pos = np.array([t.pos for t in tracks])
        gt_pos    = np.array([g["pos_xy"] for g in gt_objects])
        matches, unmatched_t, unmatched_g = _hungarian_match(
            track_pos, gt_pos, EVAL_THRESHOLD)
        fp = len(unmatched_t)
        fn = len(unmatched_g)
        dist_sum  = 0.0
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
                self.total_idsw += 1
            new_match[trk_id] = gt_tok
        self.total_fp += fp
        self.total_fn += fn
        self._frame_record(fp, fn, dist_sum/len(matches) if matches else float("nan"))
        self._prev_match = new_match

    def _frame_record(self, fp, fn, motp):
        self.frame_fp.append(fp)
        self.frame_fn.append(fn)
        self.frame_motp.append(motp)
        denom = self.total_gt if self.total_gt > 0 else 1
        self.frame_mota.append(
            1.0 - (self.total_fp + self.total_fn + self.total_idsw) / denom)

    def summary(self):
        denom = self.total_gt if self.total_gt > 0 else 1
        mota  = 1.0 - (self.total_fp + self.total_fn + self.total_idsw) / denom
        motp  = self.total_dist / self.total_match if self.total_match > 0 else float("nan")
        return {"MOTA": float(mota), "MOTP": float(motp),
                "GT": self.total_gt, "FP": self.total_fp, "FN": self.total_fn,
                "IDSW": self.total_idsw, "Matches": self.total_match}


# ===========================================================================
# CV-EKF track (Phase 18 baseline, linear constant-velocity)
# ===========================================================================

class CvEkfTrack:
    _next_id = 0

    def __init__(self, pos_xy, vel_xy):
        self.track_id   = CvEkfTrack._next_id; CvEkfTrack._next_id += 1
        self.x          = np.array([pos_xy[0], pos_xy[1], vel_xy[0], vel_xy[1]])
        self.P          = _P_CV_BIRTH.copy()
        self.miss_count = 0

    @property
    def pos(self):
        return self.x[:2].copy()

    @property
    def heading(self):
        """Heading derived from velocity (not a direct state)."""
        return float(math.atan2(self.x[3], self.x[2]))

    def predict(self, dt: float):
        F = np.eye(4); F[0, 2] = dt; F[1, 3] = dt
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + _Q_CV

    def update(self, z: np.ndarray):
        S = _H_CV @ self.P @ _H_CV.T + _R_CV
        K = self.P @ _H_CV.T @ np.linalg.inv(S)
        self.x += K @ (z - _H_CV @ self.x)
        self.P  = (np.eye(4) - K @ _H_CV) @ self.P
        self.P  = 0.5 * (self.P + self.P.T)
        self.miss_count = 0


# ===========================================================================
# CTRV-UKF track (Phase 25 new)
# ===========================================================================

def _ctrv_step(x: np.ndarray, dt: float) -> np.ndarray:
    """Deterministic CTRV state transition."""
    px, py, v, psi, omega = x
    if abs(omega) > 1e-5:
        sin_d = math.sin(psi + omega * dt) - math.sin(psi)
        cos_d = math.cos(psi + omega * dt) - math.cos(psi)
        px_n = px + v / omega * sin_d
        py_n = py - v / omega * cos_d   # note: -v/omega*(cos_new - cos_old)
    else:
        px_n = px + v * math.cos(psi) * dt
        py_n = py + v * math.sin(psi) * dt
    return np.array([px_n, py_n, v, psi + omega * dt, omega])


class CtrvUkfTrack:
    """
    CTRV + UKF track.  State: [px, py, v, psi, omega].

    UKF prediction propagates 2n+1 sigma points through _ctrv_step (nonlinear),
    recovering predicted mean/covariance without Jacobians.
    Measurement update is linear (z = [px, py]) so it reduces to standard KF.
    """
    _next_id = 0

    def __init__(self, pos_xy: np.ndarray, vel_xy: np.ndarray):
        self.track_id   = CtrvUkfTrack._next_id; CtrvUkfTrack._next_id += 1
        v   = float(np.linalg.norm(vel_xy))
        psi = float(math.atan2(float(vel_xy[1]), float(vel_xy[0])))
        self.x = np.array([float(pos_xy[0]), float(pos_xy[1]), max(v, 0.1), psi, 0.0])
        self.P = _P_CTRV_BIRTH.copy()
        self.miss_count = 0

        # Pre-compute UKF weights
        n           = N_STATE
        lam         = UKF_ALPHA**2 * (n + UKF_KAPPA) - n
        self._gamma = math.sqrt(n + lam)
        self._Wm    = np.full(2 * n + 1, 0.5 / (n + lam))
        self._Wc    = np.full(2 * n + 1, 0.5 / (n + lam))
        self._Wm[0] = lam / (n + lam)
        self._Wc[0] = lam / (n + lam) + (1 - UKF_ALPHA**2 + UKF_BETA)

    @property
    def pos(self) -> np.ndarray:
        return self.x[:2].copy()

    @property
    def heading(self) -> float:
        return float(self.x[3])

    def predict(self, dt: float):
        n = N_STATE
        # Regularize covariance
        P = 0.5 * (self.P + self.P.T) + 1e-6 * np.eye(n)
        try:
            S = np.linalg.cholesky(P)
        except np.linalg.LinAlgError:
            S = np.eye(n) * 0.1

        # Sigma points
        X = np.zeros((n, 2 * n + 1))
        X[:, 0] = self.x
        for i in range(n):
            X[:, i + 1]     = self.x + self._gamma * S[:, i]
            X[:, n + i + 1] = self.x - self._gamma * S[:, i]

        # Propagate
        Xp = np.column_stack([_ctrv_step(X[:, i], dt) for i in range(2 * n + 1)])

        # Predicted mean
        xp = Xp @ self._Wm
        xp[3] = _normalize_angle(xp[3])

        # Predicted covariance (additive noise)
        Pp = _Q_CTRV.copy()
        for i in range(2 * n + 1):
            d = Xp[:, i] - xp
            d[3] = _normalize_angle(d[3])
            Pp += self._Wc[i] * np.outer(d, d)

        self.x = xp
        self.P = 0.5 * (Pp + Pp.T)

    def update(self, z: np.ndarray):
        """Linear measurement update: z = [px, py]."""
        H    = np.zeros((2, N_STATE)); H[0, 0] = 1.0; H[1, 1] = 1.0
        z_pr = H @ self.x
        S    = H @ self.P @ H.T + _R_MEAS
        K    = self.P @ H.T @ np.linalg.inv(S)
        self.x    += K @ (z - z_pr)
        self.x[3]  = _normalize_angle(self.x[3])
        self.P     = (np.eye(N_STATE) - K @ H) @ self.P
        self.P     = 0.5 * (self.P + self.P.T)
        self.miss_count = 0


# ===========================================================================
# Hungarian trackers (shared association logic)
# ===========================================================================

class _BirthCandidate:
    """Tentative cluster seen but not yet confirmed (BIRTH_MIN frames)."""
    def __init__(self, pos, vel):
        self.pos = pos.copy()
        self.vel = vel.copy()
        self.age = 1   # frames seen so far


def _update_birth_buf(candidates, unmatched_clusters, gate=3.0):
    """
    Match unmatched clusters to existing candidates (by proximity).
    Returns (survived_candidates, clusters_ready_to_birth).
    Candidates that age >= BIRTH_MIN are promoted; unmatched candidates die.
    New unmatched clusters become age=1 candidates.
    """
    ready    = []
    survived = []
    if candidates and unmatched_clusters:
        cp = np.array([c.pos for c in candidates])
        dp = np.array([cl["pos_xy"] for cl in unmatched_clusters])
        cost = np.linalg.norm(cp[:, None, :] - dp[None, :, :], axis=2)
        ri, ci_arr = linear_sum_assignment(cost)
        matched_c = set(); matched_d = set()
        for r, c in zip(ri, ci_arr):
            if cost[r, c] <= gate:
                matched_c.add(r); matched_d.add(c)
                cand = candidates[r]
                cand.pos = unmatched_clusters[c]["pos_xy"].copy()
                cand.vel = unmatched_clusters[c]["vel_xy"].copy()
                cand.age += 1
                if cand.age >= BIRTH_MIN:
                    ready.append(cand)
                else:
                    survived.append(cand)
        # Unmatched candidates die (stale)
        # New unmatched detections -> new candidates
        for i, cl in enumerate(unmatched_clusters):
            if i not in matched_d:
                survived.append(_BirthCandidate(cl["pos_xy"], cl["vel_xy"]))
    else:
        # No existing candidates -> all unmatched clusters become age-1 candidates
        for cl in unmatched_clusters:
            survived.append(_BirthCandidate(cl["pos_xy"], cl["vel_xy"]))
        # Existing candidates with no new clusters die
    return survived, ready


class HungarianCvTracker:
    def __init__(self):
        self.tracks     = []
        self._candidates = []

    def step(self, dt: float, clusters: list) -> list:
        # 1. Predict
        for t in self.tracks:
            t.predict(dt)
        # 2. Match tracks to clusters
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
        # 3. Birth buffer
        self._candidates, ready = _update_birth_buf(self._candidates, unmatched_cls)
        for cand in ready:
            self.tracks.append(CvEkfTrack(cand.pos, cand.vel))
        # 4. Prune dead tracks
        self.tracks = [t for t in self.tracks if t.miss_count <= MAX_MISS]
        return list(self.tracks)


class HungarianCtrvTracker:
    def __init__(self):
        self.tracks     = []
        self._candidates = []

    def step(self, dt: float, clusters: list) -> list:
        # 1. Predict
        for t in self.tracks:
            t.predict(dt)
        # 2. Match tracks to clusters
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
        # 3. Birth buffer
        self._candidates, ready = _update_birth_buf(self._candidates, unmatched_cls)
        for cand in ready:
            self.tracks.append(CtrvUkfTrack(cand.pos, cand.vel))
        # 4. Prune dead tracks
        self.tracks = [t for t in self.tracks if t.miss_count <= MAX_MISS]
        return list(self.tracks)


# ===========================================================================
# nuScenes data loading
# ===========================================================================

def load_radar_world(nusc, sample_token, channel="RADAR_FRONT"):
    from nuscenes.utils.data_classes import RadarPointCloud
    sample = nusc.get("sample", sample_token)
    sd     = nusc.get("sample_data", sample["data"][channel])
    ep     = nusc.get("ego_pose",          sd["ego_pose_token"])
    cs     = nusc.get("calibrated_sensor", sd["calibrated_sensor_token"])
    pts    = RadarPointCloud.from_file(os.path.join(nusc.dataroot, sd["filename"])).points
    vel    = np.stack([pts[8], pts[9], np.zeros(pts.shape[1])], axis=0)
    R_s2e  = quat_to_rot(cs["rotation"]); t_s2e = np.array(cs["translation"], dtype=np.float64)
    R_e2w  = quat_to_rot(ep["rotation"]); t_e2w = np.array(ep["translation"], dtype=np.float64)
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
        heading = float(math.atan2(float(vel_xy[1]), float(vel_xy[0])))
        objects.append({"instance_token": ann["instance_token"],
                        "pos_xy": cw[:2], "vel_xy": vel_xy,
                        "heading": heading, "category": cat})
    return objects


# ===========================================================================
# Synthetic scene -- curved trajectories
# ===========================================================================

def _ctrv_pos_at(x0, y0, v, psi0, omega, t):
    """
    Compute exact CTRV world position at time t (for GT generation).
    Returns (x, y, psi).
    """
    if abs(omega) > 1e-5:
        x = x0 + v/omega * (math.sin(psi0 + omega*t) - math.sin(psi0))
        y = y0 - v/omega * (math.cos(psi0 + omega*t) - math.cos(psi0))
    else:
        x = x0 + v * math.cos(psi0) * t
        y = y0 + v * math.sin(psi0) * t
    return x, y, psi0 + omega * t


def make_curved_scene(n_frames: int = 40, dt: float = 0.25,
                      rng: np.random.Generator = None) -> list:
    """
    4 targets designed to expose CV vs CTRV differences.
    arc_car    : gentle circular arc  (omega=+0.08 rad/s, turns ~46 deg total)
    s_curve    : omega=+0.06 first half, -0.06 second half  (lane change S-curve)
    straight   : straight motion (omega=0, control -- both models match)
    turning_ped: slow pedestrian gradually turning (omega=+0.10 rad/s)
    """
    if rng is None:
        rng = np.random.default_rng(42)

    # (id, x0, y0, v, psi0_deg, omega, category)
    TARGETS_BASE = [
        ("arc_car",    -10., 2.,  5.,  90.,  0.08, "vehicle.car"),
        ("straight",   -20., -8., 7.,  10.,  0.0,  "vehicle.car"),
        ("turning_ped", 6.,  12., 1.4, 200., 0.10, "human.pedestrian.adult"),
    ]

    ego_pos = np.array([0., 0.])
    frames  = []
    for fi in range(n_frames):
        t = fi * dt
        gt_objects = []
        all_pts, all_vel = [], []

        for tid, x0, y0, v, psi0_deg, omega, cat in TARGETS_BASE:
            psi0 = math.radians(psi0_deg)
            gx, gy, gpsi = _ctrv_pos_at(x0, y0, v, psi0, omega, t)
            if math.hypot(gx, gy) > MAX_RANGE:
                continue
            gvx = v * math.cos(gpsi)
            gvy = v * math.sin(gpsi)
            gt_objects.append({
                "instance_token": tid,
                "pos_xy":  np.array([gx, gy]),
                "vel_xy":  np.array([gvx, gvy]),
                "heading": gpsi,
                "category": cat,
            })
            for _ in range(int(rng.integers(3, 6))):
                all_pts.append([gx + rng.normal(0, SIGMA_XY),
                                 gy + rng.normal(0, SIGMA_XY), 0.5])
                all_vel.append([gvx + rng.normal(0, SIGMA_V),
                                 gvy + rng.normal(0, SIGMA_V), 0.])

        # S-curve: omega switches at mid-sequence
        x0_s, y0_s, psi0_s = 8., -15., math.radians(80.)
        v_s = 5.0
        half = n_frames // 2
        if fi < half:
            omega_s = 0.06
        else:
            # Continue from exact position at half-time, then turn other way
            t_half = half * dt
            gx_h, gy_h, gpsi_h = _ctrv_pos_at(x0_s, y0_s, v_s, psi0_s, 0.06, t_half)
            gx, gy, gpsi = _ctrv_pos_at(gx_h, gy_h, v_s, gpsi_h, -0.06, t - t_half)
            omega_s = -0.06
            gvx = v_s * math.cos(gpsi); gvy = v_s * math.sin(gpsi)
            if math.hypot(gx, gy) <= MAX_RANGE:
                gt_objects.append({
                    "instance_token": "s_curve",
                    "pos_xy":  np.array([gx, gy]),
                    "vel_xy":  np.array([gvx, gvy]),
                    "heading": gpsi,
                    "category": "vehicle.car",
                })
                for _ in range(int(rng.integers(3, 6))):
                    all_pts.append([gx + rng.normal(0, SIGMA_XY),
                                     gy + rng.normal(0, SIGMA_XY), 0.5])
                    all_vel.append([gvx + rng.normal(0, SIGMA_V),
                                     gvy + rng.normal(0, SIGMA_V), 0.])
            omega_s = -0.06

        if fi < half:
            gx, gy, gpsi = _ctrv_pos_at(x0_s, y0_s, v_s, psi0_s, omega_s, t)
            if math.hypot(gx, gy) <= MAX_RANGE:
                gvx = v_s * math.cos(gpsi); gvy = v_s * math.sin(gpsi)
                gt_objects.append({
                    "instance_token": "s_curve",
                    "pos_xy":  np.array([gx, gy]),
                    "vel_xy":  np.array([gvx, gvy]),
                    "heading": gpsi,
                    "category": "vehicle.car",
                })
                for _ in range(int(rng.integers(3, 6))):
                    all_pts.append([gx + rng.normal(0, SIGMA_XY),
                                     gy + rng.normal(0, SIGMA_XY), 0.5])
                    all_vel.append([gvx + rng.normal(0, SIGMA_V),
                                     gvy + rng.normal(0, SIGMA_V), 0.])

        # Clutter
        for _ in range(int(rng.integers(1, 4))):
            cx, cy = rng.uniform(-25., 25., 2)
            if math.hypot(cx, cy) < MAX_RANGE:
                all_pts.append([cx, cy, 0.5]); all_vel.append([0., 0., 0.])

        def _s(lst):
            return np.array(lst, dtype=np.float64).T if lst else np.zeros((3, 0))

        frames.append({
            "t":          t,
            "dt":         dt,
            "gt_objects": gt_objects,
            "xyz_w_all":  _s(all_pts),
            "vel_w_all":  _s(all_vel),
            "ego_pos_w":  ego_pos.copy(),
        })
    return frames


# ===========================================================================
# Run functions
# ===========================================================================

def run_cv_ekf(frames, xyz_key="xyz_w_all", vel_key="vel_w_all"):
    CvEkfTrack._next_id = 0
    tracker   = HungarianCvTracker()
    evaluator = MOTEvaluator()
    history   = []
    prev_t    = None
    for frame in frames:
        dt       = frame.get("dt") or (frame["t"] - prev_t if prev_t else 0.5)
        prev_t   = frame["t"]
        clusters = cluster_radar_points(frame[xyz_key], frame[vel_key])
        tracks   = tracker.step(dt, clusters)
        evaluator.update(tracks, frame["gt_objects"])
        history.append({
            "t":          frame["t"],
            "tracks":     [(t.track_id, t.pos.copy(), t.heading) for t in tracks],
            "gt_objects": [(g["instance_token"], g["pos_xy"].copy(),
                            g.get("heading", 0.)) for g in frame["gt_objects"]],
            "ego_pos":    frame["ego_pos_w"].copy(),
        })
    return {"history": history, "evaluator": evaluator}


def run_ctrv_ukf(frames, xyz_key="xyz_w_all", vel_key="vel_w_all"):
    CtrvUkfTrack._next_id = 0
    tracker   = HungarianCtrvTracker()
    evaluator = MOTEvaluator()
    history   = []
    prev_t    = None
    for frame in frames:
        dt       = frame.get("dt") or (frame["t"] - prev_t if prev_t else 0.5)
        prev_t   = frame["t"]
        clusters = cluster_radar_points(frame[xyz_key], frame[vel_key])
        tracks   = tracker.step(dt, clusters)
        evaluator.update(tracks, frame["gt_objects"])
        history.append({
            "t":          frame["t"],
            "tracks":     [(t.track_id, t.pos.copy(), t.heading) for t in tracks],
            "gt_objects": [(g["instance_token"], g["pos_xy"].copy(),
                            g.get("heading", 0.)) for g in frame["gt_objects"]],
            "ego_pos":    frame["ego_pos_w"].copy(),
        })
    return {"history": history, "evaluator": evaluator}


# ===========================================================================
# Visualization
# ===========================================================================

def save_bev_plot(cv_results, ctrv_results, frames, path):
    if not _MPL:
        return
    sc = cv_results["evaluator"].summary()
    su = ctrv_results["evaluator"].summary()
    t_arr = [f["t"] for f in frames]
    cmap  = plt.get_cmap("tab10")

    fig, axes = plt.subplots(1, 2, figsize=(16, 8))
    for ax, res, s, tag in [
        (axes[0], cv_results,   sc, "CV-EKF (Phase 18)"),
        (axes[1], ctrv_results, su, "CTRV-UKF (Phase 25)"),
    ]:
        # GT paths (curved -- important for visual comparison)
        gt_paths = {}
        for frame in res["history"]:
            for tok, pos, _ in frame["gt_objects"]:
                gt_paths.setdefault(tok, []).append(pos)
        for tok, pts in gt_paths.items():
            arr = np.array(pts)
            ax.plot(arr[:, 0], arr[:, 1], "k--", lw=1.0, alpha=0.5, zorder=2)
            ax.plot(arr[-1, 0], arr[-1, 1], "kx", ms=7, zorder=3)

        # Track paths
        trk_paths = {}
        for frame in res["history"]:
            for tid, pos, _ in frame["tracks"]:
                trk_paths.setdefault(tid, []).append(pos)
        for tid, pts in trk_paths.items():
            arr = np.array(pts)
            c   = cmap(tid % 10)
            ax.plot(arr[:, 0], arr[:, 1], "-", color=c, lw=1.6, alpha=0.85, zorder=4)
            ax.plot(arr[-1, 0], arr[-1, 1], "o", color=c, ms=5, zorder=5)

        ax.set_title(
            f"{tag}\nMOTA={s['MOTA']:.3f}  MOTP={s['MOTP']:.3f}m  "
            f"FP={s['FP']}  FN={s['FN']}  IDSW={s['IDSW']}",
            fontsize=9,
        )
        ax.set_xlabel("X [m]"); ax.set_ylabel("Y [m]")
        ax.grid(True, alpha=0.3); ax.set_aspect("equal", "box")

    delta_motp = su["MOTP"] - sc["MOTP"]
    plt.suptitle(
        f"Phase 25 -- CTRV-UKF vs CV-EKF (Bird's-Eye View)\n"
        f"MOTP: CV={sc['MOTP']:.3f}m  UKF={su['MOTP']:.3f}m  "
        f"delta={delta_motp:+.3f}m  (black dashed = GT arc paths)",
        fontsize=11,
    )
    plt.tight_layout()
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


def save_metrics_plot(cv_results, ctrv_results, frames, path):
    if not _MPL:
        return
    t_arr = [f["t"] for f in frames]
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

    ax = axes[0]
    cv_mota   = cv_results["evaluator"].frame_mota
    ctrv_mota = ctrv_results["evaluator"].frame_mota
    ax.plot(t_arr[:len(cv_mota)],   cv_mota,   "b--", lw=1.8,
            label=f"CV-EKF  MOTA (final={cv_mota[-1]:.3f})" if cv_mota else "CV")
    ax.plot(t_arr[:len(ctrv_mota)], ctrv_mota, "r-",  lw=1.8,
            label=f"CTRV-UKF MOTA (final={ctrv_mota[-1]:.3f})" if ctrv_mota else "CTRV")

    def _finite(lst):
        return [x for x in lst if not math.isnan(x)]

    for ev, col, tag in [(cv_results["evaluator"], "blue", "CV"),
                          (ctrv_results["evaluator"], "red", "CTRV")]:
        vals = _finite(ev.frame_motp)
        if vals:
            ax.axhline(sum(vals)/len(vals), color=col, lw=0.9, ls=":", alpha=0.6,
                       label=f"{tag} avg MOTP={sum(vals)/len(vals):.3f}m")

    ax.set_ylabel("MOTA / MOTP [m]")
    ax.set_title("Cumulative MOTA and avg MOTP: CV-EKF vs CTRV-UKF")
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

    ax  = axes[1]
    x   = np.arange(len(t_arr))
    w   = 0.35
    cv_fp   = cv_results["evaluator"].frame_fp[:len(t_arr)]
    cv_fn   = cv_results["evaluator"].frame_fn[:len(t_arr)]
    ctrv_fp = ctrv_results["evaluator"].frame_fp[:len(t_arr)]
    ctrv_fn = ctrv_results["evaluator"].frame_fn[:len(t_arr)]
    ax.bar(x - w/2, cv_fp,   w/2, color="blue",   alpha=0.5, label="CV FP")
    ax.bar(x - w/2, cv_fn,   w/2, bottom=cv_fp,   color="cyan",   alpha=0.5, label="CV FN")
    ax.bar(x + w/2, ctrv_fp, w/2, color="red",    alpha=0.5, label="CTRV FP")
    ax.bar(x + w/2, ctrv_fn, w/2, bottom=ctrv_fp, color="orange", alpha=0.5, label="CTRV FN")
    ax.set_xlabel("Frame index"); ax.set_ylabel("Count")
    ax.set_title("Per-frame FP / FN: CV-EKF vs CTRV-UKF")
    ax.legend(fontsize=7, ncol=2); ax.grid(True, alpha=0.3)

    plt.suptitle("Phase 25 -- CTRV-UKF vs CV-EKF Metrics", fontsize=12)
    plt.tight_layout()
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


def save_heading_plot(cv_results, ctrv_results, frames, path, synthetic=False):
    """
    Heading angle psi(t) per instance:
      GT heading  -- black solid (from CTRV simulation or from nuScenes vel_xy)
      CV-EKF      -- blue dashed  (atan2(vy, vx), indirect)
      CTRV-UKF    -- red solid    (psi state, direct)

    Unique to Phase 25: shows how UKF directly estimates heading while CV
    only approximates it from velocity components.
    """
    if not _MPL:
        return

    t_arr = [f["t"] for f in frames]

    # Collect GT headings per instance
    gt_head: dict = {}
    for fi, frame in enumerate(frames):
        for g in frame["gt_objects"]:
            tok  = g["instance_token"] if isinstance(g, dict) else g[0]
            head = g.get("heading", 0.) if isinstance(g, dict) else g[2]
            gt_head.setdefault(tok, []).append((fi, head))

    # Collect CV track headings per track_id
    cv_head: dict = {}
    for fi, frame in enumerate(cv_results["history"]):
        for tid, pos, head in frame["tracks"]:
            cv_head.setdefault(tid, []).append((fi, head))

    # Collect CTRV track headings per track_id
    ctrv_head: dict = {}
    for fi, frame in enumerate(ctrv_results["history"]):
        for tid, pos, head in frame["tracks"]:
            ctrv_head.setdefault(tid, []).append((fi, head))

    # Only plot long-lived instances/tracks (at least half the sequence)
    min_len = len(frames) // 3
    long_gt = {k: v for k, v in gt_head.items() if len(v) >= min_len}

    if not long_gt:
        return

    n_sub = len(long_gt)
    fig, axes = plt.subplots(n_sub, 1, figsize=(12, 3 * n_sub), sharex=True, squeeze=False)
    cmap = plt.get_cmap("tab10")

    for idx, (tok, gt_vals) in enumerate(sorted(long_gt.items())):
        ax  = axes[idx, 0]
        fi_gt  = [v[0] for v in gt_vals]
        head_gt = [v[1] for v in gt_vals]
        t_gt = [t_arr[fi] if fi < len(t_arr) else fi*0.25 for fi in fi_gt]
        ax.plot(t_gt, np.degrees(head_gt), "k-", lw=2.0,
                label=f"GT heading [{tok}]", alpha=0.9)

        # Best-matching CV track (by overlap)
        best_cv, best_overlap = None, 0
        for tid, vals in cv_head.items():
            overlap = len(set(v[0] for v in vals) & set(fi_gt))
            if overlap > best_overlap:
                best_overlap, best_cv = overlap, (tid, vals)

        if best_cv is not None:
            tid, vals = best_cv
            fi_c = [v[0] for v in vals]; h_c = [v[1] for v in vals]
            t_c  = [t_arr[fi] if fi < len(t_arr) else fi*0.25 for fi in fi_c]
            ax.plot(t_c, np.degrees(h_c), "b--", lw=1.5,
                    label=f"CV-EKF [id={tid}] (derived atan2)", alpha=0.85)

        # Best-matching CTRV track
        best_ct, best_ov = None, 0
        for tid, vals in ctrv_head.items():
            overlap = len(set(v[0] for v in vals) & set(fi_gt))
            if overlap > best_ov:
                best_ov, best_ct = overlap, (tid, vals)

        if best_ct is not None:
            tid, vals = best_ct
            fi_u = [v[0] for v in vals]; h_u = [v[1] for v in vals]
            t_u  = [t_arr[fi] if fi < len(t_arr) else fi*0.25 for fi in fi_u]
            ax.plot(t_u, np.degrees(h_u), "r-", lw=1.5,
                    label=f"CTRV-UKF [id={tid}] (psi state)", alpha=0.85)

        ax.set_ylabel("Heading [deg]")
        ax.set_title(f"Heading: {tok}")
        ax.legend(fontsize=7, loc="upper right"); ax.grid(True, alpha=0.3)

    axes[-1, 0].set_xlabel("Time [s]")
    plt.suptitle(
        "Phase 25 -- Heading Estimation: GT vs CV-EKF (indirect) vs CTRV-UKF (direct)\n"
        "CTRV-UKF psi state tracks curvilinear heading; CV atan2(vy,vx) lags during turns",
        fontsize=11,
    )
    plt.tight_layout()
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


# ===========================================================================
# Main
# ===========================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Phase 25 -- CTRV-UKF vs CV-EKF Tracker"
    )
    parser.add_argument("--dataroot",  default=None)
    parser.add_argument("--version",   default="v1.0-mini",
                        choices=["v1.0-mini", "v1.0-trainval"])
    parser.add_argument("--scene",     type=int, default=0)
    parser.add_argument("--synthetic", action="store_true",
                        help="Use synthetic curved-trajectory scene (no dataset required)")
    args = parser.parse_args()

    if args.synthetic or args.dataroot is None:
        print("Running Phase 25 -- SYNTHETIC curved-trajectory scenario")
        rng    = np.random.default_rng(42)
        frames = make_curved_scene(n_frames=40, dt=0.25, rng=rng)
        synthetic = True
    else:
        print(f"Running Phase 25 -- nuScenes {args.version} scene {args.scene}")
        try:
            from nuscenes.nuscenes import NuScenes
            nusc = NuScenes(version=args.version, dataroot=args.dataroot, verbose=False)
        except ImportError:
            print("ERROR: pip install nuscenes-devkit")
            sys.exit(1)
        scene        = nusc.scene[args.scene]
        sample_token = scene["first_sample_token"]
        frames       = []
        prev_t       = None
        while sample_token:
            sample = nusc.get("sample", sample_token)
            t      = sample["timestamp"] / 1e6
            dt     = (t - prev_t) if prev_t is not None else 0.5
            prev_t = t
            ego_pos_w = get_ego_pose_world(nusc, sample_token)
            radar     = load_all_radars_world(nusc, sample_token)
            gt        = load_gt_world(nusc, sample_token, ego_pos_w)
            frames.append({
                "t": t, "dt": dt,
                "xyz_w_all": radar["xyz_w"], "vel_w_all": radar["vel_w"],
                "gt_objects": gt, "ego_pos_w": ego_pos_w,
            })
            sample_token = sample["next"] if sample["next"] else None
        synthetic = False

    print(f"  Loaded {len(frames)} frames.")

    print("\nRunning CV-EKF (baseline) ...")
    cv_results = run_cv_ekf(frames)

    print("Running CTRV-UKF ...")
    ctrv_results = run_ctrv_ukf(frames)

    sc = cv_results["evaluator"].summary()
    su = ctrv_results["evaluator"].summary()

    print("\n" + "=" * 60)
    print(f"{'Metric':<12} | {'CV-EKF':>10} | {'CTRV-UKF':>10} | {'Delta':>8}")
    print("-" * 60)
    for key in ("MOTA", "MOTP", "FP", "FN", "IDSW", "GT"):
        v1, v2 = sc[key], su[key]
        delta = v2 - v1
        if isinstance(v1, float):
            print(f"{key:<12} | {v1:>10.3f} | {v2:>10.3f} | {delta:>+8.3f}")
        else:
            print(f"{key:<12} | {v1:>10} | {v2:>10} | {delta:>+8}")
    print("=" * 60)

    out_dir  = os.path.dirname(__file__) if os.path.dirname(__file__) else "."
    bev_path = os.path.join(out_dir, "nuscenes_ctrv_bev.png")
    met_path = os.path.join(out_dir, "nuscenes_ctrv_metrics.png")
    hd_path  = os.path.join(out_dir, "nuscenes_ctrv_heading.png")

    print("\nSaving plots ...")
    save_bev_plot(cv_results, ctrv_results, frames, bev_path)
    save_metrics_plot(cv_results, ctrv_results, frames, met_path)
    save_heading_plot(cv_results, ctrv_results, frames, hd_path, synthetic=synthetic)
    print("Done.")


if __name__ == "__main__":
    main()
