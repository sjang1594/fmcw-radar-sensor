"""
Phase 22 -- GM-PHD Filter (Gaussian Mixture Probability Hypothesis Density)
===========================================================================
The GM-PHD filter (Vo & Ma 2006) is the canonical Random Finite Set approach
to multi-target tracking.  Unlike Hungarian or JPDA which maintain explicit
track-to-measurement associations, the PHD filter propagates the *first-order
moment* (intensity function) of the multi-target posterior density -- a
Gaussian mixture whose integral equals the expected number of targets.

No explicit data-association step is needed: the update rule accounts for
every measurement-component pair simultaneously through a single normaliser.
Cardinality (number of targets) is estimated automatically from the integral
of the PHD.

Algorithm summary (Vo & Ma 2006, linear-Gaussian special case):
  Predict : v_{k|k-1}(x) = P_S * sum_i N(x; F m_i, F P_i F^T + Q) * w_i
                           + gamma_k(x)          [birth intensity]
  Update  : v_{k|k}(x)  = (1-P_D)*v_{k|k-1}(x)
                           + sum_j [sum_i w_ij N(x; m_ij, P_ij)] / D_j
            D_j = kappa + P_D * sum_i w_i * N(z_j; H m_i, S_i)
  Prune   : discard components with w < T_PRUNE
  Merge   : fuse components within Mahalanobis distance U_MERGE
  Extract : states with w > T_EXTRACT are returned as point estimates

Birth model (adaptive / measurement-driven):
  After each update, measurements poorly explained by the current mixture
  (explained_frac < BIRTH_CLAIM_THRESH) are stored as "pending births".
  These seed new Gaussian components at the START of the next predict step.

Comparison: HungarianTracker (baseline)  vs  GM-PHD (new)
  Both use the same clustering, evaluation metrics, and synthetic scene.

Synthetic scene: same crossing scenario as Phase 21
  crossing_A / crossing_B meet at t~4s -- PHD handles the crossing without
  explicit association: both targets naturally deform the mixture, then
  separate with no special case logic.

Outputs:
    nuscenes_phd_bev.png        -- 2-panel BEV: Hungarian (left) | GM-PHD (right)
    nuscenes_phd_metrics.png    -- MOTA/MOTP + cardinality error vs time
    nuscenes_phd_components.png -- Expected N, extracted N, component count over time

Run:
    python standalone/nuscenes_gm_phd.py --synthetic
    python standalone/nuscenes_gm_phd.py --dataroot data/v1.0-mini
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
# Constants (shared with Phase 18-21)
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
# GM-PHD constants
# ---------------------------------------------------------------------------

P_SURVIVAL         = 0.99    # probability of target surviving one frame
P_DETECT           = 0.90    # probability of detection
CLUTTER_DENSITY    = 0.05    # [1/m^2] spatial Poisson clutter intensity
BIRTH_WEIGHT       = 0.25    # initial weight for measurement-driven birth components
BIRTH_SIGMA_XY     = 2.0     # [m]    birth position uncertainty
BIRTH_SIGMA_V      = 2.0     # [m/s]  birth velocity uncertainty
BIRTH_CLAIM_THRESH = 0.30    # fraction of D_j below which a measurement triggers birth
T_PRUNE            = 1e-3    # weight below which components are discarded
T_EXTRACT          = 0.50    # weight above which components are extracted as estimates
U_MERGE            = 4.0     # Mahalanobis threshold for merging components (state space)
GATE_MAHA          = 9.0     # chi^2 gate (2-DOF, 3-sigma) for PHD gating
MAX_COMPONENTS     = 150     # hard cap on mixture size after prune+merge

# Shared filter matrices
_H = np.array([[1., 0., 0., 0.],
               [0., 1., 0., 0.]])                        # [2, 4] position-only H
_R = np.diag([SIGMA_XY**2, SIGMA_XY**2])               # [2, 2] measurement noise
_Q = np.diag([0.25, 0.25, 1.0, 1.0])                   # [4, 4] process noise

# Birth component covariance (larger than track noise -- uncertain new target)
_P_BIRTH = np.diag([BIRTH_SIGMA_XY**2, BIRTH_SIGMA_XY**2,
                     BIRTH_SIGMA_V**2,  BIRTH_SIGMA_V**2])

# Initial track covariance (used in Hungarian baseline and PHD track manager)
_P0 = np.diag([SIGMA_XY**2 * 9., SIGMA_XY**2 * 9.,
               SIGMA_V**2  * 9., SIGMA_V**2  * 9.])


# ---------------------------------------------------------------------------
# SE3 helpers (same as Phase 18-21)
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
# Gaussian mixture component
# ---------------------------------------------------------------------------

class GmComp:
    """One Gaussian component in the PHD mixture: (weight w, mean m [4], cov P [4,4])."""
    __slots__ = ("w", "m", "P")

    def __init__(self, w: float, m: np.ndarray, P: np.ndarray):
        self.w = float(w)
        self.m = m.copy()
        self.P = P.copy()


# ---------------------------------------------------------------------------
# GM-PHD Filter
# ---------------------------------------------------------------------------

class GmPhdFilter:
    """
    Linear-Gaussian GM-PHD filter (Vo & Ma 2006).

    State  : x = [x, y, vx, vy]
    Measure: z = [x, y]   (H = [I2 | 02])

    Birth model: adaptive (measurement-driven).
      Measurements poorly explained by the current mixture are stored as
      pending_births and converted to Gaussian components in the next predict.
    """

    def __init__(self):
        self.components:    list[GmComp] = []
        self.pending_births: list[tuple]  = []   # (pos_xy [2], vel_xy [2])

    # ---- Prediction --------------------------------------------------------

    def predict(self, dt: float):
        """CV prediction of all components + birth component injection."""
        F = np.eye(4)
        F[0, 2] = dt
        F[1, 3] = dt

        for c in self.components:
            c.m  = F @ c.m
            c.P  = F @ c.P @ F.T + _Q
            c.w *= P_SURVIVAL

        # Birth components from previous frame's unclaimed measurements
        for pos_xy, vel_xy in self.pending_births:
            m_b = np.array([pos_xy[0], pos_xy[1], vel_xy[0], vel_xy[1]])
            self.components.append(GmComp(BIRTH_WEIGHT, m_b, _P_BIRTH))

        self.pending_births = []

    # ---- Update ------------------------------------------------------------

    def update(self, clusters: list):
        """
        GM-PHD measurement update.

        For each prior component (w_k, m_k, P_k):
          missed-detection component: w_k *= (1 - P_D)

        For each cluster z_j and each prior component k (within gate):
          S_k     = H P_k H^T + R
          K_k     = P_k H^T S_k^{-1}
          m_{jk}  = m_k + K_k (z_j - H m_k)
          P_{jk}  = (I - K_k H) P_k
          w_{jk}  = P_D * w_k * N(z_j; H m_k, S_k)  (before normalisation)
          D_j     = kappa + sum_k w_{jk}
          updated weight = w_{jk} / D_j

        Adaptive birth: measurements with low explained fraction
          (w_sum_j / D_j < BIRTH_CLAIM_THRESH) are stored as pending births.
        """
        K = len(self.components)
        J = len(clusters)

        if K == 0 and J == 0:
            return

        # Pre-compute predicted measurement and update matrices per component
        # (stored as: z_pred, S, S_inv, K_gain, P_upd, log_det_S)
        comp_cache = []
        for c in self.components:
            z_pred = _H @ c.m
            S      = _H @ c.P @ _H.T + _R
            det_S  = float(np.linalg.det(S))
            if det_S <= 1e-12:
                comp_cache.append(None)
                continue
            S_inv  = np.linalg.inv(S)
            K_gain = c.P @ _H.T @ S_inv
            P_upd  = (np.eye(4) - K_gain @ _H) @ c.P
            P_upd  = 0.5 * (P_upd + P_upd.T)
            norm   = 2.0 * math.pi * math.sqrt(det_S)   # normaliser for N(z; z_pred, S)
            comp_cache.append((z_pred, S_inv, K_gain, P_upd, norm))

        new_components: list[GmComp] = []

        # Missed-detection components
        for c in self.components:
            w_miss = (1.0 - P_DETECT) * c.w
            new_components.append(GmComp(w_miss, c.m, c.P))

        new_pending: list[tuple] = []

        # Update components for each measurement
        for j, cl in enumerate(clusters):
            z       = cl["pos_xy"]
            w_jk_raw = np.zeros(K)    # un-normalised per-component weights

            for k, c in enumerate(self.components):
                cache = comp_cache[k]
                if cache is None:
                    continue
                z_pred, S_inv, _, _, norm = cache
                dz   = z - z_pred
                mah2 = float(dz @ S_inv @ dz)
                if mah2 >= GATE_MAHA:
                    continue   # outside gate
                w_jk_raw[k] = P_DETECT * c.w * math.exp(-0.5 * mah2) / norm

            w_sum_j = float(w_jk_raw.sum())
            D_j     = CLUTTER_DENSITY + w_sum_j

            # Create updated Gaussian components for this measurement
            for k, c in enumerate(self.components):
                raw = w_jk_raw[k]
                if raw < 1e-12:
                    continue
                cache   = comp_cache[k]
                if cache is None:
                    continue
                _, _, K_gain, P_upd, _ = cache
                dz  = z - _H @ c.m
                m_u = c.m + K_gain @ dz
                w_u = raw / D_j
                new_components.append(GmComp(w_u, m_u, P_upd))

            # Adaptive birth: if measurement poorly claimed, queue for next predict
            explained_frac = w_sum_j / D_j   # approx P(z_j from target)
            if explained_frac < BIRTH_CLAIM_THRESH:
                new_pending.append((z.copy(), cl["vel_xy"].copy()))

        self.components    = new_components
        self.pending_births = new_pending

    # ---- Prune and Merge ---------------------------------------------------

    def prune_and_merge(self):
        """
        Standard GM-PHD pruning and merging (Vo & Ma 2006, Algorithm 2).

        1. Prune components with w < T_PRUNE.
        2. Iteratively: pick highest-weight component, merge all components
           within Mahalanobis distance U_MERGE (state-space) into it.
        3. Cap at MAX_COMPONENTS (keep by descending weight).
        """
        # 1. Prune
        surviving = [c for c in self.components if c.w >= T_PRUNE]
        if not surviving:
            self.components = []
            return

        # 2. Merge (Vo & Ma 2006 Algorithm 2)
        remaining = sorted(surviving, key=lambda c: -c.w)  # high-w first
        merged    = []
        used      = [False] * len(remaining)

        for i, ci in enumerate(remaining):
            if used[i]:
                continue

            # Find all components within Mahalanobis distance U_MERGE of ci
            try:
                P_inv = np.linalg.inv(ci.P)
            except np.linalg.LinAlgError:
                merged.append(GmComp(ci.w, ci.m, ci.P))
                used[i] = True
                continue

            to_merge = [i]
            for j in range(i + 1, len(remaining)):
                if used[j]:
                    continue
                dm   = remaining[j].m - ci.m
                mah2 = float(dm @ P_inv @ dm)
                if mah2 <= U_MERGE ** 2:
                    to_merge.append(j)

            # Merge: weighted mean and Joseph-form covariance
            w_tot = sum(remaining[k].w for k in to_merge)
            m_new = sum(remaining[k].w * remaining[k].m for k in to_merge) / w_tot
            P_new = sum(
                remaining[k].w * (remaining[k].P +
                                  np.outer(remaining[k].m - m_new,
                                           remaining[k].m - m_new))
                for k in to_merge
            ) / w_tot
            P_new = 0.5 * (P_new + P_new.T)

            merged.append(GmComp(w_tot, m_new, P_new))
            for k in to_merge:
                used[k] = True

        # 3. Cap
        merged.sort(key=lambda c: -c.w)
        self.components = merged[:MAX_COMPONENTS]

    # ---- State extraction --------------------------------------------------

    def extract(self) -> list:
        """Return components with w >= T_EXTRACT (point estimates of targets)."""
        return [c for c in self.components if c.w >= T_EXTRACT]

    # ---- Diagnostics -------------------------------------------------------

    @property
    def expected_n(self) -> float:
        """Expected number of targets = integral of PHD = sum of weights."""
        return sum(c.w for c in self.components)

    @property
    def n_components(self) -> int:
        return len(self.components)


# ---------------------------------------------------------------------------
# Track objects with persistent IDs (needed for MOTA evaluation)
# ---------------------------------------------------------------------------

class PhdTrack:
    """Extracted PHD state with a persistent ID for MOT evaluation."""
    _next_id = 0

    def __init__(self, x0: np.ndarray):
        self.track_id   = PhdTrack._next_id
        PhdTrack._next_id += 1
        self.x          = x0.copy()
        self.miss_count = 0

    @property
    def pos(self) -> np.ndarray:
        return self.x[:2].copy()


class PhdTrackManager:
    """
    Wraps GmPhdFilter and maintains persistent track IDs via greedy
    nearest-neighbour matching of extracted PHD states across frames.
    """

    def __init__(self):
        self.phd    = GmPhdFilter()
        self.tracks: list[PhdTrack] = []

    def step(self, dt: float, clusters: list) -> tuple:
        """
        Run one PHD filter step.

        Returns:
          (active_tracks, expected_n, n_components)
        """
        # 1. PHD filter cycle
        self.phd.predict(dt)
        self.phd.update(clusters)
        self.phd.prune_and_merge()

        exp_n    = self.phd.expected_n
        n_comp   = self.phd.n_components
        extracted = self.phd.extract()   # list[GmComp]

        if not extracted:
            for t in self.tracks:
                t.miss_count += 1
            self.tracks = [t for t in self.tracks if t.miss_count <= MAX_MISS]
            return self.tracks, exp_n, n_comp

        ext_pos = np.array([c.m[:2] for c in extracted])   # [E, 2]

        # 2. Greedy NN matching of extracted states to existing tracks
        if self.tracks:
            trk_pos = np.array([t.pos for t in self.tracks])   # [T, 2]
            dist    = np.linalg.norm(
                trk_pos[:, None, :] - ext_pos[None, :, :], axis=2
            )   # [T, E]

            # Sort all pairs by distance and assign greedily
            matched_t: set[int] = set()
            matched_e: set[int] = set()
            pairs = sorted(
                [(dist[ti, ei], ti, ei)
                 for ti in range(len(self.tracks))
                 for ei in range(len(extracted))],
                key=lambda x: x[0],
            )
            for d, ti, ei in pairs:
                if ti in matched_t or ei in matched_e:
                    continue
                if d <= EVAL_THRESHOLD * 2.0:   # generous gate for ID persistence
                    self.tracks[ti].x          = extracted[ei].m.copy()
                    self.tracks[ti].miss_count = 0
                    matched_t.add(ti)
                    matched_e.add(ei)

            for ti, t in enumerate(self.tracks):
                if ti not in matched_t:
                    t.miss_count += 1

            for ei, comp in enumerate(extracted):
                if ei not in matched_e:
                    self.tracks.append(PhdTrack(comp.m.copy()))
        else:
            for comp in extracted:
                self.tracks.append(PhdTrack(comp.m.copy()))

        # 3. Kill stale tracks
        self.tracks = [t for t in self.tracks if t.miss_count <= MAX_MISS]
        return self.tracks, exp_n, n_comp


# ---------------------------------------------------------------------------
# Hungarian baseline (EKFTrack + HungarianTracker, same as Phase 21)
# ---------------------------------------------------------------------------

class EKFTrack:
    """Position-only EKF track: z=[x,y], H=[I2|02]."""
    _next_id = 0

    def __init__(self, x0: np.ndarray):
        self.track_id   = EKFTrack._next_id
        EKFTrack._next_id += 1
        self.x          = x0.copy()
        self.P          = _P0.copy()
        self._S         = _H @ self.P @ _H.T + _R
        self.miss_count = 0
        self.age        = 0

    def predict(self, dt: float):
        F = np.eye(4); F[0, 2] = dt; F[1, 3] = dt
        self.x  = F @ self.x
        self.P  = F @ self.P @ F.T + _Q
        self._S = _H @ self.P @ _H.T + _R
        self.age += 1

    def update(self, meas_xy: np.ndarray):
        K        = self.P @ _H.T @ np.linalg.inv(self._S)
        self.x   = self.x + K @ (meas_xy - _H @ self.x)
        self.P   = 0.5 * ((np.eye(4) - K @ _H) @ self.P)
        self.P  += 0.5 * self.P.T
        self.miss_count = 0

    @property
    def pos(self) -> np.ndarray:
        return self.x[:2].copy()


class HungarianTracker:
    def __init__(self, birth_min: int = 2):
        self.tracks    = []
        self.birth_min = birth_min

    def step(self, dt: float, clusters: list) -> list:
        for t in self.tracks:
            t.predict(dt)

        if clusters:
            det_pos = np.array([c["pos_xy"] for c in clusters])
            if self.tracks:
                track_pos = np.array([t.pos for t in self.tracks])
                matches, unmatched_t, unmatched_d = _hungarian_match(
                    track_pos, det_pos, GATE_DIST
                )
            else:
                matches, unmatched_t, unmatched_d = [], [], list(range(len(clusters)))

            for ti, di in matches:
                self.tracks[ti].update(clusters[di]["pos_xy"])
            for ti in unmatched_t:
                self.tracks[ti].miss_count += 1
            for di in unmatched_d:
                c = clusters[di]
                if c["count"] >= self.birth_min:
                    x0 = np.array([c["pos_xy"][0], c["pos_xy"][1],
                                   c["vel_xy"][0], c["vel_xy"][1]])
                    self.tracks.append(EKFTrack(x0))
        else:
            for t in self.tracks:
                t.miss_count += 1

        self.tracks = [t for t in self.tracks if t.miss_count <= MAX_MISS]
        return self.tracks


# ---------------------------------------------------------------------------
# Data association helpers (same as Phase 18-21)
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


def _hungarian_match(track_positions, det_positions, gate):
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
# MOTEvaluator (same as Phase 18-21)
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
        self.frame_idsw  = []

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
        matches, unmatched_t, unmatched_g = _hungarian_match(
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
        self.frame_mota.append(1.0 - (self.total_fp + self.total_fn + self.total_idsw) / denom)
        self.frame_motp.append(motp)

    def summary(self) -> dict:
        denom = self.total_gt if self.total_gt > 0 else 1
        mota  = 1.0 - (self.total_fp + self.total_fn + self.total_idsw) / denom
        motp  = self.total_dist / self.total_match if self.total_match > 0 else float("nan")
        return {"MOTA": float(mota), "MOTP": float(motp),
                "GT": self.total_gt, "FP": self.total_fp, "FN": self.total_fn,
                "IDSW": self.total_idsw, "Matches": self.total_match}


# ---------------------------------------------------------------------------
# nuScenes data loading (same as Phase 18-21)
# ---------------------------------------------------------------------------

def get_ego_pose_world(nusc, sample_token):
    sample = nusc.get("sample", sample_token)
    sd     = nusc.get("sample_data", sample["data"]["CAM_FRONT"])
    ep     = nusc.get("ego_pose", sd["ego_pose_token"])
    return quat_to_rot(ep["rotation"]), np.array(ep["translation"], dtype=np.float64)


def load_radar_world(nusc, sample_token, channel="RADAR_FRONT"):
    from nuscenes.utils.data_classes import RadarPointCloud
    sample = nusc.get("sample", sample_token)
    sd     = nusc.get("sample_data", sample["data"][channel])
    ep     = nusc.get("ego_pose",          sd["ego_pose_token"])
    cs     = nusc.get("calibrated_sensor", sd["calibrated_sensor_token"])
    pts    = RadarPointCloud.from_file(os.path.join(nusc.dataroot, sd["filename"])).points
    xyz_s  = pts[:3]
    vel    = np.stack([pts[8], pts[9], np.zeros(pts.shape[1])], axis=0)
    R_s2e = quat_to_rot(cs["rotation"])
    t_s2e = np.array(cs["translation"], dtype=np.float64)
    R_e2w = quat_to_rot(ep["rotation"])
    t_e2w = np.array(ep["translation"], dtype=np.float64)
    xyz_e = se3_transform(xyz_s,   R_s2e, t_s2e)
    xyz_w = se3_transform(xyz_e,   R_e2w, t_e2w)
    vel_w = R_e2w @ (R_s2e @ vel)
    r_ego = np.hypot(xyz_e[0], xyz_e[1])
    keep  = (r_ego < MAX_RANGE) & (xyz_e[2] > -1.5) & (xyz_e[2] < 3.0)
    return {"xyz_w": xyz_w[:, keep], "vel_w": vel_w[:, keep],
            "n_total": pts.shape[1], "n_kept": int(keep.sum())}


def load_all_radars_world(nusc, sample_token):
    xyz_l, vel_l, n_tot = [], [], 0
    sample = nusc.get("sample", sample_token)
    for ch in RADAR_CHANNELS:
        if ch not in sample["data"]:
            continue
        try:
            r = load_radar_world(nusc, sample_token, channel=ch)
            xyz_l.append(r["xyz_w"]); vel_l.append(r["vel_w"])
            n_tot += r["n_total"]
        except Exception:
            pass
    if xyz_l:
        return {"xyz_w": np.concatenate(xyz_l, 1), "vel_w": np.concatenate(vel_l, 1),
                "n_total": n_tot, "n_kept": np.concatenate(xyz_l, 1).shape[1]}
    return {"xyz_w": np.zeros((3, 0)), "vel_w": np.zeros((3, 0)),
            "n_total": 0, "n_kept": 0}


def load_gt_world(nusc, sample_token, ego_pos_w):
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
        objects.append({"instance_token": ann["instance_token"],
                        "pos_xy": center_w[:2], "vel_xy": vel_xy, "category": cat})
    return objects


# ---------------------------------------------------------------------------
# Synthetic scene (crossing targets -- reused from Phase 21)
# ---------------------------------------------------------------------------

def make_crossing_scene(n_frames: int = 30, dt: float = 0.25,
                        rng: np.random.Generator = None) -> list:
    """Crossing-target synthetic scene (same as Phase 21 for direct comparison)."""
    if rng is None:
        rng = np.random.default_rng(42)

    TARGETS = [
        ("crossing_A", -15., -4.,  4.0, +1.0, "vehicle.car"),
        ("crossing_B", -15., +4.,  4.0, -1.0, "vehicle.car"),
        ("steady_car", +20., +10., -2., 0.0,  "vehicle.car"),
        ("pedestrian", +5.,  -12., +.5, 0.0,  "human.pedestrian.adult"),
    ]

    ego_pos = np.array([0.0, 0.0])
    frames  = []

    for fi in range(n_frames):
        t = fi * dt
        gt_objects = []
        all_pts, all_vel = [], []

        for tid, x0, y0, vx, vy, cat in TARGETS:
            pos = np.array([x0 + vx*t, y0 + vy*t])
            vel = np.array([vx, vy])
            if math.hypot(*pos) > MAX_RANGE:
                continue
            gt_objects.append({"instance_token": tid,
                                "pos_xy": pos.copy(), "vel_xy": vel.copy(),
                                "category": cat})
            for _ in range(int(rng.integers(3, 6))):
                all_pts.append([pos[0]+rng.normal(0, SIGMA_XY),
                                 pos[1]+rng.normal(0, SIGMA_XY), 0.5])
                all_vel.append([vel[0]+rng.normal(0, SIGMA_V),
                                 vel[1]+rng.normal(0, SIGMA_V), 0.0])

        for _ in range(int(rng.integers(2, 5))):
            cx, cy = rng.uniform(-20., 20., 2)
            if math.hypot(cx, cy) < MAX_RANGE:
                all_pts.append([cx, cy, 0.5]); all_vel.append([0., 0., 0.])

        def _s(l):
            return np.array(l, dtype=np.float64).T if l else np.zeros((3, 0))

        frames.append({"t": t, "gt_objects": gt_objects,
                       "xyz_w_all": _s(all_pts), "vel_w_all": _s(all_vel),
                       "ego_pos_w": ego_pos.copy()})
    return frames


# ---------------------------------------------------------------------------
# Run trackers
# ---------------------------------------------------------------------------

def run_hungarian_tracker(frames, xyz_key="xyz_w_all", vel_key="vel_w_all"):
    """Run Hungarian EKF baseline."""
    EKFTrack._next_id = 0
    tracker   = HungarianTracker(birth_min=2)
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
            "n_tracks":   len(tracks),
        })
    return {"history": history, "evaluator": evaluator}


def run_phd_tracker(frames, xyz_key="xyz_w_all", vel_key="vel_w_all"):
    """
    Run GM-PHD tracker.

    Returns:
      {history, evaluator, card_history}
      card_history: list of (t, expected_n, n_extracted, n_components, n_gt)
    """
    PhdTrack._next_id = 0
    manager   = PhdTrackManager()
    evaluator = MOTEvaluator()
    history   = []
    card_hist = []
    prev_t    = None

    for frame in frames:
        dt     = (frame["t"] - prev_t) if prev_t is not None else 0.5
        prev_t = frame["t"]
        clusters = cluster_radar_points(frame[xyz_key], frame[vel_key])
        tracks, exp_n, n_comp = manager.step(dt, clusters)
        evaluator.update(tracks, frame["gt_objects"])

        n_gt = len(frame["gt_objects"])
        card_hist.append((frame["t"], exp_n, len(tracks), n_comp, n_gt))

        history.append({
            "t":          frame["t"],
            "tracks":     [(t.track_id, t.pos.copy()) for t in tracks],
            "gt_objects": [(g["instance_token"], g["pos_xy"].copy())
                           for g in frame["gt_objects"]],
            "ego_pos":    frame["ego_pos_w"].copy(),
            "n_tracks":   len(tracks),
            "exp_n":      exp_n,
            "n_comp":     n_comp,
        })
    return {"history": history, "evaluator": evaluator, "card_history": card_hist}


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------

def save_bev_plot(hun_results, phd_results, crossing_frame, path):
    """2-panel BEV: Hungarian (left) | GM-PHD (right)."""
    if not _MPL:
        return

    hs = hun_results["evaluator"].summary()
    ps = phd_results["evaluator"].summary()

    fig, axes = plt.subplots(1, 2, figsize=(16, 8))
    cmap = plt.get_cmap("tab10")

    for ax, res, res_s, label in [
        (axes[0], hun_results, hs,
         f"Hungarian  IDSW={hs['IDSW']}"),
        (axes[1], phd_results, ps,
         f"GM-PHD     IDSW={ps['IDSW']}"),
    ]:
        gt_paths = {}
        for frame in res["history"]:
            for tok, pos in frame["gt_objects"]:
                gt_paths.setdefault(tok, []).append(pos)
        for tok, pts in gt_paths.items():
            arr = np.array(pts)
            ax.plot(arr[:, 0], arr[:, 1], "k--", lw=1.0, alpha=0.5, zorder=2)
            ax.plot(arr[-1, 0], arr[-1, 1], "kx", ms=7, zorder=3)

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

        circle = plt.Circle((0., 0.), GATE_DIST, color="orange",
                             fill=False, lw=1.8, ls="--", alpha=0.7,
                             label="Crossing zone")
        ax.add_patch(circle)

        ax.set_title(
            f"{label}\n"
            f"MOTA={res_s['MOTA']:.3f}  MOTP={res_s['MOTP']:.2f}m  "
            f"FP={res_s['FP']}  FN={res_s['FN']}",
            fontsize=9,
        )
        ax.set_xlabel("X [m]"); ax.set_ylabel("Y [m]")
        ax.legend(fontsize=6, loc="upper right", ncol=2)
        ax.grid(True, alpha=0.3)
        ax.set_aspect("equal", "box")

    plt.suptitle(
        f"Phase 22 -- GM-PHD vs Hungarian  (Bird's-Eye View)\n"
        f"Hungarian IDSW={hs['IDSW']}  |  GM-PHD IDSW={ps['IDSW']}",
        fontsize=12,
    )
    plt.tight_layout()
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


def save_metrics_plot(hun_results, phd_results, frames, crossing_frame, path):
    """2-row: MOTA/MOTP + cardinality error per frame."""
    if not _MPL:
        return

    t_arr = [f["t"] for f in frames]
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

    # Row 0: cumulative MOTA
    ax = axes[0]
    hun_mota = hun_results["evaluator"].frame_mota
    phd_mota = phd_results["evaluator"].frame_mota
    ax.plot(t_arr[:len(hun_mota)], hun_mota, "b--", lw=1.8,
            label=f"Hungarian MOTA (final={hun_mota[-1]:.3f})" if hun_mota else "Hungarian")
    ax.plot(t_arr[:len(phd_mota)], phd_mota, "r-",  lw=1.8,
            label=f"GM-PHD    MOTA (final={phd_mota[-1]:.3f})" if phd_mota else "GM-PHD")

    def _fin(lst):
        return [x for x in lst if not math.isnan(x)]

    for ev, col, lbl in [(hun_results["evaluator"], "blue", "Hungarian"),
                          (phd_results["evaluator"], "red",  "GM-PHD")]:
        vals = _fin(ev.frame_motp)
        if vals:
            avg = sum(vals) / len(vals)
            ax.axhline(avg, color=col, lw=0.9, ls=":", alpha=0.6,
                       label=f"{lbl} MOTP avg={avg:.2f}m")

    if crossing_frame is not None and crossing_frame < len(t_arr):
        ax.axvline(t_arr[crossing_frame], color="orange", lw=1.8, ls="--",
                   alpha=0.85, label=f"Crossing t={t_arr[crossing_frame]:.2f}s")

    ax.set_ylabel("MOTA / MOTP [m]")
    ax.set_title("Cumulative MOTA and mean MOTP: Hungarian vs GM-PHD")
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

    # Row 1: cardinality error = |estimated N - GT N|
    ax   = axes[1]
    card = phd_results["card_history"]
    if card:
        t_c     = [x[0] for x in card]
        exp_n   = [x[1] for x in card]
        ext_n   = [x[2] for x in card]
        n_gt_c  = [x[4] for x in card]

        ax.plot(t_c, n_gt_c, "k-",  lw=1.5, label="GT count")
        ax.plot(t_c, exp_n,  "r--", lw=1.5, label="PHD expected N (sum weights)")
        ax.plot(t_c, ext_n,  "r-",  lw=1.5, label="PHD extracted N (w>0.5)")

        hun_n = [f["n_tracks"] for f in hun_results["history"]]
        ax.plot(t_arr[:len(hun_n)], hun_n, "b--", lw=1.2, label="Hungarian track count")

        if crossing_frame is not None and crossing_frame < len(t_arr):
            ax.axvline(t_arr[crossing_frame], color="orange", lw=1.8, ls="--", alpha=0.85)

    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Count")
    ax.set_title("Cardinality: GT count vs PHD expected N vs extracted N")
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

    plt.suptitle("Phase 22 -- GM-PHD Tracker Metrics", fontsize=12)
    plt.tight_layout()
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


def save_components_plot(phd_results, frames, crossing_frame, path):
    """
    PHD mixture diagnostics over time:
    Row 0 -- expected N (sum weights, soft) vs GT count
    Row 1 -- total component count vs extracted count
    """
    if not _MPL:
        return

    card = phd_results["card_history"]
    if not card:
        return

    t_arr = [f["t"] for f in frames]
    t_c   = [x[0] for x in card]
    exp_n = [x[1] for x in card]
    ext_n = [x[2] for x in card]
    n_cmp = [x[3] for x in card]
    n_gt  = [x[4] for x in card]

    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)

    # Row 0: expected N vs GT
    ax = axes[0]
    ax.fill_between(t_c, exp_n, alpha=0.25, color="red",  label="Expected N (PHD integral)")
    ax.plot(t_c, exp_n, "r-", lw=1.5, label="Expected N")
    ax.plot(t_c, n_gt,  "k-", lw=1.5, label="GT count")
    ax.plot(t_c, ext_n, "r--", lw=1.2, label="Extracted N (w>0.5)")
    ax.set_ylabel("Target count")
    ax.set_title("GM-PHD: Expected number of targets vs Ground truth")
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

    if crossing_frame is not None and crossing_frame < len(t_arr):
        ax.axvline(t_arr[crossing_frame], color="orange", lw=1.8, ls="--",
                   alpha=0.8, label=f"Crossing")

    # Row 1: component count
    ax = axes[1]
    ax.fill_between(t_c, n_cmp, alpha=0.2, color="gray", label="Total components")
    ax.plot(t_c, n_cmp, "k--", lw=1.2, label="Total components")
    ax.plot(t_c, ext_n, "r-",  lw=1.5, label="Extracted (w>0.5)")

    if crossing_frame is not None and crossing_frame < len(t_arr):
        ax.axvline(t_arr[crossing_frame], color="orange", lw=1.8, ls="--", alpha=0.8)

    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Count")
    ax.set_title("GM-PHD mixture size: total components vs extracted targets")
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

    plt.suptitle("Phase 22 -- GM-PHD Mixture Diagnostics", fontsize=12)
    plt.tight_layout()
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Phase 22 -- GM-PHD Filter vs Hungarian EKF baseline"
    )
    parser.add_argument("--dataroot", default=None)
    parser.add_argument("--version",  default="v1.0-mini",
                        choices=["v1.0-mini", "v1.0-trainval"])
    parser.add_argument("--scene",    type=int, default=0)
    parser.add_argument("--synthetic", action="store_true",
                        help="Use synthetic crossing scene (no dataset required)")
    args = parser.parse_args()

    print("=" * 64)
    print("Phase 22 -- GM-PHD Filter vs Hungarian EKF baseline")
    print("=" * 64)

    # -------------------------------------------------------------------------
    # Load / generate frames
    # -------------------------------------------------------------------------
    if args.synthetic or args.dataroot is None:
        print("\n[Mode] Synthetic crossing scene (same as Phase 21)")
        rng            = np.random.default_rng(42)
        frames         = make_crossing_scene(n_frames=30, dt=0.25, rng=rng)
        scene_name     = "synthetic-phd"
        crossing_frame = 16   # t = 4.0 s
        print(f"  {len(frames)} frames  |  dt=0.25 s  |  4 targets")
        print(f"  Crossing at t=4.0 s (frame {crossing_frame}), separation <1 m")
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
        crossing_frame = None

    # -------------------------------------------------------------------------
    # Run both trackers
    # -------------------------------------------------------------------------
    print("\n[Running trackers]")
    print("  Hungarian EKF (baseline) ...")
    hun_results = run_hungarian_tracker(frames)

    print("  GM-PHD filter ...")
    phd_results = run_phd_tracker(frames)

    # -------------------------------------------------------------------------
    # Results table
    # -------------------------------------------------------------------------
    print("\n[Results]")
    print(f"  {'Metric':8s}  {'Hungarian':>12s}  {'GM-PHD':>12s}  {'Delta':>9s}")
    print("  " + "-" * 50)

    hs = hun_results["evaluator"].summary()
    ps = phd_results["evaluator"].summary()

    for key in ("MOTA", "MOTP", "FP", "FN", "IDSW"):
        hv, pv = hs[key], ps[key]
        if isinstance(hv, float):
            print(f"  {key:8s}  {hv:>12.3f}  {pv:>12.3f}  {pv-hv:>+9.3f}")
        else:
            print(f"  {key:8s}  {hv:>12d}  {pv:>12d}  {pv-hv:>+9d}")

    # Cardinality error (mean |estimated N - GT N|)
    card = phd_results["card_history"]
    if card:
        card_err_exp = sum(abs(x[1] - x[4]) for x in card) / len(card)
        card_err_ext = sum(abs(x[2] - x[4]) for x in card) / len(card)
        print(f"\n  Cardinality error (mean |N_est - N_GT|):")
        print(f"    PHD expected N: {card_err_exp:.2f}")
        print(f"    PHD extracted N: {card_err_ext:.2f}")

    print(f"\n  GT total: {hs['GT']}"
          f"   Matches(Hungarian): {hs['Matches']}"
          f"   Matches(GM-PHD): {ps['Matches']}")

    # -------------------------------------------------------------------------
    # Save plots
    # -------------------------------------------------------------------------
    out_dir = os.path.dirname(os.path.abspath(__file__))
    print("\n[Saving plots]")

    save_bev_plot(hun_results, phd_results, crossing_frame,
                  os.path.join(out_dir, "nuscenes_phd_bev.png"))
    save_metrics_plot(hun_results, phd_results, frames, crossing_frame,
                      os.path.join(out_dir, "nuscenes_phd_metrics.png"))
    save_components_plot(phd_results, frames, crossing_frame,
                         os.path.join(out_dir, "nuscenes_phd_components.png"))

    print("\nDone.")


if __name__ == "__main__":
    main()
