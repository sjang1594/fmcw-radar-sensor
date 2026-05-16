"""
Phase 24 -- Radar + Camera Fusion Tracker
==========================================
Extends the Phase 23 LMB filter with a track-level camera gate using all
available cameras (6 cameras on nuScenes, 360 deg coverage) to suppress
false-positive radar tracks.

Motivation
----------
The LMB filter (Phase 23) dramatically reduces FP vs GM-PHD (122 vs 792 on
nuScenes) by using existence probabilities and strict ungated birth.  However,
residual FP tracks still appear when dense clutter clusters persist.  A camera
can veto ghost tracks: a real target generates a detection in the image, while
a clutter artefact does not.

Design insight: the 5-radar suite covers 360 deg, so a single forward camera
(CAM_FRONT, ~70 deg) misses most rear/side FP tracks.  Phase 24 therefore uses
ALL six nuScenes cameras (CAM_FRONT, CAM_FRONT_LEFT, CAM_FRONT_RIGHT, CAM_BACK,
CAM_BACK_LEFT, CAM_BACK_RIGHT) for full-circle camera coverage.

Camera Gate Algorithm (track-level hard gate)
---------------------------------------------
Applied to the LMB-confirmed track list each frame:

  For each confirmed track l:
    1. Project estimated position (x_l, y_l) through ALL cameras.
       World -> Ego: p_ego = R_e2w^T @ (p_world - t_e2w)
       Ego -> Cam_i: p_cam = R_c2e_i^T @ (p_ego - t_c2e_i)
       Cam_i -> Pixel: uv = K_i @ p_cam / p_cam[2]
       Use the first camera where depth > 0 and uv in [0,W) x [0,H).
    2. If track is visible in any camera:
         Attempt pixel match within CAM_GATE_PX to that camera's detections.
         Match found -> cam_miss[l] = 0
         No match    -> cam_miss[l] += 1
    3. If cam_miss[l] > CAM_MISS_THRESH: suppress track from output.
    4. If track NOT visible in any camera: no penalty.

Camera detections are simulated from GT annotations:
  - Each GT object visible in camera i is detected with probability
    P_CAM_DETECT, perturbed by Gaussian noise CAM_SIGMA_PX.
  - Poisson(CAM_LAMBDA_FA) false alarms added per camera per frame.

Key insight: the camera gate is complementary to the radar LMB filter.
  Radar excels in darkness/fog, at long range, and through occlusions.
  Camera is accurate in the frontal FOV at medium range.
  Neither sensor alone matches the fusion combination.

Comparison: LMB (Phase 23) vs LMB+Camera (Phase 24)

Outputs:
    nuscenes_rcfusion_bev.png      -- BEV: LMB (left) | LMB+Camera (right)
    nuscenes_rcfusion_metrics.png  -- MOTA/FP/FN timeline comparison
    nuscenes_rcfusion_camgate.png  -- camera gate diagnostics per frame

Run:
    python standalone/nuscenes_radar_camera_fusion.py --synthetic
    python standalone/nuscenes_radar_camera_fusion.py --dataroot data/v1.0-mini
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
# Constants (shared with Phases 18-23)
# ---------------------------------------------------------------------------

SIGMA_XY        = 0.50    # [m]    radar position noise per axis
SIGMA_V         = 0.30    # [m/s]  radar velocity noise per axis
GATE_DIST       = 5.0     # [m]    Hungarian gate (for MOT eval only)
EVAL_THRESHOLD  = 2.0     # [m]    MOTA matching threshold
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

# All 6 nuScenes cameras used for 360-degree camera gate
CAM_CHANNELS_ALL = [
    "CAM_FRONT",
    "CAM_FRONT_LEFT",
    "CAM_FRONT_RIGHT",
    "CAM_BACK",
    "CAM_BACK_LEFT",
    "CAM_BACK_RIGHT",
]

# ---------------------------------------------------------------------------
# LMB constants (same as Phase 23)
# ---------------------------------------------------------------------------

P_SURVIVAL         = 0.99
P_DETECT           = 0.90
LMB_CLUTTER_DENSITY = 0.05
R_BIRTH            = 0.35
R_PRUNE            = 0.01
R_CONFIRM          = 0.50
LMB_GATE_MAHA      = 9.0
BIRTH_MIN_COUNT    = 2
LMB_BIRTH_SIGMA_XY = 1.0
BIRTH_SIGMA_V      = 2.0

# ---------------------------------------------------------------------------
# Camera fusion constants (Phase 24)
# ---------------------------------------------------------------------------

CAM_CHANNEL     = "CAM_FRONT"
CAM_GATE_PX     = 60.0    # [px] max pixel distance for track-to-detection match
CAM_MISS_THRESH = 3       # consecutive in-FOV misses before track suppression
P_CAM_DETECT    = 0.85    # probability of detecting a GT object (simulated)
CAM_SIGMA_PX    = 8.0     # [px] Gaussian detection noise
CAM_LAMBDA_FA   = 2.0     # [det/frame] Poisson false alarm rate
PROJECT_Z       = 0.9     # [m] world height used when projecting track XY

# ---------------------------------------------------------------------------
# Shared filter matrices
# ---------------------------------------------------------------------------

_H = np.array([[1., 0., 0., 0.],
               [0., 1., 0., 0.]])
_R = np.diag([SIGMA_XY**2, SIGMA_XY**2])
_Q = np.diag([0.25, 0.25, 1.0, 1.0])

_P_LMB_BIRTH = np.diag([LMB_BIRTH_SIGMA_XY**2, LMB_BIRTH_SIGMA_XY**2,
                         BIRTH_SIGMA_V**2,       BIRTH_SIGMA_V**2])


# ---------------------------------------------------------------------------
# SE3 helpers (same as Phases 18-23)
# ---------------------------------------------------------------------------

def quat_to_rot(q) -> np.ndarray:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return np.array([
        [1 - 2*(y*y + z*z),     2*(x*y - z*w),     2*(x*z + y*w)],
        [    2*(x*y + z*w), 1 - 2*(x*x + z*z),     2*(y*z - x*w)],
        [    2*(x*z - y*w),     2*(y*z + x*w), 1 - 2*(x*x + y*y)],
    ], dtype=np.float64)


def se3_transform(pts_3xN: np.ndarray, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    return R @ pts_3xN + t[:, None]


# ---------------------------------------------------------------------------
# Shared data helpers (same as Phases 18-23)
# ---------------------------------------------------------------------------

def cluster_radar_points(pts_world: np.ndarray,
                         vel_world: np.ndarray,
                         radius: float = 1.5) -> list:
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
    row_ind, col_ind = linear_sum_assignment(cost)
    matches, matched_t, matched_d = [], set(), set()
    for r, c in zip(row_ind, col_ind):
        if cost[r, c] <= gate:
            matches.append((r, c))
            matched_t.add(r)
            matched_d.add(c)
    unmatched_t = [i for i in range(len(track_pos)) if i not in matched_t]
    unmatched_d = [i for i in range(len(det_pos))   if i not in matched_d]
    return matches, unmatched_t, unmatched_d


# ---------------------------------------------------------------------------
# MOTEvaluator (same as Phases 18-23)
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
        self.frame_mota.append(
            1.0 - (self.total_fp + self.total_fn + self.total_idsw) / denom
        )
        self.frame_motp.append(motp)

    def summary(self) -> dict:
        denom = self.total_gt if self.total_gt > 0 else 1
        mota  = 1.0 - (self.total_fp + self.total_fn + self.total_idsw) / denom
        motp  = self.total_dist / self.total_match if self.total_match > 0 else float("nan")
        return {"MOTA": float(mota), "MOTP": float(motp),
                "GT": self.total_gt, "FP": self.total_fp, "FN": self.total_fn,
                "IDSW": self.total_idsw, "Matches": self.total_match}


# ===========================================================================
# LMB Filter (Phase 23, copied verbatim)
# ===========================================================================

class BernoulliTrack:
    """
    One labeled Bernoulli component: (label, r, m, P).
    label = (birth_frame, birth_index) -- unique, never changes.
    """
    def __init__(self, label: tuple, m: np.ndarray, P: np.ndarray, r: float = R_BIRTH):
        self.label    = label
        self.track_id = _label_to_int(label)
        self.m        = m.copy()
        self.P        = P.copy()
        self.r        = float(r)
        self.age      = 0

    @property
    def pos(self) -> np.ndarray:
        return self.m[:2].copy()

    def predict(self, dt: float):
        F = np.eye(4); F[0, 2] = dt; F[1, 3] = dt
        self.m  = F @ self.m
        self.P  = F @ self.P @ F.T + _Q
        self.r *= P_SURVIVAL
        self.age += 1


_label_registry: dict = {}
_label_counter_global = [0]


def _label_to_int(label: tuple) -> int:
    if label not in _label_registry:
        _label_registry[label] = _label_counter_global[0]
        _label_counter_global[0] += 1
    return _label_registry[label]


class LmbFilter:
    """
    LMB filter with approximate marginal multi-Bernoulli update.
    Identical to Phase 23 implementation.
    """

    def __init__(self):
        self._tracks:      list = []
        self._birth_frame: int  = 0
        self._birth_idx:   int  = 0

    def _next_label(self) -> tuple:
        lbl = (self._birth_frame, self._birth_idx)
        self._birth_idx += 1
        return lbl

    def step(self, dt: float, clusters: list) -> list:
        n_trk = len(self._tracks)
        n_cl  = len(clusters)

        # 1. Predict
        for t in self._tracks:
            t.predict(dt)

        # 2. Innovation params cache
        params = []
        for t in self._tracks:
            S      = _H @ t.P @ _H.T + _R
            det_S  = float(np.linalg.det(S))
            if det_S < 1e-12:
                params.append(None)
            else:
                S_inv = np.linalg.inv(S)
                K     = t.P @ _H.T @ S_inv
                norm  = 2.0 * math.pi * math.sqrt(det_S)
                params.append((_H @ t.m, S, S_inv, K, norm))

        # 3. Weights and gating
        w     = np.zeros((n_cl, n_trk))
        gated = np.zeros((n_cl, n_trk), dtype=bool)
        innov = [[None] * n_trk for _ in range(n_cl)]

        for l, (t, p) in enumerate(zip(self._tracks, params)):
            if p is None:
                continue
            z_pred, S, S_inv, K, norm = p
            for j, cl in enumerate(clusters):
                z    = cl["pos_xy"]
                nu   = z - z_pred
                mah2 = float(nu @ S_inv @ nu)
                if mah2 >= LMB_GATE_MAHA:
                    continue
                L_jl        = math.exp(-0.5 * mah2) / norm
                w[j, l]     = t.r * P_DETECT * L_jl
                gated[j, l] = True
                innov[j][l] = nu.copy()

        D    = LMB_CLUTTER_DENSITY + w.sum(axis=1)
        beta = np.zeros_like(w)
        for j in range(n_cl):
            if D[j] > 1e-12:
                beta[j, :] = w[j, :] / D[j]

        # 4. Update each track
        for l, (t, p) in enumerate(zip(self._tracks, params)):
            sum_beta = float(beta[:, l].sum())
            r_upd    = t.r * (1.0 - P_DETECT) + sum_beta
            r_upd    = min(r_upd, 1.0 - 1e-9)
            t.r      = r_upd

            if p is None or r_upd < 1e-6:
                continue

            _, S, _, K, _ = p
            r_before = (r_upd - sum_beta) / (1.0 - P_DETECT) \
                       if (1.0 - P_DETECT) > 1e-9 else r_upd
            beta_0   = max(0.0, min(r_before * (1.0 - P_DETECT) / r_upd, 1.0))

            nu_bar = np.zeros(2)
            for j in range(n_cl):
                if not gated[j, l] or innov[j][l] is None:
                    continue
                nu_bar += (beta[j, l] / r_upd) * innov[j][l]

            P_miss = t.P - K @ S @ K.T
            P_miss = 0.5 * (P_miss + P_miss.T)

            spread_inner = np.zeros((2, 2))
            for j in range(n_cl):
                if not gated[j, l] or innov[j][l] is None:
                    continue
                b_norm = beta[j, l] / r_upd
                spread_inner += b_norm * np.outer(innov[j][l], innov[j][l])
            spread_inner -= np.outer(nu_bar, nu_bar)
            spread = K @ spread_inner @ K.T

            t.m  = t.m + K @ nu_bar
            P_new = beta_0 * t.P + (1.0 - beta_0) * P_miss + spread
            t.P  = 0.5 * (P_new + P_new.T)

        # 5. Birth: strictly ungated measurements with count >= BIRTH_MIN_COUNT
        for j, cl in enumerate(clusters):
            if not gated[j, :].any() and cl["count"] >= BIRTH_MIN_COUNT:
                m0  = np.array([cl["pos_xy"][0], cl["pos_xy"][1],
                                cl["vel_xy"][0], cl["vel_xy"][1]])
                lbl = self._next_label()
                self._tracks.append(BernoulliTrack(lbl, m0, _P_LMB_BIRTH.copy(), r=R_BIRTH))

        # 6. Prune
        self._tracks = [t for t in self._tracks if t.r >= R_PRUNE]
        self._birth_frame += 1

        # 7. Return confirmed
        return [t for t in self._tracks if t.r >= R_CONFIRM]

    @property
    def all_tracks(self) -> list:
        return self._tracks


# ===========================================================================
# Camera utility functions (Phase 24 -- new)
# ===========================================================================

def load_all_cam_calibrations(nusc, sample_token: str,
                               channels=CAM_CHANNELS_ALL) -> list:
    """
    Load intrinsics + extrinsics for all available cameras in one sample.
    Returns a list of calib dicts, each containing:
        K [3x3], R_c2e [3x3], t_c2e [3], W, H, channel (str).
    R_c2e encodes camera-to-ego rigid transform:
        p_ego = R_c2e @ p_cam + t_c2e  =>  p_cam = R_c2e^T @ (p_ego - t_c2e)
    Missing channels are silently skipped.
    """
    sample = nusc.get("sample", sample_token)
    calibs = []
    for ch in channels:
        if ch not in sample["data"]:
            continue
        sd = nusc.get("sample_data", sample["data"][ch])
        cs = nusc.get("calibrated_sensor", sd["calibrated_sensor_token"])
        K     = np.array(cs["camera_intrinsic"], dtype=np.float64)
        R_c2e = quat_to_rot(cs["rotation"])
        t_c2e = np.array(cs["translation"], dtype=np.float64)
        W = int(sd.get("width",  1600))
        H = int(sd.get("height",  900))
        calibs.append({"K": K, "R_c2e": R_c2e, "t_c2e": t_c2e,
                        "W": W, "H": H, "channel": ch})
    return calibs


def make_synthetic_cam_calibs() -> list:
    """
    Synthetic camera: single ego-forward-facing pinhole, 1.5 m above ego.

    nuScenes ego frame: X=forward, Y=left, Z=up.
    Standard camera frame: X=right, Y=down, Z=forward.

    Column vectors of R_c2e express camera axes in ego frame:
        cam_X (right)   = ego -Y  -> col 0 = [0, -1, 0]
        cam_Y (down)    = ego -Z  -> col 1 = [0, 0, -1]
        cam_Z (forward) = ego +X  -> col 2 = [1, 0, 0]

    Returns a length-1 list for API compatibility with the multi-camera path.
    """
    W, H = 1600, 900
    f    = 800.0               # ~+-45 deg HFOV for clear synthetic visualization
    K    = np.array([[f, 0., W / 2.],
                     [0., f, H / 2.],
                     [0., 0., 1.   ]], dtype=np.float64)
    R_c2e = np.array([[0.,  0., 1.],
                      [-1., 0., 0.],
                      [0., -1., 0.]], dtype=np.float64)
    t_c2e = np.array([0., 0., 1.5], dtype=np.float64)
    return [{"K": K, "R_c2e": R_c2e, "t_c2e": t_c2e,
             "W": W, "H": H, "channel": "CAM_FRONT_SYNTH"}]


def project_world_to_pixel(pos_xy: np.ndarray,
                            cam_calib: dict,
                            ego_pose: tuple,
                            z: float = PROJECT_Z):
    """
    Project a world XY position (at fixed height z) to a single camera's pixels.

    ego_pose = (R_e2w [3x3], t_e2w [3])
    Returns: (uv [2] or None, depth float, in_fov bool)
    """
    R_e2w, t_e2w = ego_pose
    p_world = np.array([pos_xy[0], pos_xy[1], z], dtype=np.float64)
    p_ego   = R_e2w.T @ (p_world - t_e2w)
    p_cam   = cam_calib["R_c2e"].T @ (p_ego - cam_calib["t_c2e"])
    depth   = float(p_cam[2])
    if depth <= 0.1:
        return None, depth, False
    K  = cam_calib["K"]
    uv = (K @ p_cam)[:2] / (K @ p_cam)[2]
    W, H = cam_calib["W"], cam_calib["H"]
    in_fov = bool((0. <= uv[0] < W) and (0. <= uv[1] < H))
    return uv, depth, in_fov


def find_cam_for_track(pos_xy: np.ndarray,
                        cam_calibs: list,
                        ego_pose: tuple,
                        z: float = PROJECT_Z):
    """
    Find the first camera (in cam_calibs order) in whose image pos_xy projects.

    Returns: (cam_idx int, uv [2]) or (-1, None) if not visible in any camera.
    """
    for idx, calib in enumerate(cam_calibs):
        uv, depth, in_fov = project_world_to_pixel(pos_xy, calib, ego_pose, z)
        if in_fov:
            return idx, uv
    return -1, None


def simulate_cam_detections(gt_objects: list,
                             cam_calibs: list,
                             ego_pose: tuple,
                             rng: np.random.Generator) -> list:
    """
    Simulate detections from ALL cameras for GT annotations.

    Each GT object visible in camera i is detected with probability P_CAM_DETECT,
    with pixel noise N(0, CAM_SIGMA_PX).  Poisson(CAM_LAMBDA_FA) false alarms
    per camera per frame.

    Returns: list of dicts {"cam": int, "uv": [u,v], "instance_token": str|None}
    """
    dets = []
    for cam_idx, calib in enumerate(cam_calibs):
        for gt in gt_objects:
            uv, depth, in_fov = project_world_to_pixel(
                gt["pos_xy"], calib, ego_pose, z=PROJECT_Z
            )
            if not in_fov:
                continue
            if rng.random() > P_CAM_DETECT:
                continue
            uv_noisy = uv + rng.normal(0., CAM_SIGMA_PX, 2)
            dets.append({"cam": cam_idx, "uv": uv_noisy,
                          "instance_token": gt["instance_token"]})
        # False alarms for this camera
        W, H = calib["W"], calib["H"]
        for _ in range(int(rng.poisson(CAM_LAMBDA_FA))):
            dets.append({"cam": cam_idx,
                          "uv": np.array([rng.uniform(0., W), rng.uniform(0., H)]),
                          "instance_token": None})
    return dets


# ===========================================================================
# Camera Gate (Phase 24 -- new)
# ===========================================================================

class CameraGate:
    """
    Post-filter that suppresses LMB confirmed tracks which are persistently
    unmatched in any camera image.

    Multi-camera support: cam_calibs is a list of calibration dicts.  Each track
    is projected through all cameras; the first camera that sees it is used for
    pixel-space matching.  Camera detections carry a "cam" index so that tracks
    and detections are only matched within the same camera.

    State: per-track consecutive miss counter (cam_miss[label]).
    A track is suppressed once cam_miss > CAM_MISS_THRESH.
    Tracks outside ALL camera FOVs are never penalized.
    """

    def __init__(self):
        self._cam_miss: dict = {}
        # Diagnostics (per frame lists)
        self.diag_n_in_fov     = []
        self.diag_n_matched    = []
        self.diag_n_suppressed = []
        self.diag_n_dets       = []

    def step(self, confirmed_tracks: list,
             cam_dets: list,
             cam_calibs: list,
             ego_pose: tuple) -> list:
        """
        Apply multi-camera gate to confirmed LMB tracks.
        cam_dets: list of {"cam": int, "uv": [u,v], "instance_token": str|None}
        Returns: filtered track list (tracks that pass the camera gate).
        """
        # Find which camera (if any) each confirmed track is visible in
        track_labels  = []
        track_cam_idx = []
        track_uvs     = []
        for t in confirmed_tracks:
            ci, uv = find_cam_for_track(t.pos, cam_calibs, ego_pose)
            if ci >= 0:
                track_labels.append(t.label)
                track_cam_idx.append(ci)
                track_uvs.append(uv)

        n_in_fov  = len(track_labels)
        n_matched = 0
        matched_t = set()

        if track_labels and cam_dets:
            # Per-camera greedy nearest-pixel matching
            # Group detections by camera index for fast lookup
            dets_by_cam: dict = {}
            for di, d in enumerate(cam_dets):
                dets_by_cam.setdefault(d["cam"], []).append((di, d["uv"]))

            # For each in-FOV track, find best match in same camera
            for ti, (lbl, ci, t_uv) in enumerate(
                zip(track_labels, track_cam_idx, track_uvs)
            ):
                if ci not in dets_by_cam:
                    continue
                best_dist = CAM_GATE_PX
                for di, d_uv in dets_by_cam[ci]:
                    dist_px = float(np.linalg.norm(t_uv - d_uv))
                    if dist_px < best_dist:
                        best_dist = dist_px
                        matched_t.add(ti)
            n_matched = len(matched_t)

        # Update miss counters
        for ti, lbl in enumerate(track_labels):
            if ti in matched_t:
                self._cam_miss[lbl] = 0
            else:
                self._cam_miss[lbl] = self._cam_miss.get(lbl, 0) + 1

        # Remove stale miss counters for tracks no longer alive
        alive = {t.label for t in confirmed_tracks}
        self._cam_miss = {k: v for k, v in self._cam_miss.items() if k in alive}

        # Suppress tracks exceeding the miss threshold
        gated        = []
        n_suppressed = 0
        for t in confirmed_tracks:
            if self._cam_miss.get(t.label, 0) > CAM_MISS_THRESH:
                n_suppressed += 1
            else:
                gated.append(t)

        self.diag_n_in_fov.append(n_in_fov)
        self.diag_n_matched.append(n_matched)
        self.diag_n_suppressed.append(n_suppressed)
        self.diag_n_dets.append(len(cam_dets))

        return gated


# ===========================================================================
# nuScenes data loading
# ===========================================================================

def get_ego_pose_world(nusc, sample_token):
    sample = nusc.get("sample", sample_token)
    sd     = nusc.get("sample_data", sample["data"]["CAM_FRONT"])
    ep     = nusc.get("ego_pose", sd["ego_pose_token"])
    R_e2w  = quat_to_rot(ep["rotation"])
    t_e2w  = np.array(ep["translation"], dtype=np.float64)
    return R_e2w, t_e2w


def load_radar_world(nusc, sample_token, channel="RADAR_FRONT"):
    from nuscenes.utils.data_classes import RadarPointCloud
    sample = nusc.get("sample", sample_token)
    sd     = nusc.get("sample_data", sample["data"][channel])
    ep     = nusc.get("ego_pose",          sd["ego_pose_token"])
    cs     = nusc.get("calibrated_sensor", sd["calibrated_sensor_token"])
    pts    = RadarPointCloud.from_file(os.path.join(nusc.dataroot, sd["filename"])).points
    xyz_s  = pts[:3]
    vel    = np.stack([pts[8], pts[9], np.zeros(pts.shape[1])], axis=0)
    R_s2e  = quat_to_rot(cs["rotation"])
    t_s2e  = np.array(cs["translation"], dtype=np.float64)
    R_e2w  = quat_to_rot(ep["rotation"])
    t_e2w  = np.array(ep["translation"], dtype=np.float64)
    xyz_e  = se3_transform(xyz_s, R_s2e, t_s2e)
    xyz_w  = se3_transform(xyz_e, R_e2w, t_e2w)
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


def build_nuscenes_frames(nusc, scene_idx: int = 0) -> list:
    """
    Build a list of frame dicts from a nuScenes scene, including ego pose
    for camera projection (R_e2w, t_e2w keys added to each frame dict).
    """
    scene        = nusc.scene[scene_idx]
    sample_token = scene["first_sample_token"]
    frames       = []
    prev_t       = None
    # Load camera calibration from the first sample (fixed within a scene)
    while sample_token:
        sample = nusc.get("sample", sample_token)
        t      = sample["timestamp"] / 1e6
        dt     = (t - prev_t) if prev_t is not None else 0.5
        prev_t = t
        R_e2w, t_e2w = get_ego_pose_world(nusc, sample_token)
        ego_pos_w    = t_e2w[:2]
        radar_data   = load_all_radars_world(nusc, sample_token)
        gt           = load_gt_world(nusc, sample_token, ego_pos_w)
        frames.append({
            "t":            t,
            "dt":           dt,
            "sample_token": sample_token,
            "xyz_w_all":    radar_data["xyz_w"],
            "vel_w_all":    radar_data["vel_w"],
            "gt_objects":   gt,
            "ego_pos_w":    ego_pos_w,
            "R_e2w":        R_e2w,
            "t_e2w":        t_e2w,
        })
        sample_token = sample["next"] if sample["next"] else None
    return frames


# ===========================================================================
# Synthetic scene (same crossing targets as Phases 21-23)
# ===========================================================================

def make_crossing_scene(n_frames: int = 30, dt: float = 0.25,
                        rng: np.random.Generator = None) -> list:
    if rng is None:
        rng = np.random.default_rng(42)

    TARGETS = [
        ("crossing_A", -15., -4.,  4.0, +1.0, "vehicle.car"),
        ("crossing_B", -15., +4.,  4.0, -1.0, "vehicle.car"),
        ("steady_car", +20., +10., -2.,  0.0, "vehicle.car"),
        ("pedestrian",  +5., -12., +.5,  0.0, "human.pedestrian.adult"),
    ]
    ego_pos = np.array([0., 0.])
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
            gt_objects.append({"instance_token": tid, "pos_xy": pos.copy(),
                                "vel_xy": vel.copy(), "category": cat})
            for _ in range(int(rng.integers(3, 6))):
                all_pts.append([pos[0]+rng.normal(0, SIGMA_XY),
                                 pos[1]+rng.normal(0, SIGMA_XY), 0.5])
                all_vel.append([vel[0]+rng.normal(0, SIGMA_V),
                                 vel[1]+rng.normal(0, SIGMA_V), 0.0])
        # Clutter
        for _ in range(int(rng.integers(2, 5))):
            cx, cy = rng.uniform(-20., 20., 2)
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
            # Synthetic ego pose: no rotation, at origin
            "R_e2w":      np.eye(3),
            "t_e2w":      np.zeros(3),
        })
    return frames


# ===========================================================================
# Run function
# ===========================================================================

def run_lmb_camera_fusion(frames: list,
                           xyz_key: str = "xyz_w_all",
                           vel_key: str = "vel_w_all",
                           nusc=None,
                           synthetic: bool = False,
                           rng: np.random.Generator = None) -> dict:
    """
    Run LMB filter (same as Phase 23) and apply CameraGate as a post-filter.

    Returns a dict with:
        eval_lmb     -- MOTEvaluator for LMB-only (baseline)
        eval_fusion  -- MOTEvaluator for LMB + camera gate
        history_lmb  -- per-frame track history (LMB only)
        history_fusion -- per-frame track history (LMB + camera)
        cam_gate     -- CameraGate instance (with diagnostics)
        cam_calibs   -- list of camera calibration dicts used
        r_history    -- label -> [(frame_idx, r)] for LMB tracks
    """
    if rng is None:
        rng = np.random.default_rng(12345)

    # Camera calibrations (list of dicts, one per camera)
    if synthetic or nusc is None:
        cam_calibs = make_synthetic_cam_calibs()
    else:
        cam_calibs = load_all_cam_calibrations(nusc, frames[0]["sample_token"])
        if not cam_calibs:
            print("  WARNING: no cameras found, running LMB only.")
            cam_calibs = None

    # Reset label registry for this run
    _label_registry.clear()
    _label_counter_global[0] = 0

    lmb        = LmbFilter()
    cam_gate   = CameraGate()
    eval_lmb   = MOTEvaluator()
    eval_fusion = MOTEvaluator()
    history_lmb    = []
    history_fusion = []
    r_history: dict = {}
    prev_t = None

    for fi, frame in enumerate(frames):
        dt     = frame.get("dt") or (frame["t"] - prev_t if prev_t is not None else 0.5)
        prev_t = frame["t"]

        # Ego pose for camera projection
        if "R_e2w" in frame:
            ego_pose = (frame["R_e2w"], frame["t_e2w"])
        else:
            ego_pos = frame.get("ego_pos_w", np.zeros(2))
            ego_pose = (np.eye(3), np.array([ego_pos[0], ego_pos[1], 0.]))

        # LMB radar step
        clusters  = cluster_radar_points(frame[xyz_key], frame[vel_key])
        confirmed = lmb.step(dt, clusters)

        # Record r(t) for all alive tracks
        for t in lmb.all_tracks:
            r_history.setdefault(t.label, []).append((fi, t.r))

        # Camera detections (simulated from all cameras)
        if cam_calibs is not None:
            cam_dets = simulate_cam_detections(
                frame["gt_objects"], cam_calibs, ego_pose, rng
            )
            gated = cam_gate.step(confirmed, cam_dets, cam_calibs, ego_pose)
        else:
            gated    = confirmed
            cam_dets = []
            cam_gate.diag_n_in_fov.append(0)
            cam_gate.diag_n_matched.append(0)
            cam_gate.diag_n_suppressed.append(0)
            cam_gate.diag_n_dets.append(0)

        # Evaluate both variants
        eval_lmb.update(confirmed,  frame["gt_objects"])
        eval_fusion.update(gated,   frame["gt_objects"])

        history_lmb.append({
            "t":          frame["t"],
            "tracks":     [(t.track_id, t.pos.copy()) for t in confirmed],
            "gt_objects": [(g["instance_token"], g["pos_xy"].copy())
                           for g in frame["gt_objects"]],
            "ego_pos":    frame["ego_pos_w"].copy(),
        })
        history_fusion.append({
            "t":          frame["t"],
            "tracks":     [(t.track_id, t.pos.copy()) for t in gated],
            "gt_objects": [(g["instance_token"], g["pos_xy"].copy())
                           for g in frame["gt_objects"]],
            "ego_pos":    frame["ego_pos_w"].copy(),
        })

    return {
        "eval_lmb":      eval_lmb,
        "eval_fusion":   eval_fusion,
        "history_lmb":   history_lmb,
        "history_fusion": history_fusion,
        "cam_gate":      cam_gate,
        "cam_calibs":    cam_calibs,
        "r_history":     r_history,
    }


# ===========================================================================
# Visualization
# ===========================================================================

def save_bev_plot(results: dict, frames: list, crossing_frame, path: str,
                  synthetic: bool = False):
    """
    2-panel BEV: LMB only (left) | LMB + Camera Gate (right).
    Camera FOV cone drawn on both panels (synthetic only, well-defined).
    """
    if not _MPL:
        return
    sl = results["eval_lmb"].summary()
    sf = results["eval_fusion"].summary()
    cam_calibs = results["cam_calibs"] or []
    t_arr = [f["t"] for f in frames]

    fig, axes = plt.subplots(1, 2, figsize=(16, 8))
    cmap = plt.get_cmap("tab10")

    for ax, hist, s, tag in [
        (axes[0], results["history_lmb"],    sl, "LMB (Phase 23)"),
        (axes[1], results["history_fusion"], sf, "LMB + Camera Gate (Phase 24)"),
    ]:
        # GT paths
        gt_paths = {}
        for frame in hist:
            for tok, pos in frame["gt_objects"]:
                gt_paths.setdefault(tok, []).append(pos)
        for tok, pts in gt_paths.items():
            arr = np.array(pts)
            ax.plot(arr[:, 0], arr[:, 1], "k--", lw=1.0, alpha=0.5, zorder=2)
            ax.plot(arr[-1, 0], arr[-1, 1], "kx", ms=7, zorder=3)

        # Track paths
        trk_paths = {}
        for frame in hist:
            for tid, pos in frame["tracks"]:
                trk_paths.setdefault(tid, []).append(pos)
        for tid, pts in trk_paths.items():
            arr = np.array(pts)
            c   = cmap(tid % 10)
            ax.plot(arr[:, 0], arr[:, 1], "-", color=c, lw=1.6, alpha=0.85, zorder=4)
            ax.plot(arr[-1, 0], arr[-1, 1], "o", color=c, ms=5, zorder=5)

        # Camera FOV cone (synthetic: single forward camera, draw cone)
        if synthetic and cam_calibs:
            calib0 = cam_calibs[0]
            f_px = calib0["K"][0, 0]
            W    = calib0["W"]
            fov_half  = math.atan2(W / 2., f_px)
            fov_range = 40.
            angles = np.linspace(-fov_half, fov_half, 60)
            xs = fov_range * np.cos(angles)
            ys = fov_range * np.sin(angles)
            fov_x = np.concatenate([[0.], xs, [0.]])
            fov_y = np.concatenate([[0.], ys, [0.]])
            ax.fill(fov_x, fov_y, alpha=0.06, color="green", zorder=1)
            ax.plot([0., xs[0]],  [0., ys[0]],  "g-", lw=0.8, alpha=0.4)
            ax.plot([0., xs[-1]], [0., ys[-1]], "g-", lw=0.8, alpha=0.4)

        # Crossing zone
        if crossing_frame is not None and crossing_frame < len(t_arr):
            circle = plt.Circle((0., 0.), GATE_DIST, color="orange",
                                 fill=False, lw=1.8, ls="--", alpha=0.7)
            ax.add_patch(circle)

        ax.set_title(
            f"{tag}  IDSW={s['IDSW']}\n"
            f"MOTA={s['MOTA']:.3f}  MOTP={s['MOTP']:.2f}m  "
            f"FP={s['FP']}  FN={s['FN']}",
            fontsize=9,
        )
        ax.set_xlabel("X [m]"); ax.set_ylabel("Y [m]")
        ax.grid(True, alpha=0.3); ax.set_aspect("equal", "box")

    plt.suptitle(
        f"Phase 24 -- Radar + Camera Fusion (Bird's-Eye View)\n"
        f"LMB: IDSW={sl['IDSW']} FP={sl['FP']}  |  "
        f"LMB+Camera: IDSW={sf['IDSW']} FP={sf['FP']}  "
        f"(green = CAM_FRONT FOV, orange = crossing zone)",
        fontsize=11,
    )
    plt.tight_layout()
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


def save_metrics_plot(results: dict, frames: list, crossing_frame, path: str):
    """
    2-row: cumulative MOTA comparison + per-frame FP/FN stacked bars.
    """
    if not _MPL:
        return
    t_arr = [f["t"] for f in frames]

    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

    # Row 0: MOTA
    ax = axes[0]
    lmb_mota   = results["eval_lmb"].frame_mota
    fuse_mota  = results["eval_fusion"].frame_mota
    ax.plot(t_arr[:len(lmb_mota)],  lmb_mota,  "b--", lw=1.8,
            label=f"LMB-only  (final MOTA={lmb_mota[-1]:.3f})" if lmb_mota else "LMB")
    ax.plot(t_arr[:len(fuse_mota)], fuse_mota, "r-",  lw=1.8,
            label=f"LMB+Camera (final MOTA={fuse_mota[-1]:.3f})" if fuse_mota else "Fusion")

    def _finite(lst):
        return [x for x in lst if not math.isnan(x)]

    for ev, col, tag in [(results["eval_lmb"], "blue", "LMB"),
                          (results["eval_fusion"], "red", "LMB+Cam")]:
        vals = _finite(ev.frame_motp)
        if vals:
            avg = sum(vals) / len(vals)
            ax.axhline(avg, color=col, lw=0.8, ls=":", alpha=0.6,
                       label=f"{tag} MOTP avg={avg:.2f}m")

    if crossing_frame is not None and crossing_frame < len(t_arr):
        ax.axvline(t_arr[crossing_frame], color="orange", lw=1.8, ls="--",
                   alpha=0.85, label=f"Crossing t={t_arr[crossing_frame]:.2f}s")

    ax.set_ylabel("MOTA / MOTP [m]")
    ax.set_title("Cumulative MOTA and MOTP: LMB vs LMB+Camera Gate")
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

    # Row 1: FP/FN per frame
    ax  = axes[1]
    x   = np.arange(len(t_arr))
    w   = 0.35
    lmb_fp   = results["eval_lmb"].frame_fp[:len(t_arr)]
    lmb_fn   = results["eval_lmb"].frame_fn[:len(t_arr)]
    fuse_fp  = results["eval_fusion"].frame_fp[:len(t_arr)]
    fuse_fn  = results["eval_fusion"].frame_fn[:len(t_arr)]

    ax.bar(x - w/2, lmb_fp,  w/2, color="blue",   alpha=0.5, label="LMB FP")
    ax.bar(x - w/2, lmb_fn,  w/2, bottom=lmb_fp,  color="cyan",   alpha=0.5, label="LMB FN")
    ax.bar(x + w/2, fuse_fp, w/2, color="red",    alpha=0.5, label="Fusion FP")
    ax.bar(x + w/2, fuse_fn, w/2, bottom=fuse_fp, color="orange", alpha=0.5, label="Fusion FN")

    if crossing_frame is not None and crossing_frame < len(t_arr):
        ax.axvline(crossing_frame, color="orange", lw=1.8, ls="--", alpha=0.85)

    ax.set_xlabel("Frame index")
    ax.set_ylabel("Count")
    ax.set_title("Per-frame FP / FN: LMB vs LMB+Camera Gate")
    ax.legend(fontsize=7, ncol=2); ax.grid(True, alpha=0.3)

    plt.suptitle("Phase 24 -- Radar + Camera Fusion Metrics", fontsize=12)
    plt.tight_layout()
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


def save_camgate_plot(results: dict, frames: list, crossing_frame, path: str):
    """
    Camera gate diagnostic plot (unique to Phase 24).
    Shows per-frame: tracks in FOV, camera detections, matches, and suppressions.
    """
    if not _MPL:
        return
    cg    = results["cam_gate"]
    t_arr = [f["t"] for f in frames]
    N     = len(t_arr)

    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)

    # Row 0: tracks in FOV vs matched vs suppressed
    ax = axes[0]
    x  = np.arange(N)
    w  = 0.28
    n_fov  = cg.diag_n_in_fov[:N]
    n_mat  = cg.diag_n_matched[:N]
    n_sup  = cg.diag_n_suppressed[:N]

    ax.bar(x - w, n_fov, w, color="steelblue", alpha=0.7, label="Tracks in FOV")
    ax.bar(x,     n_mat, w, color="green",     alpha=0.7, label="Matched to camera det")
    ax.bar(x + w, n_sup, w, color="red",       alpha=0.7, label="Suppressed by gate")

    if crossing_frame is not None and crossing_frame < N:
        ax.axvline(crossing_frame, color="orange", lw=1.8, ls="--",
                   alpha=0.85, label=f"Crossing frame {crossing_frame}")

    ax.set_ylabel("Track count")
    ax.set_title("Camera Gate: Tracks in FOV, Matched, Suppressed")
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

    # Row 1: camera detections (GT + FA) vs matched
    ax = axes[1]
    n_dets = cg.diag_n_dets[:N]
    ax.bar(x - w/2, n_dets, w, color="purple",  alpha=0.6, label="Camera detections (GT sim + FA)")
    ax.bar(x + w/2, n_mat,  w, color="green",   alpha=0.6, label="Camera-matched tracks")

    if crossing_frame is not None and crossing_frame < N:
        ax.axvline(crossing_frame, color="orange", lw=1.8, ls="--", alpha=0.85)

    ax.set_xlabel("Frame index")
    ax.set_ylabel("Count")
    ax.set_title(f"Camera Detections per Frame  "
                 f"(P_detect={P_CAM_DETECT:.2f}, sigma={CAM_SIGMA_PX}px, "
                 f"FA~Poisson({CAM_LAMBDA_FA}))")
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

    plt.suptitle("Phase 24 -- Camera Gate Diagnostic", fontsize=12)
    plt.tight_layout()
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


# ===========================================================================
# Main
# ===========================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Phase 24 -- Radar + Camera Fusion (LMB + Camera Gate)"
    )
    parser.add_argument("--dataroot",  default=None,
                        help="Path to nuScenes dataset root")
    parser.add_argument("--version",   default="v1.0-mini",
                        choices=["v1.0-mini", "v1.0-trainval"])
    parser.add_argument("--scene",     type=int, default=0,
                        help="Scene index (0-based) within the split")
    parser.add_argument("--synthetic", action="store_true",
                        help="Use synthetic crossing scene (no dataset required)")
    parser.add_argument("--seed",      type=int, default=42,
                        help="RNG seed for synthetic/camera simulation")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)

    # ------------------------------------------------------------------
    # Load frames
    # ------------------------------------------------------------------
    if args.synthetic or args.dataroot is None:
        print("Running Phase 24 -- SYNTHETIC crossing scenario")
        print(f"  n_frames=30, dt=0.25s, seed={args.seed}")
        frames    = make_crossing_scene(n_frames=30, dt=0.25, rng=rng)
        synthetic = True
        nusc      = None
        # Crossing event: crossing_A and crossing_B meet near (0,0) at t~4s
        # dt=0.25 -> frame 16 (0-indexed)
        crossing_frame = 16
    else:
        print(f"Running Phase 24 -- nuScenes {args.version} scene {args.scene}")
        print(f"  dataroot: {args.dataroot}")
        try:
            from nuscenes.nuscenes import NuScenes
            nusc = NuScenes(version=args.version, dataroot=args.dataroot, verbose=False)
        except ImportError:
            print("ERROR: nuscenes-devkit not installed. Run: pip install nuscenes-devkit")
            sys.exit(1)
        frames    = build_nuscenes_frames(nusc, scene_idx=args.scene)
        synthetic = False
        crossing_frame = None   # no defined crossing in real data

    print(f"  Loaded {len(frames)} frames.")

    # ------------------------------------------------------------------
    # Run LMB + camera fusion
    # ------------------------------------------------------------------
    print("\nRunning LMB + Camera Gate fusion ...")
    results = run_lmb_camera_fusion(
        frames,
        xyz_key="xyz_w_all",
        vel_key="vel_w_all",
        nusc=nusc,
        synthetic=synthetic,
        rng=np.random.default_rng(args.seed + 1),
    )

    # ------------------------------------------------------------------
    # Print comparison table
    # ------------------------------------------------------------------
    sl = results["eval_lmb"].summary()
    sf = results["eval_fusion"].summary()

    print("\n" + "=" * 60)
    print(f"{'Metric':<12} | {'LMB-only':>10} | {'LMB+Camera':>10} | {'Delta':>8}")
    print("-" * 60)
    for key in ("MOTA", "MOTP", "FP", "FN", "IDSW", "GT"):
        v1 = sl[key]
        v2 = sf[key]
        delta = v2 - v1 if isinstance(v1, (int, float)) else "N/A"
        if isinstance(v1, float):
            print(f"{key:<12} | {v1:>10.3f} | {v2:>10.3f} | {delta:>+8.3f}")
        else:
            print(f"{key:<12} | {v1:>10} | {v2:>10} | {delta:>+8}")
    print("=" * 60)

    # ------------------------------------------------------------------
    # Save plots
    # ------------------------------------------------------------------
    out_dir = os.path.dirname(__file__) if os.path.dirname(__file__) else "."
    bev_path    = os.path.join(out_dir, "nuscenes_rcfusion_bev.png")
    met_path    = os.path.join(out_dir, "nuscenes_rcfusion_metrics.png")
    gate_path   = os.path.join(out_dir, "nuscenes_rcfusion_camgate.png")

    print("\nSaving plots ...")
    save_bev_plot(results, frames, crossing_frame, bev_path, synthetic=synthetic)
    save_metrics_plot(results, frames, crossing_frame, met_path)
    save_camgate_plot(results, frames, crossing_frame, gate_path)

    print("\nDone.")
    print(f"  LMB-only  : MOTA={sl['MOTA']:.3f} FP={sl['FP']} FN={sl['FN']} IDSW={sl['IDSW']}")
    print(f"  LMB+Camera: MOTA={sf['MOTA']:.3f} FP={sf['FP']} FN={sf['FN']} IDSW={sf['IDSW']}")
    delta_fp = sf["FP"] - sl["FP"]
    print(f"  Camera gate FP delta: {delta_fp:+d}  ({delta_fp/max(sl['FP'],1)*100:+.1f}%)")


if __name__ == "__main__":
    main()
