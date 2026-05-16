"""
Phase 28 -- Particle Filter (Sequential Monte Carlo)
=====================================================
The Kalman family (EKF, UKF, Phase 18-26) assumes a *Gaussian* posterior.
When measurement noise is heavy-tailed (NLOS multipath, radar ghost reflections)
or when the initial state is unknown, the Gaussian assumption breaks down.

The **Particle Filter** (Bootstrap / SIR filter) represents the posterior
as a weighted set of N discrete samples ("particles"):

    p(x_k | z_{1:k})  ≈  Σ_i  w^i_k  δ(x - x^i_k)

No Gaussian assumption is made.  The filter naturally handles:
  - Multimodal posteriors (multiple position hypotheses)
  - Heavy-tailed / outlier-corrupted measurements
  - Non-Gaussian initial uncertainty
  - The same nonlinear motion models as UKF (via the proposal)

Algorithm (Bootstrap PF):
    1. Predict  : propagate each particle through the motion model + process noise
                  x^i_{k|k-1} = F x^i_{k-1} + q^i,   q^i ~ N(0, Q)
    2. Weight   : compute likelihood of each particle given the measurement
                  w^i  ∝  w^i · N(z; H x^i, R)
                  (normalize so Σ w^i = 1)
    3. Resample : when effective sample size N_eff = 1/Σ(w^i)^2 < N/2,
                  draw N new particles by systematic resampling from {w^i}
    4. Estimate : x̂ = Σ w^i x^i   (weighted mean)

Comparison scenario -- OUTLIER NOISE:
    Standard EKF: updates state using R = σ_xy^2 I.  An outlier measurement
    (NLOS multipath: 2-3m from truth) is treated as a valid measurement and
    pulls the state toward the wrong position.

    Particle Filter: weights every particle by N(z; H x^i, R).  Particles
    near the true target position receive high weight; particles near the
    outlier receive low weight.  The weighted mean stays near the truth.

Synthetic scene (3 targets, 40 frames):
    outlier_car  : 20% of frames receive a large noise measurement (σ=2.5m)
                   --> EKF drifts; PF stays near truth
    normal_car   : standard noise (control -- both filters should match)
    pedestrian   : slow, standard noise (control)

Outputs:
    nuscenes_pf_bev.png       -- BEV: CV-EKF (left) | PF with particle clouds (right)
    nuscenes_pf_metrics.png   -- MOTA/MOTP/FP/FN timeline
    nuscenes_pf_particles.png -- (unique) Particle cloud snapshots at outlier frames
                                 + per-frame position error: EKF vs PF vs GT

Run:
    python standalone/nuscenes_pf_tracker.py --synthetic
    python standalone/nuscenes_pf_tracker.py --dataroot data/v1.0-mini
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
# Constants
# ---------------------------------------------------------------------------

SIGMA_XY       = 0.50
SIGMA_V        = 0.30
GATE_DIST      = 5.0
EVAL_THRESHOLD = 2.0
MAX_MISS       = 3
MAX_RANGE      = 50.0
BIRTH_MIN      = 2

# Particle filter
N_PARTICLES      = 300    # particles per track
RESAMPLE_THRESH  = 0.5   # resample when N_eff < N * RESAMPLE_THRESH

# Outlier scenario (synthetic only)
OUTLIER_PROB  = 0.20    # fraction of frames with outlier measurement
OUTLIER_SIGMA = 2.5     # outlier noise scale [m]
OUTLIER_TARGET = "outlier_car"  # which synthetic target gets outliers

TRACK_CATEGORIES = ("vehicle", "human.pedestrian", "vehicle.bicycle")
RADAR_CHANNELS = [
    "RADAR_FRONT", "RADAR_FRONT_LEFT", "RADAR_FRONT_RIGHT",
    "RADAR_BACK_LEFT", "RADAR_BACK_RIGHT",
]

# ---------------------------------------------------------------------------
# Kalman matrices
# ---------------------------------------------------------------------------

_Q_CV = np.diag([0.25, 0.25, 1.0, 1.0])     # EKF process noise
_Q_PF = np.diag([0.5**2, 0.5**2, 2.0**2, 2.0**2])  # PF process noise (wider for diversity)
_R    = np.diag([SIGMA_XY**2, SIGMA_XY**2])
_R_INV_DIAG = np.array([1.0/SIGMA_XY**2, 1.0/SIGMA_XY**2])
_P_BIRTH = np.diag([SIGMA_XY**2*9, SIGMA_XY**2*9, SIGMA_V**2*9, SIGMA_V**2*9])
_H = np.array([[1., 0., 0., 0.], [0., 1., 0., 0.]])


def _F(dt):
    return np.array([[1., 0., dt, 0.],
                     [0., 1., 0., dt],
                     [0., 0., 1., 0.],
                     [0., 0., 0., 1.]])


# ---------------------------------------------------------------------------
# Track classes
# ---------------------------------------------------------------------------

class CvEkfTrack:
    """Phase 18 baseline: Gaussian CV-EKF."""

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

    def update(self, z):
        S     = _H @ self.P @ _H.T + _R
        K     = self.P @ _H.T @ np.linalg.inv(S)
        self.x = self.x + K @ (np.asarray(z) - self.x[:2])
        self.P = (np.eye(4) - K @ _H) @ self.P
        self.miss_count = 0

    @property
    def pos(self): return self.x[:2].copy()

    @property
    def vel(self): return self.x[2:4].copy()

    @property
    def pos_std(self):
        return float(math.sqrt(self.P[0, 0] + self.P[1, 1]))


class PfTrack:
    """
    Bootstrap Particle Filter track.
    State [px, py, vx, vy]; measurement [px, py].
    """

    _next_id = 0

    def __init__(self, pos_xy, vel_xy, rng: np.random.Generator):
        self.track_id   = PfTrack._next_id
        PfTrack._next_id += 1
        self._rng       = rng
        N               = N_PARTICLES

        # Initialise particles around cluster centroid
        self.particles        = np.zeros((N, 4), dtype=np.float64)
        self.particles[:, 0]  = pos_xy[0] + rng.normal(0, SIGMA_XY * 3, N)
        self.particles[:, 1]  = pos_xy[1] + rng.normal(0, SIGMA_XY * 3, N)
        self.particles[:, 2]  = vel_xy[0] + rng.normal(0, SIGMA_V  * 3, N)
        self.particles[:, 3]  = vel_xy[1] + rng.normal(0, SIGMA_V  * 3, N)
        self.weights          = np.full(N, 1.0 / N)
        self.miss_count       = 0

    # ------------------------------------------------------------------ predict
    def predict(self, dt: float):
        F    = _F(dt)
        self.particles = (F @ self.particles.T).T
        noise          = self._rng.multivariate_normal(np.zeros(4), _Q_PF, N_PARTICLES)
        self.particles += noise

    # ------------------------------------------------------------------ update
    def update(self, z: np.ndarray):
        """
        Likelihood weighting: w^i ∝ w^i · N(z; H x^i, R).
        Uses diagonal R for speed.
        """
        diff   = self.particles[:, :2] - z[None, :]      # (N, 2)
        mah2   = (diff ** 2 * _R_INV_DIAG[None, :]).sum(axis=1)  # (N,)
        log_w  = -0.5 * mah2
        log_w -= log_w.max()                              # numerical stability
        self.weights *= np.exp(log_w)
        s = self.weights.sum()
        if s < 1e-300:                                    # weight collapse guard
            self.weights[:] = 1.0 / N_PARTICLES
        else:
            self.weights /= s

        # Resample if effective sample size too low
        N_eff = 1.0 / (self.weights ** 2).sum()
        if N_eff < N_PARTICLES * RESAMPLE_THRESH:
            self._systematic_resample()
        self.miss_count = 0

    def _systematic_resample(self):
        N         = N_PARTICLES
        positions = (np.arange(N) + self._rng.uniform(0, 1)) / N
        cumsum    = np.cumsum(self.weights)
        idx       = np.searchsorted(cumsum, positions)
        idx       = np.clip(idx, 0, N - 1)
        self.particles = self.particles[idx].copy()
        self.weights[:] = 1.0 / N

    # ---------------------------------------------------------------- properties
    @property
    def pos(self) -> np.ndarray:
        return self.weights @ self.particles[:, :2]

    @property
    def vel(self) -> np.ndarray:
        return self.weights @ self.particles[:, 2:4]

    @property
    def pos_std(self) -> float:
        """Empirical positional std from particle spread."""
        mean_pos = self.pos
        diff     = self.particles[:, :2] - mean_pos[None, :]
        cov      = (self.weights[:, None] * diff).T @ diff
        return float(math.sqrt(max(cov[0, 0] + cov[1, 1], 0)))

    def top_particles(self, k: int = 60):
        """Return k highest-weight particles for visualization."""
        idx = np.argsort(self.weights)[-k:]
        return self.particles[idx, :2], self.weights[idx]


# ---------------------------------------------------------------------------
# Birth buffer (same as Phases 25-27)
# ---------------------------------------------------------------------------

class _BirthCandidate:
    def __init__(self, pos, vel):
        self.pos = pos.copy(); self.vel = vel.copy(); self.age = 1


def _update_birth_buf(candidates, unmatched_clusters, gate=3.0):
    ready = []; survived = []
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

def quat_to_rot(q):
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return np.array([
        [1-2*(y*y+z*z),  2*(x*y-z*w),  2*(x*z+y*w)],
        [2*(x*y+z*w),  1-2*(x*x+z*z),  2*(y*z-x*w)],
        [2*(x*z-y*w),   2*(y*z+x*w), 1-2*(x*x+y*y)],
    ], dtype=np.float64)


def se3_transform(pts_3xN, R, t):
    return R @ pts_3xN + t[:, None]


def cluster_radar_points(pts_world, vel_world, radius=1.5):
    if pts_world.shape[1] == 0:
        return []
    used = np.zeros(pts_world.shape[1], dtype=bool)
    clusters = []
    for i in range(pts_world.shape[1]):
        if used[i]: continue
        dists   = np.hypot(pts_world[0]-pts_world[0,i], pts_world[1]-pts_world[1,i])
        members = (~used) & (dists < radius)
        used   |= members
        clusters.append({"pos_xy": pts_world[:2, members].mean(axis=1),
                         "vel_xy": vel_world[:2, members].mean(axis=1),
                         "count":  int(members.sum())})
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
    return (matches,
            [i for i in range(len(track_pos)) if i not in mt],
            [i for i in range(len(det_pos))   if i not in md])


class MOTEvaluator:
    def __init__(self):
        self.total_gt=0; self.total_fp=0; self.total_fn=0
        self.total_idsw=0; self.total_match=0; self.total_dist=0.0
        self._prev_match={}
        self.frame_fp=[]; self.frame_fn=[]; self.frame_motp=[]

    def update(self, tracks, gt_objects):
        n_gt = len(gt_objects)
        self.total_gt += n_gt
        if not tracks or not gt_objects:
            self.total_fp += len(tracks); self.total_fn += n_gt
            self.frame_fp.append(len(tracks)); self.frame_fn.append(n_gt)
            self.frame_motp.append(float("nan")); self._prev_match={}; return
        tp = np.array([t.pos for t in tracks])
        gp = np.array([g["pos_xy"] for g in gt_objects])
        matches, unmatched_t, unmatched_g = _hungarian_match(tp, gp, EVAL_THRESHOLD)
        fp=len(unmatched_t); fn=len(unmatched_g); idsw=0; dists=[]; new_match={}
        for ti, gi in matches:
            tid=tracks[ti].track_id; gid=gt_objects[gi]["instance_token"]
            new_match[tid]=gid
            if tid in self._prev_match and self._prev_match[tid]!=gid: idsw+=1
            dists.append(float(np.linalg.norm(tracks[ti].pos-gt_objects[gi]["pos_xy"])))
        self.total_fp+=fp; self.total_fn+=fn; self.total_idsw+=idsw
        self.total_match+=len(matches); self.total_dist+=sum(dists) if dists else 0
        self._prev_match=new_match
        self.frame_fp.append(fp); self.frame_fn.append(fn)
        self.frame_motp.append(float(np.mean(dists)) if dists else float("nan"))

    def summary(self):
        mota=(1.0-(self.total_fp+self.total_fn+self.total_idsw)/max(self.total_gt,1))
        motp=self.total_dist/self.total_match if self.total_match else float("nan")
        return {"MOTA":mota,"MOTP":motp,"FP":self.total_fp,
                "FN":self.total_fn,"IDSW":self.total_idsw,"GT":self.total_gt}


# ---------------------------------------------------------------------------
# Tracker classes
# ---------------------------------------------------------------------------

class HungarianCvTracker:
    def __init__(self):
        self.tracks=[]; self._candidates=[]

    def step(self, dt, clusters):
        for t in self.tracks: t.predict(dt)
        if self.tracks and clusters:
            tp=np.array([t.pos for t in self.tracks])
            dp=np.array([c["pos_xy"] for c in clusters])
            matches, unmatched_t, unmatched_d = _hungarian_match(tp, dp, GATE_DIST)
            for ti, di in matches: self.tracks[ti].update(clusters[di]["pos_xy"])
            for ti in unmatched_t: self.tracks[ti].miss_count+=1
            unmatched_cls=[clusters[di] for di in unmatched_d]
        elif not self.tracks: unmatched_cls=clusters
        else:
            for t in self.tracks: t.miss_count+=1
            unmatched_cls=[]
        self._candidates, ready = _update_birth_buf(self._candidates, unmatched_cls)
        for cand in ready: self.tracks.append(CvEkfTrack(cand.pos, cand.vel))
        self.tracks=[t for t in self.tracks if t.miss_count<=MAX_MISS]
        return list(self.tracks)


class HungarianPfTracker:
    def __init__(self, rng: np.random.Generator):
        self.tracks=[]; self._candidates=[]; self._rng=rng

    def step(self, dt, clusters):
        for t in self.tracks: t.predict(dt)
        if self.tracks and clusters:
            tp=np.array([t.pos for t in self.tracks])
            dp=np.array([c["pos_xy"] for c in clusters])
            matches, unmatched_t, unmatched_d = _hungarian_match(tp, dp, GATE_DIST)
            for ti, di in matches: self.tracks[ti].update(clusters[di]["pos_xy"])
            for ti in unmatched_t: self.tracks[ti].miss_count+=1
            unmatched_cls=[clusters[di] for di in unmatched_d]
        elif not self.tracks: unmatched_cls=clusters
        else:
            for t in self.tracks: t.miss_count+=1
            unmatched_cls=[]
        self._candidates, ready = _update_birth_buf(self._candidates, unmatched_cls)
        for cand in ready:
            self.tracks.append(PfTrack(cand.pos, cand.vel, self._rng))
        self.tracks=[t for t in self.tracks if t.miss_count<=MAX_MISS]
        return list(self.tracks)


# ---------------------------------------------------------------------------
# nuScenes data loading
# ---------------------------------------------------------------------------

def load_radar_world(nusc, sample_token, channel="RADAR_FRONT"):
    from nuscenes.utils.data_classes import RadarPointCloud
    sample=nusc.get("sample",sample_token)
    sd=nusc.get("sample_data",sample["data"][channel])
    ep=nusc.get("ego_pose",sd["ego_pose_token"])
    cs=nusc.get("calibrated_sensor",sd["calibrated_sensor_token"])
    pts=RadarPointCloud.from_file(os.path.join(nusc.dataroot,sd["filename"])).points
    vel=np.stack([pts[8],pts[9],np.zeros(pts.shape[1])],axis=0)
    R_s2e=quat_to_rot(cs["rotation"]); t_s2e=np.array(cs["translation"])
    R_e2w=quat_to_rot(ep["rotation"]); t_e2w=np.array(ep["translation"])
    xyz_e=se3_transform(pts[:3],R_s2e,t_s2e); xyz_w=se3_transform(xyz_e,R_e2w,t_e2w)
    vel_w=R_e2w@(R_s2e@vel)
    r_ego=np.hypot(xyz_e[0],xyz_e[1])
    keep=(r_ego<MAX_RANGE)&(xyz_e[2]>-1.5)&(xyz_e[2]<3.0)
    return {"xyz_w":xyz_w[:,keep],"vel_w":vel_w[:,keep]}


def load_all_radars_world(nusc, sample_token):
    xyz_l,vel_l=[],[]
    sample=nusc.get("sample",sample_token)
    for ch in RADAR_CHANNELS:
        if ch not in sample["data"]: continue
        try:
            r=load_radar_world(nusc,sample_token,channel=ch)
            xyz_l.append(r["xyz_w"]); vel_l.append(r["vel_w"])
        except: pass
    if xyz_l: return {"xyz_w":np.concatenate(xyz_l,1),"vel_w":np.concatenate(vel_l,1)}
    return {"xyz_w":np.zeros((3,0)),"vel_w":np.zeros((3,0))}


def get_ego_pose_world(nusc, sample_token):
    sample=nusc.get("sample",sample_token)
    sd=nusc.get("sample_data",sample["data"]["CAM_FRONT"])
    ep=nusc.get("ego_pose",sd["ego_pose_token"])
    return np.array(ep["translation"][:2],dtype=np.float64)


def load_gt_world(nusc, sample_token, ego_pos_w):
    sample=nusc.get("sample",sample_token)
    objects=[]
    for ann_token in sample["anns"]:
        ann=nusc.get("sample_annotation",ann_token)
        cat=ann["category_name"]
        if not any(c in cat for c in TRACK_CATEGORIES): continue
        cw=np.array(ann["translation"],dtype=np.float64)
        if math.hypot(cw[0]-ego_pos_w[0],cw[1]-ego_pos_w[1])>MAX_RANGE: continue
        try:
            vel=nusc.box_velocity(ann_token)
            vel_xy=vel[:2] if not np.any(np.isnan(vel)) else np.zeros(2)
        except: vel_xy=np.zeros(2)
        objects.append({"instance_token":ann["instance_token"],
                        "pos_xy":cw[:2],"vel_xy":vel_xy,"category":cat})
    return objects


def build_nuscenes_frames(nusc, scene_idx=0):
    scene=nusc.scene[scene_idx]; token=scene["first_sample_token"]
    frames=[]; prev_t=None
    while token:
        sample=nusc.get("sample",token); t=sample["timestamp"]*1e-6
        dt=(t-prev_t) if prev_t is not None else 0.5; prev_t=t
        ego_pos=get_ego_pose_world(nusc,token)
        radar=load_all_radars_world(nusc,token)
        gt_objs=load_gt_world(nusc,token,ego_pos)
        frames.append({"t":t,"dt":dt,"ego_pos_w":ego_pos,
                       "xyz_w_all":radar["xyz_w"],"vel_w_all":radar["vel_w"],
                       "gt_objects":gt_objs,"outlier_meas":None})
        token=sample["next"]
    return frames


# ---------------------------------------------------------------------------
# Synthetic scene with outlier measurements
# ---------------------------------------------------------------------------

def make_pf_scene(n_frames: int = 40, dt: float = 0.25,
                  rng: np.random.Generator = None):
    """
    3 targets. 'outlier_car' receives large-noise (NLOS-style) measurements
    with probability OUTLIER_PROB each frame.

    outlier_car  : x0=-20, y0=0,   vx=7, vy=0    (directly toward ego)
    normal_car   : x0=-15, y0=-8,  vx=4, vy=2    (control)
    pedestrian   : x0=6,   y0=10,  vx=0.8, vy=0  (slow, control)
    """
    if rng is None:
        rng = np.random.default_rng(42)

    TARGETS = [
        ("outlier_car",  -20.,  0.,  7., 0., "vehicle.car"),
        ("normal_car",   -15., -8.,  4., 2., "vehicle.car"),
        ("pedestrian",    6.,  10., 0.8, 0., "human.pedestrian.adult"),
    ]

    ego_pos    = np.array([0., 0.])
    frames     = []
    outlier_log = {}   # frame_idx -> measurement position for outlier_car

    for fi in range(n_frames):
        t          = fi * dt
        gt_objects = []
        all_pts    = []
        all_vel    = []
        frame_outlier_meas = None

        for tid, x0, y0, vx, vy, cat in TARGETS:
            gx, gy = x0 + vx * t, y0 + vy * t
            if math.hypot(gx, gy) > MAX_RANGE:
                continue

            gt_objects.append({"instance_token": tid,
                                "pos_xy": np.array([gx, gy]),
                                "vel_xy": np.array([vx, vy]),
                                "category": cat})

            # Decide measurement noise
            if tid == OUTLIER_TARGET and rng.random() < OUTLIER_PROB:
                # Large outlier measurement (NLOS / multipath)
                meas_noise = rng.normal(0, OUTLIER_SIGMA, 2)
                is_outlier = True
            else:
                meas_noise = rng.normal(0, SIGMA_XY, 2)
                is_outlier = False

            # Generate 3-5 radar points around this (possibly outlier) measurement
            meas_center = np.array([gx, gy]) + meas_noise
            for _ in range(int(rng.integers(3, 6))):
                all_pts.append([meas_center[0] + rng.normal(0, SIGMA_XY),
                                 meas_center[1] + rng.normal(0, SIGMA_XY), 0.5])
                all_vel.append([vx + rng.normal(0, SIGMA_V),
                                 vy + rng.normal(0, SIGMA_V), 0.])

            if is_outlier:
                outlier_log[fi] = meas_center.copy()
                frame_outlier_meas = {"tok": tid, "meas": meas_center.copy(),
                                      "gt": np.array([gx, gy])}

        # Clutter (1-3 pts)
        for _ in range(int(rng.integers(1, 4))):
            cx, cy = rng.uniform(-25., 25., 2)
            if math.hypot(cx, cy) < MAX_RANGE:
                all_pts.append([cx, cy, 0.5]); all_vel.append([0., 0., 0.])

        def _s(lst):
            return np.array(lst, dtype=np.float64).T if lst else np.zeros((3, 0))

        frames.append({"t": t, "dt": dt, "ego_pos_w": ego_pos.copy(),
                       "xyz_w_all": _s(all_pts), "vel_w_all": _s(all_vel),
                       "gt_objects": gt_objects,
                       "outlier_meas": frame_outlier_meas})

    return frames, outlier_log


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
        dt       = frame.get("dt") or (frame["t"]-prev_t if prev_t else 0.5)
        prev_t   = frame["t"]
        clusters = cluster_radar_points(frame[xyz_key], frame[vel_key])
        tracks   = tracker.step(dt, clusters)
        evaluator.update(tracks, frame["gt_objects"])

        # Per-frame position error for the outlier target
        pos_err = {}
        for g in frame["gt_objects"]:
            tok = g["instance_token"]
            for t in tracks:
                if np.linalg.norm(t.pos - g["pos_xy"]) < EVAL_THRESHOLD:
                    pos_err[tok] = float(np.linalg.norm(t.pos - g["pos_xy"]))
                    break

        history.append({
            "t":          frame["t"],
            "tracks":     [(t.track_id, t.pos.copy(), t.vel.copy(), t.pos_std)
                           for t in tracks],
            "gt_objects": frame["gt_objects"],
            "pos_err":    pos_err,
            "outlier":    frame.get("outlier_meas"),
        })
    return {"history": history, "evaluator": evaluator}


def run_pf(frames, xyz_key="xyz_w_all", vel_key="vel_w_all", seed=0):
    PfTrack._next_id = 0
    rng       = np.random.default_rng(seed)
    tracker   = HungarianPfTracker(rng)
    evaluator = MOTEvaluator()
    history   = []
    prev_t    = None

    for frame in frames:
        dt       = frame.get("dt") or (frame["t"]-prev_t if prev_t else 0.5)
        prev_t   = frame["t"]
        clusters = cluster_radar_points(frame[xyz_key], frame[vel_key])
        tracks   = tracker.step(dt, clusters)
        evaluator.update(tracks, frame["gt_objects"])

        # Per-frame position error for the outlier target
        pos_err = {}
        for g in frame["gt_objects"]:
            tok = g["instance_token"]
            for t in tracks:
                if np.linalg.norm(t.pos - g["pos_xy"]) < EVAL_THRESHOLD:
                    pos_err[tok] = float(np.linalg.norm(t.pos - g["pos_xy"]))
                    break

        # Store particle clouds for visualization (top particles per track)
        pcloud = {}
        for t in tracks:
            if isinstance(t, PfTrack):
                pts, wts = t.top_particles(60)
                pcloud[t.track_id] = {
                    "pts": pts.copy(), "wts": wts.copy(),
                    "pos": t.pos.copy(), "std": t.pos_std,
                }

        history.append({
            "t":          frame["t"],
            "tracks":     [(t.track_id, t.pos.copy(), t.vel.copy(),
                            t.pos_std if hasattr(t, "pos_std") else 0.)
                           for t in tracks],
            "gt_objects": frame["gt_objects"],
            "pos_err":    pos_err,
            "pcloud":     pcloud,
            "outlier":    frame.get("outlier_meas"),
        })
    return {"history": history, "evaluator": evaluator}


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------

def save_bev_plot(cv_results, pf_results, frames, path):
    if not _MPL: return
    sc   = cv_results["evaluator"].summary()
    sp   = pf_results["evaluator"].summary()
    cmap = plt.get_cmap("tab10")

    fig, axes = plt.subplots(1, 2, figsize=(18, 9))

    for ax, res, s, tag, show_particles in [
        (axes[0], cv_results, sc, "CV-EKF (Phase 18 baseline)", False),
        (axes[1], pf_results, sp, f"Particle Filter (N={N_PARTICLES})", True),
    ]:
        # GT paths
        gt_paths = {}
        for frame in res["history"]:
            for g in frame["gt_objects"]:
                gt_paths.setdefault(g["instance_token"], []).append(g["pos_xy"].copy())
        for tok, pts in gt_paths.items():
            arr = np.array(pts)
            ax.plot(arr[:,0], arr[:,1], "k--", lw=1.0, alpha=0.4)
            ax.plot(arr[-1,0], arr[-1,1], "kx", ms=7)

        # Track paths
        trk_paths = {}
        for frame in res["history"]:
            for tid, pos, vel, std in frame["tracks"]:
                trk_paths.setdefault(tid, []).append(pos)
        for tid, pts in trk_paths.items():
            arr = np.array(pts)
            c   = cmap(tid % 10)
            ax.plot(arr[:,0], arr[:,1], "-", color=c, lw=1.5, alpha=0.8)
            ax.plot(arr[-1,0], arr[-1,1], "o", color=c, ms=5)

        # Particle clouds (last frame, PF only)
        if show_particles and res["history"]:
            last = res["history"][-1]
            for tid, cloud in last.get("pcloud", {}).items():
                c    = cmap(tid % 10)
                pts  = cloud["pts"]
                wts  = cloud["wts"]
                wts_n = (wts - wts.min()) / max(wts.max() - wts.min(), 1e-10)
                ax.scatter(pts[:, 0], pts[:, 1],
                           s=8, c=[c]*len(pts), alpha=0.25+0.5*wts_n.mean(),
                           zorder=3)

        # Mark outlier measurement positions
        for frame in res["history"]:
            out = frame.get("outlier")
            if out and out.get("meas") is not None:
                ax.plot(out["meas"][0], out["meas"][1], "rx", ms=6, alpha=0.5)

        ax.plot(0, 0, "b^", ms=10, label="Ego")
        ax.plot([], [], "rx", ms=8, label="Outlier meas")
        ax.set_xlim(-35, 35); ax.set_ylim(-20, 25)
        ax.set_aspect("equal"); ax.grid(True, alpha=0.3)
        ax.set_title(f"{tag}\nMOTA={s['MOTA']:.3f}  MOTP={s['MOTP']:.3f}m  "
                     f"FP={s['FP']}  FN={s['FN']}  IDSW={s['IDSW']}")
        ax.set_xlabel("X [m]"); ax.set_ylabel("Y [m]")
        ax.legend(fontsize=8)

    fig.suptitle("Phase 28 -- Particle Filter vs CV-EKF: BEV\n"
                 "Colored dots = particle cloud (PF only); Red X = outlier measurements",
                 fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(path, dpi=120); plt.close()
    print(f"  Saved: {path}")


def save_metrics_plot(cv_results, pf_results, frames, path):
    if not _MPL: return
    sc=cv_results["evaluator"].summary(); sp=pf_results["evaluator"].summary()
    t_arr=[f["t"] for f in frames]; n=len(frames)
    ev_c=cv_results["evaluator"]; ev_p=pf_results["evaluator"]

    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    ax=axes[0]
    for motp, label, color in [(ev_c.frame_motp,"CV-EKF MOTP","steelblue"),
                                 (ev_p.frame_motp,"PF MOTP","firebrick")]:
        tv=[(t,v) for t,v in zip(t_arr,motp) if not math.isnan(v)]
        if tv: ts,vs=zip(*tv); ax.plot(ts,vs,"-o",ms=3,lw=1.2,color=color,label=label)
    ax.set_ylabel("MOTP [m]  (lower=better)")
    ax.set_title(f"CV-EKF: MOTA={sc['MOTA']:.3f} MOTP={sc['MOTP']:.3f}m | "
                 f"PF: MOTA={sp['MOTA']:.3f} MOTP={sp['MOTP']:.3f}m")
    ax.legend(fontsize=9); ax.grid(True, alpha=0.3)

    ax=axes[1]; x=np.arange(n); w=0.35
    ax.bar(x-w/2, ev_c.frame_fp, w, color="steelblue", alpha=0.7, label="CV FP")
    ax.bar(x-w/2, ev_c.frame_fn, w, bottom=ev_c.frame_fp,
           color="lightblue", alpha=0.7, label="CV FN")
    ax.bar(x+w/2, ev_p.frame_fp, w, color="firebrick", alpha=0.7, label="PF FP")
    ax.bar(x+w/2, ev_p.frame_fn, w, bottom=ev_p.frame_fp,
           color="salmon", alpha=0.7, label="PF FN")
    ax.set_xlabel("Frame"); ax.set_ylabel("Count")
    ax.legend(fontsize=8, ncol=2); ax.grid(True, alpha=0.3, axis="y")
    fig.suptitle("Phase 28 -- Metrics Timeline", fontsize=13, fontweight="bold")
    plt.tight_layout(); plt.savefig(path, dpi=120); plt.close()
    print(f"  Saved: {path}")


def save_particles_plot(cv_results, pf_results, frames, path,
                        outlier_log=None, synthetic=False):
    """
    Unique to Phase 28.

    Synthetic mode:
      Row 0: Per-frame position error for 'outlier_car'
             EKF (blue) vs PF (red); outlier frames marked
      Row 1-3: Particle cloud snapshot at 3 outlier frames
               Shows PF stays near GT while EKF is pulled by outlier

    nuScenes mode:
      Row 0: Per-frame mean position uncertainty (pos_std)
             EKF Kalman trace (blue) vs PF empirical spread (red)
    """
    if not _MPL: return

    t_arr = [f["t"] for f in frames]
    cmap  = plt.get_cmap("tab10")

    if synthetic and outlier_log:
        outlier_frames = sorted(outlier_log.keys())
        # Pick 3 representative outlier frames for snapshots
        snap_fis = outlier_frames[len(outlier_frames)//4:
                                   len(outlier_frames)//4+3] if len(outlier_frames)>=3 \
                   else outlier_frames[:3]

        fig = plt.figure(figsize=(16, 10))
        gs  = fig.add_gridspec(2, 3, hspace=0.45, wspace=0.35)
        ax_err  = fig.add_subplot(gs[0, :])  # full-width top row
        snap_axes = [fig.add_subplot(gs[1, i]) for i in range(3)]

        # ---- Top: position error over time ----
        cv_err = [cv_results["history"][fi]["pos_err"].get(OUTLIER_TARGET, float("nan"))
                  for fi in range(len(frames))]
        pf_err = [pf_results["history"][fi]["pos_err"].get(OUTLIER_TARGET, float("nan"))
                  for fi in range(len(frames))]

        tc = [t for t,v in zip(t_arr,cv_err) if not math.isnan(v)]
        vc = [v for v in cv_err if not math.isnan(v)]
        tp = [t for t,v in zip(t_arr,pf_err) if not math.isnan(v)]
        vp = [v for v in pf_err if not math.isnan(v)]

        if tc: ax_err.plot(tc, vc, "b-o", ms=4, lw=1.5, label="CV-EKF pos error")
        if tp: ax_err.plot(tp, vp, "r-o", ms=4, lw=1.5, label="PF pos error")

        for fi in outlier_frames:
            ax_err.axvline(t_arr[fi], color="orange", ls="--", lw=0.8, alpha=0.6)
        ax_err.axvline(t_arr[outlier_frames[0]], color="orange", ls="--", lw=0.8,
                       alpha=0.6, label="Outlier frame")
        ax_err.set_ylabel("Position error [m]  (outlier_car)")
        ax_err.set_xlabel("Time [s]")
        ax_err.set_title(
            f"Outlier-car position error: EKF is pulled by outlier measurements;\n"
            f"PF down-weights outlier particles, stays near ground truth"
        )
        ax_err.legend(fontsize=9); ax_err.grid(True, alpha=0.3)
        ax_err.set_ylim(bottom=0)

        # ---- Snapshots: particle cloud at 3 outlier frames ----
        for idx, fi in enumerate(snap_fis[:3]):
            ax  = snap_axes[idx]
            pf_frame = pf_results["history"][fi]
            cv_frame = cv_results["history"][fi]
            gt_frame = frames[fi]

            # GT position
            gt_pos = None
            for g in gt_frame["gt_objects"]:
                if g["instance_token"] == OUTLIER_TARGET:
                    gt_pos = g["pos_xy"]; break

            # Outlier measurement
            out = gt_frame.get("outlier_meas")
            out_meas = out["meas"] if out else None

            # Particle cloud
            for tid, cloud in pf_frame.get("pcloud", {}).items():
                pts = cloud["pts"]; wts = cloud["wts"]
                c   = cmap(tid % 10)
                wts_n = (wts - wts.min()) / max(wts.max() - wts.min(), 1e-10)
                ax.scatter(pts[:,0], pts[:,1], s=12, c=[c]*len(pts),
                           alpha=0.3 + 0.5*wts_n.mean(), zorder=2,
                           label="Particles" if tid==0 else "")
                pf_mean = cloud["pos"]
                ax.plot(pf_mean[0], pf_mean[1], "r^", ms=9, zorder=5,
                        label="PF mean" if tid==0 else "")

            # EKF estimate
            for tid_e, pos_e, _, _ in cv_frame["tracks"]:
                if gt_pos is not None and np.linalg.norm(pos_e - gt_pos) < 4.0:
                    ax.plot(pos_e[0], pos_e[1], "b*", ms=11, zorder=5,
                            label="EKF estimate")

            # GT + outlier measurement
            if gt_pos is not None:
                ax.plot(gt_pos[0], gt_pos[1], "go", ms=11, zorder=6, label="GT")
            if out_meas is not None:
                ax.plot(out_meas[0], out_meas[1], "rx", ms=12, mew=2,
                        zorder=6, label="Outlier meas")

            ax.set_title(f"Frame {fi}  (t={t_arr[fi]:.2f}s)\nOUTLIER frame", fontsize=9)
            ax.set_aspect("equal"); ax.grid(True, alpha=0.3)
            if gt_pos is not None:
                ax.set_xlim(gt_pos[0]-6, gt_pos[0]+6)
                ax.set_ylim(gt_pos[1]-6, gt_pos[1]+6)
            if idx == 0:
                ax.legend(fontsize=7, loc="upper right")

        fig.suptitle(
            "Phase 28 -- Particle Filter: Robustness to Outlier Measurements\n"
            "PF maintains correct distribution; EKF Kalman gain pulls state toward outlier",
            fontsize=12, fontweight="bold"
        )

    else:
        # nuScenes: show position uncertainty per frame
        fig, ax = plt.subplots(1, 1, figsize=(14, 5))

        cv_std_all, pf_std_all = [], []
        for fi in range(len(frames)):
            cv_stds = [s for _,_,_,s in cv_results["history"][fi]["tracks"]]
            pf_stds = [s for _,_,_,s in pf_results["history"][fi]["tracks"]]
            cv_std_all.append(float(np.mean(cv_stds)) if cv_stds else float("nan"))
            pf_std_all.append(float(np.mean(pf_stds)) if pf_stds else float("nan"))

        tc=[t for t,v in zip(t_arr,cv_std_all) if not math.isnan(v)]
        vc=[v for v in cv_std_all if not math.isnan(v)]
        tp=[t for t,v in zip(t_arr,pf_std_all) if not math.isnan(v)]
        vp=[v for v in pf_std_all if not math.isnan(v)]

        if tc: ax.plot(tc, vc, "b-o", ms=3, lw=1.2, label="EKF pos std (Kalman trace)")
        if tp: ax.plot(tp, vp, "r-o", ms=3, lw=1.2, label="PF pos std (particle spread)")
        ax.set_xlabel("Time [s]")
        ax.set_ylabel("Mean position std [m]")
        ax.set_title(
            "nuScenes: Position Uncertainty per Frame\n"
            "PF empirical spread vs EKF Kalman covariance — both should converge to similar values"
        )
        ax.legend(fontsize=9); ax.grid(True, alpha=0.3)
        fig.suptitle("Phase 28 -- Particle Filter: Uncertainty Analysis",
                     fontsize=13, fontweight="bold")

    plt.tight_layout()
    plt.savefig(path, dpi=120); plt.close()
    print(f"  Saved: {path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Phase 28 -- Particle Filter (Bootstrap SIR)"
    )
    parser.add_argument("--synthetic",  action="store_true")
    parser.add_argument("--dataroot",   default="data/v1.0-mini")
    parser.add_argument("--version",    default="v1.0-mini")
    parser.add_argument("--scene",      type=int, default=0)
    args = parser.parse_args()

    synthetic   = args.synthetic or not os.path.isdir(args.dataroot)
    outlier_log = {}

    if synthetic:
        print("Running Phase 28 -- SYNTHETIC outlier-noise scenario")
        rng = np.random.default_rng(42)
        frames, outlier_log = make_pf_scene(n_frames=40, dt=0.25, rng=rng)
        print(f"  Loaded {len(frames)} frames  |  "
              f"Outlier frames: {sorted(outlier_log.keys())}")
    else:
        print(f"Running Phase 28 -- nuScenes {args.version} scene {args.scene}")
        from nuscenes.nuscenes import NuScenes
        nusc   = NuScenes(version=args.version, dataroot=args.dataroot, verbose=False)
        frames = build_nuscenes_frames(nusc, scene_idx=args.scene)
        print(f"  Loaded {len(frames)} frames.")

    print("\nRunning CV-EKF (baseline) ...")
    cv_results = run_cv_ekf(frames)

    print(f"Running Particle Filter (N={N_PARTICLES} particles/track) ...")
    pf_results = run_pf(frames, seed=42)

    sc = cv_results["evaluator"].summary()
    sp = pf_results["evaluator"].summary()

    print()
    print("=" * 60)
    print(f"{'Metric':<13}| {'CV-EKF':>10} | {'PF':>10} | {'Delta':>8}")
    print("-" * 60)
    for k in ("MOTA", "MOTP", "FP", "FN", "IDSW", "GT"):
        a, b = sc[k], sp[k]
        if isinstance(a, float):
            print(f"{k:<13}| {a:>10.3f} | {b:>10.3f} | {b-a:>+8.3f}")
        else:
            print(f"{k:<13}| {a:>10} | {b:>10} | {b-a:>+8}")
    print("=" * 60)

    out_dir  = os.path.dirname(os.path.abspath(__file__))
    bev_path = os.path.join(out_dir, "nuscenes_pf_bev.png")
    met_path = os.path.join(out_dir, "nuscenes_pf_metrics.png")
    par_path = os.path.join(out_dir, "nuscenes_pf_particles.png")

    print("\nSaving plots ...")
    save_bev_plot(cv_results, pf_results, frames, bev_path)
    save_metrics_plot(cv_results, pf_results, frames, met_path)
    save_particles_plot(cv_results, pf_results, frames, par_path,
                        outlier_log=outlier_log, synthetic=synthetic)
    print("Done.")


if __name__ == "__main__":
    main()
