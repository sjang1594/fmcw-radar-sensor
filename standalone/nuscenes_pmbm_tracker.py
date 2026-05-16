#!/usr/bin/env python3
"""
Phase 29 — PMBM (Poisson Multi-Bernoulli Mixture) Tracker
nuscenes_pmbm_tracker.py

Compares PMBM vs LMB (Phase 23 baseline) on synthetic + nuScenes data.

Key PMBM innovations over LMB:
  1. PPP (Poisson Point Process) birth model — undetected targets represented as
     a Gaussian mixture intensity; r_birth = pD * l_PPP / D_j  (data-driven)
  2. PMBM existence update — r updated via Bayesian Bernoulli formula each frame:
     r_new = (delta_i + r*(1-pD)) / (1 + delta_i - r*pD)
  3. Existence-based pruning — r < PMBM_PRUNE_R instead of miss-count threshold
  4. Smooth track death — r decays naturally under missed detections

References:
  Williams (2015) "Marginal multi-Bernoulli filters"
  Bar-Shalom "Tracking and Data Fusion" Ch. 3

Usage:
  python standalone/nuscenes_pmbm_tracker.py --synthetic
  python standalone/nuscenes_pmbm_tracker.py --dataroot data/v1.0-mini
"""

import argparse, math, os, sys
import numpy as np
from scipy.optimize import linear_sum_assignment

try:
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    _HAS_MPL = True
except ImportError:
    _HAS_MPL = False

try:
    from nuscenes.nuscenes import NuScenes
    from nuscenes.utils.data_classes import RadarPointCloud
    _HAS_NUSCENES = True
except ImportError:
    _HAS_NUSCENES = False

# ═══════════════════════════════════════════════════════════════════════════════
# 1. Constants
# ═══════════════════════════════════════════════════════════════════════════════
SIGMA_XY        = 0.50    # measurement noise [m]
SIGMA_V         = 0.30    # process noise velocity [m/s per sqrt(s)]
GATE_DIST       = 5.0     # Hungarian gate [m] (for MOTEvaluator)
EVAL_THRESHOLD  = 2.0     # MOT match threshold [m]
MAX_RANGE       = 50.0    # ignore detections beyond this [m]

# ── PMBM-specific ────────────────────────────────────────────────────────────
PMBM_P_SURVIVE   = 0.95   # target survival probability per frame
PMBM_P_DETECT    = 0.90   # probability of detection
PMBM_CLUTTER     = 0.005  # Poisson clutter density [det/m²]
PMBM_GATE_NSIGMA = 3.0    # Mahalanobis gate (chi² 2-DOF threshold = 9.0)
PMBM_PRUNE_R     = 0.10   # prune Bernoulli if r < this
PMBM_CONFIRM_R   = 0.50   # output track if r >= this
PMBM_BIRTH_W     = 0.10   # initial PPP component weight
PMBM_BIRTH_SIG   = 1.5    # PPP birth position uncertainty [m]
PPP_GATE_M       = 4.0    # positional gate for PPP → Bernoulli promotion [m]
PPP_PRUNE_W      = 0.01   # prune PPP component if w < this
PPP_MAX_AGE      = 4      # max frames a PPP component survives

# ── LMB baseline (Phase 23 parameters) ───────────────────────────────────────
LMB_CLUTTER     = 0.05
LMB_P_DETECT    = 0.90
LMB_BIRTH_SIG   = 1.0
LMB_R_BIRTH     = 0.35
LMB_BIRTH_MIN   = 2
LMB_PRUNE_R     = 0.10
LMB_CONFIRM_R   = 0.30   # < R_BIRTH so tracks output immediately after birth
LMB_MAX_MISS    = 5

TRACK_CATEGORIES = {
    "vehicle.car", "vehicle.truck", "vehicle.bus.bendy", "vehicle.bus.rigid",
    "vehicle.motorcycle", "vehicle.bicycle",
    "human.pedestrian.adult", "human.pedestrian.child",
    "human.pedestrian.wheelchair", "human.pedestrian.stroller",
}
RADAR_CHANNELS = [
    "RADAR_FRONT", "RADAR_FRONT_LEFT", "RADAR_FRONT_RIGHT",
    "RADAR_BACK_LEFT", "RADAR_BACK_RIGHT",
]
FRONT_FOV_HALF_RAD = math.radians(60.0)

# ═══════════════════════════════════════════════════════════════════════════════
# 2. KF Utilities
# ═══════════════════════════════════════════════════════════════════════════════
def _F(dt):
    F = np.eye(4); F[0, 2] = dt; F[1, 3] = dt
    return F

def _Q(dt):
    q = SIGMA_V ** 2
    return np.diag([0.25*q*dt**4, 0.25*q*dt**4, q*dt**2, q*dt**2])

_H  = np.array([[1.,0.,0.,0.],[0.,1.,0.,0.]])
_R  = np.diag([SIGMA_XY**2, SIGMA_XY**2])
_P0 = np.diag([4.0, 4.0, 4.0, 4.0])

def _kf_predict(m, P, dt):
    F = _F(dt); Q = _Q(dt)
    return F @ m, F @ P @ F.T + Q

def _kf_update(m, P, z):
    S = _H @ P @ _H.T + _R
    K = P @ _H.T @ np.linalg.inv(S)
    inn = z - _H @ m
    return m + K @ inn, (np.eye(4) - K @ _H) @ P, S

def _innov_S(P):
    return _H @ P @ _H.T + _R

def _gauss_like(z, m, S):
    inn = z - _H @ m
    try:
        d2 = max(float(inn @ np.linalg.inv(S) @ inn), 0.0)   # clamp non-negative
        det_S = max(np.linalg.det(S), 1e-30)
        return float(math.exp(-0.5 * d2) / (2 * math.pi * math.sqrt(det_S)))
    except Exception:
        return 0.0

def _mahal2(z, m, S):
    inn = z - _H @ m
    return float(inn @ np.linalg.inv(S) @ inn)

# ═══════════════════════════════════════════════════════════════════════════════
# 3. Shared Utilities
# ═══════════════════════════════════════════════════════════════════════════════
def quat_to_rot(q):
    w, x, y, z = q
    return np.array([
        [1-2*(y*y+z*z),   2*(x*y-z*w),   2*(x*z+y*w)],
        [  2*(x*y+z*w), 1-2*(x*x+z*z),   2*(y*z-x*w)],
        [  2*(x*z-y*w),   2*(y*z+x*w), 1-2*(x*x+y*y)],
    ])

def se3_transform(rot, trans, pts):
    return (rot @ pts.T).T + trans

def cluster_radar_points(pts_world, vel_world, radius=1.5):
    if len(pts_world) == 0:
        return []
    clusters = []
    used = np.zeros(len(pts_world), bool)
    for i in range(len(pts_world)):
        if used[i]: continue
        d = np.linalg.norm(pts_world - pts_world[i], axis=1)
        members = np.where((d < radius) & ~used)[0]
        if len(members) == 0: continue
        used[members] = True
        pos = pts_world[members].mean(axis=0)
        vel = vel_world[members].mean(axis=0)
        clusters.append({"pos_xy": pos[:2], "vel_xy": vel[:2], "n": len(members)})
    return clusters

def hungarian_match(track_pos, det_pos, gate):
    if len(track_pos) == 0 or len(det_pos) == 0:
        return [], list(range(len(track_pos))), list(range(len(det_pos)))
    cost = np.linalg.norm(
        np.array(track_pos)[:, None, :] - np.array(det_pos)[None, :, :], axis=2)
    ri, ci = linear_sum_assignment(cost)
    matched, unmatched_t, unmatched_d = [], [], []
    matched_t, matched_d = set(), set()
    for r, c in zip(ri, ci):
        if cost[r, c] <= gate:
            matched.append((r, c)); matched_t.add(r); matched_d.add(c)
    unmatched_t = [i for i in range(len(track_pos)) if i not in matched_t]
    unmatched_d = [j for j in range(len(det_pos)) if j not in matched_d]
    return matched, unmatched_t, unmatched_d

class MOTEvaluator:
    def __init__(self, threshold=EVAL_THRESHOLD):
        self.thr = threshold
        self.tp = self.fp = self.fn = self.idsw = 0
        self.sum_dist = self.n_dist = 0
        self._prev_match = {}

    def update(self, track_pos, track_ids, gt_pos, gt_ids):
        # hungarian_match(gt_pos, track_pos):
        #   unmatched_t = unmatched GT  → FN (missed detections)
        #   unmatched_d = unmatched tracks → FP (false positives)
        matched, unmatched_t, unmatched_d = hungarian_match(
            gt_pos, track_pos, self.thr)
        new_match = {}
        for gi, ti in matched:
            new_match[gt_ids[gi]] = track_ids[ti]
            d = np.linalg.norm(np.array(gt_pos[gi]) - np.array(track_pos[ti]))
            self.sum_dist += d; self.n_dist += 1
        for gi, ti in matched:
            gid = gt_ids[gi]
            if gid in self._prev_match and self._prev_match[gid] != track_ids[ti]:
                self.idsw += 1
        self.tp  += len(matched)
        self.fn  += len(unmatched_t)   # unmatched GT = FN
        self.fp  += len(unmatched_d)   # unmatched tracks = FP
        self._prev_match = new_match

    @property
    def mota(self):
        # Standard MOTA: 1 - (FP + FN + IDSW) / N_GT
        n_gt = max(self.tp + self.fn, 1)
        return 1.0 - (self.fp + self.fn + self.idsw) / n_gt

    @property
    def motp(self):
        return self.sum_dist / max(self.n_dist, 1)

    def per_frame(self, track_pos, track_ids, gt_pos, gt_ids):
        matched, unmatched_t, unmatched_d = hungarian_match(
            gt_pos, track_pos, self.thr)
        fp = len(unmatched_d); fn = len(unmatched_t)   # standard: FP=unmatched tracks
        dist = sum(np.linalg.norm(np.array(gt_pos[gi]) - np.array(track_pos[ti]))
                   for gi, ti in matched)
        motp = dist / max(len(matched), 1)
        return fp, fn, motp

# ═══════════════════════════════════════════════════════════════════════════════
# 4. nuScenes Data Loading
# ═══════════════════════════════════════════════════════════════════════════════
def get_ego_pose_world(nusc, sample_data_token):
    sd = nusc.get("sample_data", sample_data_token)
    ep = nusc.get("ego_pose", sd["ego_pose_token"])
    rot = quat_to_rot(ep["rotation"])
    trans = np.array(ep["translation"])
    return rot, trans

def load_all_radars_world(nusc, sample, channels):
    all_pts, all_vel = [], []
    for ch in channels:
        if ch not in sample["data"]: continue
        sd_token = sample["data"][ch]
        sd = nusc.get("sample_data", sd_token)
        pc_path = os.path.join(nusc.dataroot, sd["filename"])
        try:
            pc = RadarPointCloud.from_file(pc_path)
        except Exception:
            continue
        pts = pc.points[:3, :].T
        vx  = pc.points[8, :]
        vy  = pc.points[9, :]
        cs  = nusc.get("calibrated_sensor", sd["calibrated_sensor_token"])
        R_s = quat_to_rot(cs["rotation"])
        t_s = np.array(cs["translation"])
        pts_e = se3_transform(R_s, t_s, pts)
        vel_s = np.stack([vx, vy, np.zeros_like(vx)], axis=1)
        vel_e = (R_s @ vel_s.T).T
        R_e, t_e = get_ego_pose_world(nusc, sd_token)
        pts_w = se3_transform(R_e, t_e, pts_e)
        vel_w = (R_e @ vel_e.T).T
        # Filter by ego-frame range (pts_e is relative to ego)
        r_ego = np.hypot(pts_e[:, 0], pts_e[:, 1])
        mask = r_ego < MAX_RANGE
        all_pts.append(pts_w[mask])
        all_vel.append(vel_w[mask])
    if not all_pts:
        return np.zeros((0, 3)), np.zeros((0, 3))
    return np.vstack(all_pts), np.vstack(all_vel)

def load_gt_world(nusc, sample):
    objs = []
    ego_sd = nusc.get("sample_data", next(iter(sample["data"].values())))
    R_e, t_e = get_ego_pose_world(nusc, ego_sd["token"])
    for ann_token in sample["anns"]:
        ann = nusc.get("sample_annotation", ann_token)
        cat = ann["category_name"]
        if not any(cat.startswith(c) for c in TRACK_CATEGORIES): continue
        pos_w = np.array(ann["translation"])
        objs.append({
            "instance_token": ann["instance_token"],
            "pos_xy": pos_w[:2],
        })
    return objs

def build_nuscenes_frames(nusc, scene_idx=0):
    scene = nusc.scene[scene_idx]
    frames = []
    tok = scene["first_sample_token"]
    prev_t = None
    while tok:
        sample = nusc.get("sample", tok)
        t = sample["timestamp"] * 1e-6
        dt = (t - prev_t) if prev_t is not None else 0.5
        pts_w, vel_w = load_all_radars_world(nusc, sample, RADAR_CHANNELS)
        gt_objs = load_gt_world(nusc, sample)
        frames.append({
            "dt": max(dt, 0.05),
            "timestamp": t,
            "xyz_w_all": pts_w,
            "vel_w_all": vel_w,
            "gt_objects": gt_objs,
        })
        prev_t = t
        tok = sample["next"]
    return frames

# ═══════════════════════════════════════════════════════════════════════════════
# 5. PMBM Classes
# ═══════════════════════════════════════════════════════════════════════════════
class _PppComp:
    """Single Gaussian component of the Poisson Point Process."""
    def __init__(self, z, vel_xy, w=PMBM_BIRTH_W):
        self.w   = float(w)
        self.m   = np.array([z[0], z[1], vel_xy[0], vel_xy[1]], dtype=float)
        self.P   = np.diag([PMBM_BIRTH_SIG**2, PMBM_BIRTH_SIG**2, 9.0, 9.0])
        self.age = 0

    def predict(self, dt):
        self.m, self.P = _kf_predict(self.m, self.P, dt)
        self.w  *= PMBM_P_SURVIVE
        self.age += 1

    @property
    def S(self):
        return _innov_S(self.P)

    def like(self, z):
        return _gauss_like(z, self.m, self.S)

    def promote(self, z):
        """KF update → returns (m_new, P_new) for Bernoulli birth."""
        m_new, P_new, _ = _kf_update(self.m, self.P, z)
        return m_new, P_new


class PmbmBernoulli:
    """Single Bernoulli component (one confirmed track) in the MBM."""
    _next_id = 0

    def __init__(self, r, m, P):
        self.track_id = PmbmBernoulli._next_id; PmbmBernoulli._next_id += 1
        self.r = float(np.clip(r, 0.0, 1.0))
        self.m = m.copy(); self.P = P.copy()
        self._hist = [m[:2].copy()]

    def predict(self, dt):
        self.m, self.P = _kf_predict(self.m, self.P, dt)
        self.r *= PMBM_P_SURVIVE

    @property
    def pos(self):
        return self.m[:2]

    @property
    def S_innov(self):
        return _innov_S(self.P)

    def bar_shalom_update(self, clusters_in_gate, betas):
        """
        Bar-Shalom covariance update (same as Phase 21 JPDA).
        clusters_in_gate: list of z [2-arrays]
        betas: list of β_{ij} values (from PMBM denominator, NOT normalized)
        """
        if not clusters_in_gate:
            return
        S = self.S_innov
        K = self.P @ _H.T @ np.linalg.inv(S)
        nus = [z - _H @ self.m for z in clusters_in_gate]
        nu_bar = sum(b * nu for b, nu in zip(betas, nus))   # combined innovation
        # Mean update
        self.m = self.m + K @ nu_bar
        self._hist.append(self.m[:2].copy())
        # Covariance (Bar-Shalom formula)
        beta_0  = max(1.0 - sum(betas), 0.0)
        P_kf    = (np.eye(4) - K @ _H) @ self.P
        nu_sq   = sum(b * np.outer(nu, nu) for b, nu in zip(betas, nus))
        P_spread = K @ (nu_sq - np.outer(nu_bar, nu_bar)) @ K.T
        self.P   = beta_0 * self.P + (1.0 - beta_0) * P_kf + P_spread
        self.P   = 0.5 * (self.P + self.P.T) + 1e-6 * np.eye(4)   # PD regularization

    def update_r(self, delta_i):
        """
        PMBM Bernoulli existence update.
        delta_i = Σ_j β_{ij}  (total detection weight for this track)

        Derivation:
          r_new = r * [pD * η + (1-pD)] / [1-r + r*(pD*η + (1-pD))]
          where η = δ_i / (r * pD)  → simplifies to:
          r_new = (δ_i + r*(1-pD)) / (1 + δ_i - r*pD)
        """
        pD  = PMBM_P_DETECT
        num = delta_i + self.r * (1.0 - pD)
        den = 1.0 + delta_i - self.r * pD
        self.r = float(np.clip(num / max(den, 1e-30), 0.0, 1.0))

    @property
    def r_history(self):
        return getattr(self, "_r_hist", [self.r])

    def record_r(self, r_val):
        if not hasattr(self, "_r_hist"): self._r_hist = []
        self._r_hist.append(r_val)

    def tail(self, n=6):
        h = self._hist[-n:]
        return np.array(h) if len(h) > 1 else None


# ═══════════════════════════════════════════════════════════════════════════════
# 6. PMBM Filter
# ═══════════════════════════════════════════════════════════════════════════════
class PmbmFilter:
    def __init__(self):
        self.ppp   = []        # list of _PppComp
        self.berns = []        # list of PmbmBernoulli

    def step(self, dt, clusters):
        """
        One PMBM predict+update cycle.
        clusters: list of {"pos_xy": [2], "vel_xy": [2]}
        Returns: list of confirmed tracks (r >= PMBM_CONFIRM_R)
        """
        # ── Predict ──────────────────────────────────────────────────────────
        for p in self.ppp:   p.predict(dt)
        for b in self.berns: b.predict(dt)

        # Prune dead PPP components
        self.ppp = [p for p in self.ppp
                    if p.w >= PPP_PRUNE_W and p.age <= PPP_MAX_AGE]

        M = len(clusters)
        T = len(self.berns)

        if M == 0:
            # Missed detection for all Bernoullis
            for b in self.berns:
                b.update_r(0.0)
                b.record_r(b.r)
            self.berns = [b for b in self.berns if b.r >= PMBM_PRUNE_R]
            return [b for b in self.berns if b.r >= PMBM_CONFIRM_R]

        zs = [np.asarray(cl["pos_xy"], float) for cl in clusters]

        # ── Gate & Likelihoods ────────────────────────────────────────────────
        gate_thr = PMBM_GATE_NSIGMA ** 2   # = 9.0
        # gate_mask[j, i]: measurement j gates Bernoulli i
        gate_mask = np.zeros((M, T), bool)
        L_mat     = np.zeros((M, T))        # N(z_j; H m_i, S_i)
        for i, b in enumerate(self.berns):
            Si = b.S_innov
            for j, z in enumerate(zs):
                d2 = _mahal2(z, b.m, Si)
                if d2 < gate_thr:
                    gate_mask[j, i] = True
                    L_mat[j, i] = _gauss_like(z, b.m, Si)

        # PPP likelihoods l_j^PPP = Σ_k w_k * N(z_j; H m_k, S_k)
        l_ppp = np.zeros(M)
        for p in self.ppp:
            Sp = p.S
            for j, z in enumerate(zs):
                l_ppp[j] += p.w * _gauss_like(z, p.m, Sp)

        # ── Association Weights ───────────────────────────────────────────────
        # w_det[j, i] = r_i * pD * L_{ji}  (if gated)
        pD = PMBM_P_DETECT
        kappa = PMBM_CLUTTER
        w_det = np.zeros((M, T))
        for i, b in enumerate(self.berns):
            w_det[:, i] = gate_mask[:, i] * b.r * pD * L_mat[:, i]

        # D_j = κ + pD * l_PPP_j + Σ_i w_det[j,i]
        D = kappa + pD * l_ppp + w_det.sum(axis=1)   # shape [M]

        # β_{ji} = w_det[j,i] / D_j
        beta = np.zeros((M, T))
        for j in range(M):
            if D[j] > 1e-30:
                beta[j] = w_det[j] / D[j]

        # ── Update Bernoullis ─────────────────────────────────────────────────
        for i, b in enumerate(self.berns):
            delta_i = float(beta[:, i].sum())
            # Existence update
            b.update_r(delta_i)
            b.record_r(b.r)
            # State update (Bar-Shalom)
            gated_j  = [j for j in range(M) if gate_mask[j, i]]
            if gated_j:
                b.bar_shalom_update(
                    [zs[j] for j in gated_j],
                    [float(beta[j, i]) for j in gated_j]
                )

        # ── PPP → Bernoulli Birth ─────────────────────────────────────────────
        # For each measurement: compute r_birth from PPP likelihood ratio
        # If r_birth >= PMBM_PRUNE_R, create new Bernoulli from best PPP component
        new_berns = []
        ppp_consumed = set()
        for j, z in enumerate(zs):
            if l_ppp[j] < 1e-10:
                # No PPP component covers this measurement → add new PPP component
                vel = np.asarray(clusters[j]["vel_xy"], float)
                self.ppp.append(_PppComp(z, vel, w=PMBM_BIRTH_W))
                continue
            r_birth = pD * l_ppp[j] / max(D[j], 1e-30)
            if r_birth < PMBM_PRUNE_R:
                # PPP too weak to birth here
                # Still add PPP candidate if measurement unclaimed
                if T == 0 or beta[j].max() < 0.30:
                    vel = np.asarray(clusters[j]["vel_xy"], float)
                    self.ppp.append(_PppComp(z, vel, w=PMBM_BIRTH_W))
                continue
            # Find best PPP component gating this measurement
            best_k, best_like = -1, -1.0
            for k, p in enumerate(self.ppp):
                if k in ppp_consumed: continue
                if np.linalg.norm(z - p.m[:2]) < PPP_GATE_M:
                    lk = p.like(z)
                    if lk > best_like:
                        best_k, best_like = k, lk
            if best_k >= 0:
                m_b, P_b = self.ppp[best_k].promote(z)
                nb = PmbmBernoulli(r_birth, m_b, P_b)
                nb.record_r(r_birth)
                new_berns.append(nb)
                ppp_consumed.add(best_k)
            else:
                # PPP gave likelihood but no nearby component found
                # (shouldn't happen often; add safety PPP component)
                vel = np.asarray(clusters[j]["vel_xy"], float)
                self.ppp.append(_PppComp(z, vel, w=PMBM_BIRTH_W))

        # Remove consumed PPP components
        self.ppp = [p for k, p in enumerate(self.ppp) if k not in ppp_consumed]
        self.berns.extend(new_berns)

        # ── Prune ─────────────────────────────────────────────────────────────
        self.berns = [b for b in self.berns if b.r >= PMBM_PRUNE_R]
        self.ppp   = [p for p in self.ppp
                      if p.w >= PPP_PRUNE_W and p.age <= PPP_MAX_AGE]

        return [b for b in self.berns if b.r >= PMBM_CONFIRM_R]


# ═══════════════════════════════════════════════════════════════════════════════
# 7. LMB Baseline (Phase 23 algorithm)
# ═══════════════════════════════════════════════════════════════════════════════
class _LmbTrack:
    _next_id = 0

    def __init__(self, r, m, P):
        self.track_id = _LmbTrack._next_id; _LmbTrack._next_id += 1
        self.r = float(r); self.m = m.copy(); self.P = P.copy()
        self.miss_count = 0
        self._hist = [m[:2].copy()]

    def predict(self, dt):
        self.m, self.P = _kf_predict(self.m, self.P, dt)

    @property
    def pos(self): return self.m[:2]

    @property
    def S_innov(self): return _innov_S(self.P)


class _LmbCand:
    """Birth candidate for LMB tracker (spatial matching version)."""
    def __init__(self, pos, vel):
        self.pos = np.asarray(pos, float).copy()
        self.vel = np.asarray(vel, float).copy()
        self.age = 1

    def predict(self, dt):
        self.pos = self.pos + self.vel * dt


class LmbFilter:
    def __init__(self):
        self.tracks = []
        self._cands = []   # list of _LmbCand
        _LmbTrack._next_id = 0

    def step(self, dt, clusters):
        # Predict existing tracks and candidates
        for t in self.tracks: t.predict(dt)
        for c in self._cands:  c.predict(dt)

        M = len(clusters); T = len(self.tracks)
        zs = [np.asarray(cl["pos_xy"], float) for cl in clusters]

        # Gate + likelihoods
        gate_thr = PMBM_GATE_NSIGMA ** 2
        gate_mask = np.zeros((M, T), bool)
        L_mat     = np.zeros((M, T))
        for i, t in enumerate(self.tracks):
            Si = t.S_innov
            for j, z in enumerate(zs):
                d2 = _mahal2(z, t.m, Si)
                if d2 < gate_thr:
                    gate_mask[j, i] = True
                    L_mat[j, i] = _gauss_like(z, t.m, Si)

        # JPDA-style association (LMB Phase 23 formula)
        kappa = LMB_CLUTTER; pD = LMB_P_DETECT
        w_mat = np.zeros((M, T))
        for i, t in enumerate(self.tracks):
            w_mat[:, i] = gate_mask[:, i] * t.r * pD * L_mat[:, i]
        D = kappa + w_mat.sum(axis=1)
        beta = np.zeros((M, T))
        for j in range(M):
            if D[j] > 1e-30:
                beta[j] = w_mat[j] / D[j]

        # Update tracks (Bar-Shalom)
        for i, t in enumerate(self.tracks):
            gated_j  = [j for j in range(M) if gate_mask[j, i]]
            delta_i  = float(beta[:, i].sum())
            if gated_j:
                S = t.S_innov; K = t.P @ _H.T @ np.linalg.inv(S)
                nus     = [zs[j] - _H @ t.m for j in gated_j]
                betas_i = [float(beta[j, i]) for j in gated_j]
                nu_bar  = sum(b*nu for b,nu in zip(betas_i, nus))
                t.m     = t.m + K @ nu_bar
                t._hist.append(t.m[:2].copy())
                beta_0  = max(1.0 - sum(betas_i), 0.0)
                P_kf    = (np.eye(4) - K @ _H) @ t.P
                nu_sq   = sum(b*np.outer(nu,nu) for b,nu in zip(betas_i,nus))
                t.P     = beta_0*t.P + (1.0-beta_0)*P_kf + K@(nu_sq-np.outer(nu_bar,nu_bar))@K.T
                t.P     = 0.5*(t.P+t.P.T) + 1e-6*np.eye(4)
                t.miss_count = 0
            else:
                t.miss_count += 1
            # Simple LMB r update
            if delta_i > 1e-6:
                t.r = min(t.r + 0.20 * delta_i, 0.95)
            else:
                t.r = max(t.r - 0.10, 0.0)

        # Birth: ungated clusters matched to candidates (spatial matching)
        gated = gate_mask.any(axis=1)
        ungated_j = [j for j in range(M) if not gated[j]]

        new_tracks = []
        if ungated_j and self._cands:
            # Hungarian match candidates → ungated clusters
            cp = np.array([c.pos for c in self._cands])
            dp = np.array([zs[j] for j in ungated_j])
            cost = np.linalg.norm(cp[:, None, :] - dp[None, :, :], axis=2)
            ri, ci = linear_sum_assignment(cost)
            matched_c, matched_d = set(), set()
            surviving, newly_born = [], []
            for r, c in zip(ri, ci):
                if cost[r, c] <= PPP_GATE_M:   # reuse PPP gate
                    matched_c.add(r); matched_d.add(c)
                    cand = self._cands[r]
                    cand.pos = zs[ungated_j[c]].copy()
                    cand.vel = np.asarray(clusters[ungated_j[c]]["vel_xy"], float)
                    cand.age += 1
                    if cand.age >= LMB_BIRTH_MIN:
                        newly_born.append(cand)
                    else:
                        surviving.append(cand)
            # Surviving unmatched candidates (age < 5 = not too stale)
            for k, c in enumerate(self._cands):
                if k not in matched_c and c.age < 5:
                    surviving.append(c)
            # New candidates from unmatched ungated clusters
            for k, j in enumerate(ungated_j):
                if k not in matched_d:
                    surviving.append(_LmbCand(zs[j], clusters[j]["vel_xy"]))
            self._cands = surviving
            # Create tracks from ready candidates
            for cand in newly_born:
                m0 = np.array([cand.pos[0], cand.pos[1],
                               cand.vel[0], cand.vel[1]])
                P0 = np.diag([LMB_BIRTH_SIG**2, LMB_BIRTH_SIG**2, 4.0, 4.0])
                new_tracks.append(_LmbTrack(LMB_R_BIRTH, m0, P0))
        else:
            # No candidates yet: add all ungated as new candidates
            for j in ungated_j:
                self._cands.append(_LmbCand(zs[j], clusters[j]["vel_xy"]))

        # Kill old tracks
        self.tracks = [t for t in self.tracks
                       if t.miss_count <= LMB_MAX_MISS and t.r >= LMB_PRUNE_R]
        self.tracks.extend(new_tracks)
        return [t for t in self.tracks if t.r >= LMB_CONFIRM_R]


# ═══════════════════════════════════════════════════════════════════════════════
# 8. Synthetic Scene — Birth / Death Stress Test
# ═══════════════════════════════════════════════════════════════════════════════
def make_pmbm_scene(n_frames=30, dt=0.25, rng=None):
    """
    4 targets testing birth/death dynamics:
      spawn_car   — appears at frame 6, approaches from range 40m → 10m
      vanish_ped  — present frames 0-12, then exits
      crosser_A   — crosses left→right, drifts north
      crosser_B   — crosses left→right, drifts south (meets crosser_A at frame 15)
    High clutter: 4-6 pts/frame.
    """
    if rng is None: rng = np.random.default_rng(42)
    SIGMA_M = 0.30   # measurement noise for synthetic scene

    targets = [
        # label, x0, y0, vx, vy, t_start, t_end
        ("spawn_car",   40., -5.,  -4.0,  0.0,  6, n_frames),
        ("vanish_ped",   5., 10.,   0.3,  0.0,  0, 12),
        ("crosser_A",  -15., -3.,  +4.0, +0.8,  0, n_frames),
        ("crosser_B",  -15., +3.,  +4.0, -0.8,  0, n_frames),
    ]

    frames = []
    for fi in range(n_frames):
        t = fi * dt
        meas_xy, meas_vel = [], []
        gt_objs = []
        for label, x0, y0, vx, vy, t0, t1 in targets:
            if fi < t0 or fi >= t1: continue
            elapsed = (fi - t0) * dt
            x = x0 + vx * elapsed
            y = y0 + vy * elapsed
            if abs(x) > MAX_RANGE or abs(y) > MAX_RANGE: continue
            gt_objs.append({"instance_token": label, "pos_xy": np.array([x, y])})
            # Measurement: add noise
            mx = x + rng.normal(0, SIGMA_M)
            my = y + rng.normal(0, SIGMA_M)
            meas_xy.append([mx, my])
            meas_vel.append([vx + rng.normal(0, 0.1), vy + rng.normal(0, 0.1)])

        # Clutter: 4-6 pts uniformly in [-25, 25]
        n_clutter = rng.integers(4, 7)
        for _ in range(n_clutter):
            cx = rng.uniform(-25, 25); cy = rng.uniform(-20, 20)
            meas_xy.append([cx, cy]); meas_vel.append([0., 0.])

        # Build pseudo-point-cloud (one pt per cluster candidate)
        n_m = len(meas_xy)
        if n_m > 0:
            pts_w  = np.column_stack([meas_xy, np.zeros(n_m)])
            vel_w  = np.column_stack([meas_vel, np.zeros(n_m)])
        else:
            pts_w  = np.zeros((0, 3))
            vel_w  = np.zeros((0, 3))

        frames.append({
            "dt": dt,
            "timestamp": t,
            "xyz_w_all": pts_w,
            "vel_w_all": vel_w,
            "gt_objects": gt_objs,
        })
    return frames


# ═══════════════════════════════════════════════════════════════════════════════
# 9. Orchestration
# ═══════════════════════════════════════════════════════════════════════════════
def _extract_gt(frame):
    gts = frame["gt_objects"]
    pos = [g["pos_xy"] for g in gts]
    ids = [g["instance_token"] for g in gts]
    return pos, ids


def run_pmbm_tracker(frames):
    filt = PmbmFilter()
    ev   = MOTEvaluator()
    hist = []               # per-frame: list of (track_id, pos, r)
    r_traces = {}           # track_id → list of (frame_idx, r)

    for fi, frame in enumerate(frames):
        dt  = frame["dt"]
        pts = frame["xyz_w_all"]; vel = frame["vel_w_all"]
        cls = cluster_radar_points(pts, vel)
        confirmed = filt.step(dt, cls)

        # Record r traces
        for b in filt.berns:
            r_traces.setdefault(b.track_id, []).append((fi, b.r))

        t_pos = [b.pos for b in confirmed]
        t_ids = [b.track_id for b in confirmed]
        gt_pos, gt_ids = _extract_gt(frame)

        ev.update(t_pos, t_ids, gt_pos, gt_ids)
        per = ev.per_frame(t_pos, t_ids, gt_pos, gt_ids)
        hist.append({"confirmed": confirmed, "fp": per[0], "fn": per[1],
                     "motp": per[2], "frame": fi})

    return {"evaluator": ev, "history": hist, "r_traces": r_traces,
            "berns_all": filt.berns}


def run_lmb_tracker(frames):
    filt = LmbFilter()
    ev   = MOTEvaluator()
    hist = []

    for fi, frame in enumerate(frames):
        dt  = frame["dt"]
        pts = frame["xyz_w_all"]; vel = frame["vel_w_all"]
        cls = cluster_radar_points(pts, vel)
        confirmed = filt.step(dt, cls)

        t_pos = [t.pos for t in confirmed]
        t_ids = [t.track_id for t in confirmed]
        gt_pos, gt_ids = _extract_gt(frame)

        ev.update(t_pos, t_ids, gt_pos, gt_ids)
        per = ev.per_frame(t_pos, t_ids, gt_pos, gt_ids)
        hist.append({"confirmed": confirmed, "fp": per[0], "fn": per[1],
                     "motp": per[2], "frame": fi})

    return {"evaluator": ev, "history": hist}


# ═══════════════════════════════════════════════════════════════════════════════
# 10. Visualization
# ═══════════════════════════════════════════════════════════════════════════════
_CMAP = plt.cm.tab10 if _HAS_MPL else None

def _track_color(tid):
    return _CMAP(tid % 10)


def save_bev(frames, lmb_res, pmbm_res, path):
    fig, axes = plt.subplots(1, 2, figsize=(14, 7))
    titles = [f"LMB  MOTA={lmb_res['evaluator'].mota:.3f}",
              f"PMBM MOTA={pmbm_res['evaluator'].mota:.3f}"]
    results = [lmb_res, pmbm_res]

    for ax, res, title in zip(axes, results, titles):
        # GT tracks (dashed black)
        gt_by_id = {}
        for frame in frames:
            for g in frame["gt_objects"]:
                gt_by_id.setdefault(g["instance_token"], []).append(g["pos_xy"])
        for tok, pts in gt_by_id.items():
            pts = np.array(pts)
            ax.plot(pts[:, 0], pts[:, 1], "k--", lw=1.2, alpha=0.6)

        # Confirmed tracks
        for fi, fdata in enumerate(res["history"]):
            for tr in fdata["confirmed"]:
                r_val = getattr(tr, "r", LMB_R_BIRTH)
                tail  = getattr(tr, "tail", lambda n: None)(6) if hasattr(tr, "tail") else None
                col   = _track_color(tr.track_id)
                if tail is not None and len(tail) > 1:
                    ax.plot(tail[:, 0], tail[:, 1], "-",
                            color=col, lw=1.5, alpha=0.5)
                ax.scatter(*tr.pos, c=[col], s=40, alpha=float(np.clip(r_val, 0.3, 1.0)),
                           edgecolors="none")

        # Crossing zone
        circ = plt.Circle((0, 0), 3.0, fill=False, edgecolor="orange",
                           linestyle="--", lw=1.5, label="crossing zone")
        ax.add_patch(circ)
        ax.set_xlim(-30, 45); ax.set_ylim(-25, 20)
        ax.set_aspect("equal"); ax.set_title(title, fontsize=11)
        ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")
        ax.grid(True, alpha=0.3)
    fig.suptitle("Phase 29 — PMBM vs LMB (BEV)", fontsize=13)
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close(fig)
    print(f"  Saved {path}")


def save_metrics(frames, lmb_res, pmbm_res, path, spawn_frame=6, vanish_frame=12):
    n = len(frames)
    fig, axes = plt.subplots(2, 1, figsize=(12, 8))
    xs = list(range(n))

    # Cumulative MOTA approximation: running TP/FP/FN
    for res, label, col in [
        (lmb_res,  "LMB",  "steelblue"),
        (pmbm_res, "PMBM", "tomato"),
    ]:
        motp_curve = [h["motp"] for h in res["history"]]
        fp_curve   = [h["fp"]   for h in res["history"]]
        fn_curve   = [h["fn"]   for h in res["history"]]
        cum_mota   = []
        cum_fp = cum_fn = cum_tp = 0
        for h in res["history"]:
            matched, _, _ = hungarian_match(
                [t.pos for t in h["confirmed"]],
                [], EVAL_THRESHOLD)
            fp = h["fp"]; fn = h["fn"]
            tp = max(0, len(h["confirmed"]) - fp)
            cum_tp += tp; cum_fp += fp; cum_fn += fn
            denom = cum_tp + cum_fn
            mota_val = 1.0 - (cum_fp + cum_fn) / max(denom, 1)
            cum_mota.append(mota_val)

        axes[0].plot(xs, motp_curve, color=col, lw=1.5, label=f"{label} MOTP")
        ax0b = axes[0].twinx() if label == "LMB" else axes[0]

    for res, label, col, ls in [
        (lmb_res,  "LMB",  "steelblue", "-"),
        (pmbm_res, "PMBM", "tomato",    "--"),
    ]:
        fp_curve = [h["fp"] for h in res["history"]]
        fn_curve = [h["fn"] for h in res["history"]]
        axes[1].bar(xs, fp_curve, label=f"{label} FP",
                    color=col, alpha=0.5, width=0.4,
                    align="edge" if label == "LMB" else "center")
        axes[1].bar(xs, fn_curve, label=f"{label} FN",
                    color=col, alpha=0.3, width=0.4,
                    align="center" if label == "LMB" else "edge",
                    bottom=fp_curve)

    axes[0].axvline(spawn_frame,  color="green",  ls=":", lw=1.5, label="spawn_car")
    axes[0].axvline(vanish_frame, color="purple", ls=":", lw=1.5, label="vanish_ped")
    axes[1].axvline(spawn_frame,  color="green",  ls=":", lw=1.5)
    axes[1].axvline(vanish_frame, color="purple", ls=":", lw=1.5)

    axes[0].set_ylabel("MOTP [m]"); axes[0].set_title("Per-frame MOTP")
    axes[0].legend(fontsize=8); axes[0].grid(True, alpha=0.3)
    axes[1].set_ylabel("Count"); axes[1].set_xlabel("Frame")
    axes[1].set_title("FP / FN per frame"); axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.3)
    fig.suptitle("Phase 29 — PMBM vs LMB (Metrics)", fontsize=13)
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close(fig)
    print(f"  Saved {path}")


def save_existence(pmbm_res, n_frames, path):
    """
    Existence probability r(t) curves for all PMBM Bernoulli tracks.
    Shows smooth Bayesian probability vs LMB's coarser count-based approach.
    """
    r_traces = pmbm_res["r_traces"]
    fig, ax = plt.subplots(figsize=(12, 5))
    for tid, trace in r_traces.items():
        if len(trace) < 2: continue
        fis = [t[0] for t in trace]
        rs  = [t[1] for t in trace]
        col = _track_color(tid)
        ax.plot(fis, rs, "-o", color=col, lw=1.5, ms=3,
                label=f"track {tid}", alpha=0.7)

    ax.axhline(PMBM_CONFIRM_R, color="green",  ls="--", lw=1.5,
               label=f"CONFIRM_R={PMBM_CONFIRM_R}")
    ax.axhline(PMBM_PRUNE_R,   color="red",    ls="--", lw=1.5,
               label=f"PRUNE_R={PMBM_PRUNE_R}")
    ax.set_xlim(0, n_frames); ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel("Frame"); ax.set_ylabel("Existence probability r")
    ax.set_title("Phase 29 — PMBM Bernoulli Existence Probability r(t)")
    ax.legend(fontsize=7, ncol=3); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close(fig)
    print(f"  Saved {path}")


# ═══════════════════════════════════════════════════════════════════════════════
# 11. Main
# ═══════════════════════════════════════════════════════════════════════════════
def _print_table(lmb_ev, pmbm_ev, label):
    print(f"\n{'='*55}")
    print(f"  Phase 29 - PMBM vs LMB  [{label}]")
    print(f"{'='*55}")
    print(f"  {'Metric':<10}  {'LMB':>10}  {'PMBM':>10}  {'Delta':>10}")
    print(f"  {'-'*46}")
    for name, lv, pv in [
        ("MOTA",  lmb_ev.mota,  pmbm_ev.mota),
        ("MOTP",  lmb_ev.motp,  pmbm_ev.motp),
        ("FP",    lmb_ev.fp,    pmbm_ev.fp),
        ("FN",    lmb_ev.fn,    pmbm_ev.fn),
        ("IDSW",  lmb_ev.idsw,  pmbm_ev.idsw),
    ]:
        if isinstance(lv, int):
            print(f"  {name:<10}  {lv:>10d}  {pv:>10d}  {pv-lv:>+10d}")
        else:
            print(f"  {name:<10}  {lv:>10.3f}  {pv:>10.3f}  {pv-lv:>+10.3f}")
    print(f"{'='*55}")


def main():
    ap = argparse.ArgumentParser(description="Phase 29 — PMBM Tracker")
    ap.add_argument("--synthetic",  action="store_true")
    ap.add_argument("--dataroot",   default="data/v1.0-mini")
    ap.add_argument("--version",    default="v1.0-mini")
    ap.add_argument("--scene",      type=int, default=0)
    ap.add_argument("--outdir",     default=".")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    if args.synthetic or not _HAS_NUSCENES:
        print("Running synthetic birth/death scene …")
        frames = make_pmbm_scene(n_frames=30, dt=0.25)
        label  = "synthetic"
        spawn_f, vanish_f = 6, 12
    else:
        print(f"Loading nuScenes {args.version} scene {args.scene} …")
        nusc   = NuScenes(version=args.version, dataroot=args.dataroot, verbose=False)
        frames = build_nuscenes_frames(nusc, args.scene)
        label  = f"nuScenes scene-{args.scene}"
        spawn_f, vanish_f = len(frames)//3, len(frames)//2

    print("Running LMB tracker …")
    lmb_res  = run_lmb_tracker(frames)

    print("Running PMBM tracker …")
    pmbm_res = run_pmbm_tracker(frames)

    _print_table(lmb_res["evaluator"], pmbm_res["evaluator"], label)

    if _HAS_MPL:
        base = args.outdir
        save_bev(frames, lmb_res, pmbm_res,
                 os.path.join(base, "nuscenes_pmbm_bev.png"))
        save_metrics(frames, lmb_res, pmbm_res,
                     os.path.join(base, "nuscenes_pmbm_metrics.png"),
                     spawn_f, vanish_f)
        save_existence(pmbm_res, len(frames),
                       os.path.join(base, "nuscenes_pmbm_existence.png"))
    else:
        print("matplotlib not found — skipping plots")


if __name__ == "__main__":
    main()
