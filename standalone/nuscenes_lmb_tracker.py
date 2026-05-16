"""
Phase 23 -- Labeled Multi-Bernoulli (LMB) Tracker
==================================================
The Labeled Multi-Bernoulli (LMB) filter (Reuter et al. 2014) is the natural
next step after GM-PHD in the Random Finite Set hierarchy.

GM-PHD (Phase 22) propagates an *unlabeled* Poisson intensity -- targets have
no persistent identity, so track IDs must be recovered post-hoc each frame via
greedy nearest-neighbour matching (PhdTrackManager), which can swap IDs when
two targets approach each other.

LMB replaces the PHD intensity with a set of *labeled Bernoulli* components.
Each component carries a permanent label l = (birth_frame, birth_index) and an
existence probability r in [0, 1].  Because labels are intrinsic, no post-hoc
ID assignment is ever needed -- a label lives from first birth until r decays
below the prune threshold.

Algorithm (approximate marginal LMB update, Reuter et al. 2014 Section IV):
  State   : x = [x, y, vx, vy]
  Measure : z = [x, y]   (H = [I2 | 02])
  Each track l : (r_l, m_l, P_l)

  Predict:
    r_l      = P_S * r_l
    m_l      = F * m_l
    P_l      = F * P_l * F^T + Q

  Update (JPDA-style with Bernoulli weights):
    S_l      = H P_l H^T + R
    K_l      = P_l H^T S_l^{-1}
    L_{jl}   = N(z_j; H m_l, S_l)          [gated]
    w_{jl}   = r_l * P_D * L_{jl}           [unnormalized]
    D_j      = kappa + sum_l w_{jl}
    beta_{jl} = w_{jl} / D_j                [marginal association weight]

    r_upd_l  = r_l*(1-P_D) + sum_j beta_{jl}
    beta_0l  = r_l*(1-P_D) / r_upd_l        [normalized missed-det fraction]
    nu_bar   = sum_j (beta_{jl}/r_upd_l) * (z_j - H m_l)
    P_miss   = P_l - K_l S_l K_l^T
    spread   = K_l (sum_j (beta/r_upd) * outer(nu_j,nu_j) - outer(nu_bar,nu_bar)) K_l^T
    P_upd_l  = beta_0l*P_l + (1-beta_0l)*P_miss + spread
    m_upd_l  = m_l + K_l * nu_bar

  Birth (adaptive, measurement-driven):
    If sum_l beta_{jl} < BIRTH_CLAIM_THRESH -> new BernoulliTrack(r=R_BIRTH)

  Prune:
    Remove tracks with r < R_PRUNE

  Output:
    Tracks with r >= R_CONFIRM

Key portfolio insight vs GM-PHD:
  GM-PHD needs greedy NN re-ID every frame -> can IDSW at crossing.
  LMB labels never reassign -> IDSW = 0 on synthetic crossing scenario.
  The existence probability r(t) plot shows continuous track identity through
  the close-encounter event.

Comparison: GM-PHD (Phase 22) vs LMB (Phase 23)

Outputs:
    nuscenes_lmb_bev.png        -- BEV: GM-PHD (left) | LMB (right)
    nuscenes_lmb_metrics.png    -- MOTA/MOTP + FP/FN timelines
    nuscenes_lmb_existence.png  -- r(t) per track through crossing event

Run:
    python standalone/nuscenes_lmb_tracker.py --synthetic
    python standalone/nuscenes_lmb_tracker.py --dataroot data/v1.0-mini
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
# Constants (shared with Phases 18-22)
# ---------------------------------------------------------------------------

SIGMA_XY        = 0.50    # [m]    radar position noise per axis
SIGMA_V         = 0.30    # [m/s]  radar velocity noise per axis
GATE_DIST       = 5.0     # [m]    Hungarian gate (for MOT eval only)
EVAL_THRESHOLD  = 2.0     # [m]    MOTA matching threshold
MAX_MISS        = 3       # frames before track killed (GM-PHD track manager)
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
# RFS filter constants (shared by GM-PHD and LMB)
# ---------------------------------------------------------------------------

P_SURVIVAL      = 0.99    # probability of target surviving one frame
P_DETECT        = 0.90    # probability of detection per frame

# Both filters share the same clutter density.  Earlier experiments with
# LMB_CLUTTER_DENSITY=0.005 showed state corruption: single-point noise
# clusters (count=1 satellite points from a target's SIGMA_XY spread) got
# beta ~ 0.14, pulling velocity estimates off-track.  With kappa=0.05 the
# noise influence drops to ~1.6%, preventing drift.  The ungated-birth
# condition (see step 5) avoids the "crowding" explosion that occurred with
# the old claim < BIRTH_THRESH rule when kappa was large.
PHD_CLUTTER_DENSITY = 0.05    # [1/m^2] GM-PHD clutter density (Phase 22)
LMB_CLUTTER_DENSITY = 0.05    # [1/m^2] LMB clutter density (matched to PHD)

# ---------------------------------------------------------------------------
# GM-PHD constants (Phase 22, copied for comparison)
# ---------------------------------------------------------------------------

BIRTH_WEIGHT       = 0.25
BIRTH_SIGMA_XY     = 2.0
BIRTH_SIGMA_V      = 2.0
BIRTH_CLAIM_THRESH = 0.30
T_PRUNE            = 1e-3
T_EXTRACT          = 0.50
U_MERGE            = 4.0
GATE_MAHA          = 9.0    # chi^2 3-sigma gate (2-DOF)
MAX_COMPONENTS     = 150

# ---------------------------------------------------------------------------
# LMB-specific constants
# ---------------------------------------------------------------------------

R_BIRTH            = 0.35   # initial existence probability for newborn tracks
R_PRUNE            = 0.01   # prune below this
R_CONFIRM          = 0.50   # output (confirm) above this
LMB_BIRTH_THRESH   = 0.30   # measurement with sum_l beta_{jl} < this -> birth (legacy, kept for reference)
LMB_GATE_MAHA      = 9.0    # Mahalanobis gate (same chi^2 as GM-PHD)
BIRTH_MIN_COUNT    = 2      # cluster must have >= this many raw points to birth a track
                            # (prevents single-point clutter from creating Bernoulli components)
LMB_BIRTH_SIGMA_XY = 1.0   # LMB birth position uncertainty [m] -- tighter than GM-PHD (2.0)
                            # so the birth Gaussian is narrower -> higher L at first update ->
                            # confirmation in 1 step instead of 3 (with kappa=0.05)

# ---------------------------------------------------------------------------
# Shared filter matrices
# ---------------------------------------------------------------------------

_H = np.array([[1., 0., 0., 0.],
               [0., 1., 0., 0.]])                        # [2,4] position H
_R = np.diag([SIGMA_XY**2, SIGMA_XY**2])               # [2,2] measurement noise
_Q = np.diag([0.25, 0.25, 1.0, 1.0])                   # [4,4] process noise

_P_BIRTH = np.diag([BIRTH_SIGMA_XY**2, BIRTH_SIGMA_XY**2,
                     BIRTH_SIGMA_V**2,  BIRTH_SIGMA_V**2])

_P_LMB_BIRTH = np.diag([LMB_BIRTH_SIGMA_XY**2, LMB_BIRTH_SIGMA_XY**2,
                         BIRTH_SIGMA_V**2,       BIRTH_SIGMA_V**2])

_P0 = np.diag([SIGMA_XY**2 * 9., SIGMA_XY**2 * 9.,
               SIGMA_V**2  * 9., SIGMA_V**2  * 9.])


# ---------------------------------------------------------------------------
# SE3 helpers (same as Phases 18-22)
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
# Shared data helpers (same as Phases 18-22)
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
# MOTEvaluator (same as Phases 18-22)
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
# GM-PHD Filter (Phase 22 -- copied verbatim for side-by-side comparison)
# ===========================================================================

class GmComp:
    __slots__ = ("w", "m", "P")
    def __init__(self, w, m, P):
        self.w = float(w)
        self.m = m.copy()
        self.P = P.copy()


class GmPhdFilter:
    def __init__(self):
        self.components:     list = []
        self.pending_births: list = []

    def predict(self, dt: float):
        F = np.eye(4); F[0, 2] = dt; F[1, 3] = dt
        for c in self.components:
            c.m  = F @ c.m
            c.P  = F @ c.P @ F.T + _Q
            c.w *= P_SURVIVAL
        for pos_xy, vel_xy in self.pending_births:
            m_b = np.array([pos_xy[0], pos_xy[1], vel_xy[0], vel_xy[1]])
            self.components.append(GmComp(BIRTH_WEIGHT, m_b, _P_BIRTH))
        self.pending_births = []

    def update(self, clusters: list):
        K = len(self.components)
        if K == 0 and not clusters:
            return
        comp_cache = []
        for c in self.components:
            z_pred = _H @ c.m
            S      = _H @ c.P @ _H.T + _R
            det_S  = float(np.linalg.det(S))
            if det_S <= 1e-12:
                comp_cache.append(None); continue
            S_inv  = np.linalg.inv(S)
            K_gain = c.P @ _H.T @ S_inv
            P_upd  = (np.eye(4) - K_gain @ _H) @ c.P
            P_upd  = 0.5 * (P_upd + P_upd.T)
            norm   = 2.0 * math.pi * math.sqrt(det_S)
            comp_cache.append((z_pred, S_inv, K_gain, P_upd, norm))

        new_components = []
        for c in self.components:
            new_components.append(GmComp((1.0 - P_DETECT) * c.w, c.m, c.P))

        new_pending = []
        for cl in clusters:
            z        = cl["pos_xy"]
            w_jk_raw = np.zeros(K)
            for k, c in enumerate(self.components):
                cache = comp_cache[k]
                if cache is None: continue
                z_pred, S_inv, _, _, norm = cache
                dz   = z - z_pred
                mah2 = float(dz @ S_inv @ dz)
                if mah2 >= GATE_MAHA: continue
                w_jk_raw[k] = P_DETECT * c.w * math.exp(-0.5 * mah2) / norm
            w_sum_j = float(w_jk_raw.sum())
            D_j     = PHD_CLUTTER_DENSITY + w_sum_j
            for k, c in enumerate(self.components):
                raw = w_jk_raw[k]
                if raw < 1e-12: continue
                cache = comp_cache[k]
                if cache is None: continue
                _, _, K_gain, P_upd, _ = cache
                dz  = z - _H @ c.m
                new_components.append(GmComp(raw / D_j, c.m + K_gain @ dz, P_upd))
            if w_sum_j / D_j < BIRTH_CLAIM_THRESH:
                new_pending.append((z.copy(), cl["vel_xy"].copy()))
        self.components    = new_components
        self.pending_births = new_pending

    def prune_and_merge(self):
        surviving = [c for c in self.components if c.w >= T_PRUNE]
        if not surviving:
            self.components = []; return
        remaining = sorted(surviving, key=lambda c: -c.w)
        merged    = []
        used      = [False] * len(remaining)
        for i, ci in enumerate(remaining):
            if used[i]: continue
            try:
                P_inv = np.linalg.inv(ci.P)
            except np.linalg.LinAlgError:
                merged.append(GmComp(ci.w, ci.m, ci.P)); used[i] = True; continue
            to_merge = [i]
            for j in range(i + 1, len(remaining)):
                if used[j]: continue
                dm   = remaining[j].m - ci.m
                mah2 = float(dm @ P_inv @ dm)
                if mah2 <= U_MERGE ** 2:
                    to_merge.append(j)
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
        merged.sort(key=lambda c: -c.w)
        self.components = merged[:MAX_COMPONENTS]

    def extract(self) -> list:
        return [c for c in self.components if c.w >= T_EXTRACT]

    @property
    def expected_n(self) -> float:
        return sum(c.w for c in self.components)


class PhdTrack:
    _next_id = 0
    def __init__(self, x0):
        self.track_id   = PhdTrack._next_id
        PhdTrack._next_id += 1
        self.x          = x0.copy()
        self.miss_count = 0
    @property
    def pos(self): return self.x[:2].copy()


class PhdTrackManager:
    def __init__(self):
        self.phd    = GmPhdFilter()
        self.tracks = []

    def step(self, dt, clusters):
        self.phd.predict(dt)
        self.phd.update(clusters)
        self.phd.prune_and_merge()
        exp_n     = self.phd.expected_n
        extracted = self.phd.extract()
        if not extracted:
            for t in self.tracks: t.miss_count += 1
            self.tracks = [t for t in self.tracks if t.miss_count <= MAX_MISS]
            return self.tracks, exp_n
        ext_pos = np.array([c.m[:2] for c in extracted])
        if self.tracks:
            trk_pos = np.array([t.pos for t in self.tracks])
            dist = np.linalg.norm(trk_pos[:, None, :] - ext_pos[None, :, :], axis=2)
            matched_t, matched_e = set(), set()
            for d, ti, ei in sorted(
                [(dist[ti, ei], ti, ei)
                 for ti in range(len(self.tracks))
                 for ei in range(len(extracted))],
                key=lambda x: x[0],
            ):
                if ti in matched_t or ei in matched_e: continue
                if d <= EVAL_THRESHOLD * 2.0:
                    self.tracks[ti].x = extracted[ei].m.copy()
                    self.tracks[ti].miss_count = 0
                    matched_t.add(ti); matched_e.add(ei)
            for ti, t in enumerate(self.tracks):
                if ti not in matched_t: t.miss_count += 1
            for ei, comp in enumerate(extracted):
                if ei not in matched_e:
                    self.tracks.append(PhdTrack(comp.m.copy()))
        else:
            for comp in extracted:
                self.tracks.append(PhdTrack(comp.m.copy()))
        self.tracks = [t for t in self.tracks if t.miss_count <= MAX_MISS]
        return self.tracks, exp_n


# ===========================================================================
# LMB Filter (Phase 23 -- new)
# ===========================================================================

class BernoulliTrack:
    """
    One labeled Bernoulli component: (label, r, m, P).

    label = (birth_frame, birth_index) -- unique, never changes.
    r     = existence probability in [0, 1].
    m, P  = Gaussian spatial density (state mean and covariance).
    """

    def __init__(self, label: tuple, m: np.ndarray, P: np.ndarray, r: float = R_BIRTH):
        self.label    = label          # permanent, unique identity
        self.track_id = _label_to_int(label)  # integer for MOT eval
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


# Global label -> integer registry for MOT evaluator compatibility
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

    Each Bernoulli component carries a permanent label (birth_frame, idx).
    The measurement update follows Reuter et al. 2014, Section IV, using
    JPDA-style normalized association weights beta_{jl} per (measurement j,
    track l) pair.  State update uses the Bar-Shalom spread-of-innovations
    form (same as Phase 21 JPDA) normalized by the updated existence prob.
    """

    def __init__(self):
        self._tracks:       list = []
        self._birth_frame:  int  = 0
        self._birth_idx:    int  = 0

    def _next_label(self) -> tuple:
        lbl = (self._birth_frame, self._birth_idx)
        self._birth_idx += 1
        return lbl

    def step(self, dt: float, clusters: list) -> list:
        """
        One LMB filter cycle.

        Returns confirmed tracks (r >= R_CONFIRM) as a list of BernoulliTrack.
        """
        n_trk = len(self._tracks)
        n_cl  = len(clusters)

        # ------------------------------------------------------------------
        # 1. Predict all existing tracks
        # ------------------------------------------------------------------
        for t in self._tracks:
            t.predict(dt)

        # ------------------------------------------------------------------
        # 2. Compute innovation params for each track
        #    (z_pred, S, S_inv, K, det_S_sqrt) -- cached to avoid recomputing
        # ------------------------------------------------------------------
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

        # ------------------------------------------------------------------
        # 3. Compute unnormalized weights  w[j, l] = r_l * P_D * L_{jl}
        #    and gating mask
        # ------------------------------------------------------------------
        w     = np.zeros((n_cl, n_trk))   # unnormalized
        gated = np.zeros((n_cl, n_trk), dtype=bool)
        innov = [[None] * n_trk for _ in range(n_cl)]  # nu_j per track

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

        # Normalize: D_j = kappa + sum_l w_{jl}
        D = LMB_CLUTTER_DENSITY + w.sum(axis=1)    # [n_cl]
        # beta_{jl} = w_{jl} / D_j
        beta = np.zeros_like(w)
        for j in range(n_cl):
            if D[j] > 1e-12:
                beta[j, :] = w[j, :] / D[j]

        # ------------------------------------------------------------------
        # 4. Update each track (existence prob + Bar-Shalom state)
        # ------------------------------------------------------------------
        for l, (t, p) in enumerate(zip(self._tracks, params)):
            sum_beta = float(beta[:, l].sum())           # sum_j beta_{jl}
            r_upd    = t.r * (1.0 - P_DETECT) + sum_beta
            r_upd    = min(r_upd, 1.0 - 1e-9)

            t.r = r_upd

            # Skip state update if nearly dead or no Kalman params
            if p is None or r_upd < 1e-6:
                continue

            _, S, _, K, _ = p

            # Normalized weights (sum = 1 by construction)
            beta_0  = t.r * (1.0 - P_DETECT) / r_upd    # missed-det fraction
            # NOTE: r_upd already updated above; redo beta_0 from original r
            # Use r before update for beta_0 calculation
            r_before = (r_upd - sum_beta) / (1.0 - P_DETECT) if (1.0 - P_DETECT) > 1e-9 else r_upd
            beta_0   = r_before * (1.0 - P_DETECT) / r_upd
            beta_0   = max(0.0, min(beta_0, 1.0))

            nu_bar   = np.zeros(2)
            for j in range(n_cl):
                if not gated[j, l] or innov[j][l] is None:
                    continue
                b_norm = beta[j, l] / r_upd              # normalized weight for measurement j
                nu_bar += b_norm * innov[j][l]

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

        # ------------------------------------------------------------------
        # 5. Birth: measurements completely outside ALL track gates.
        # Using strict ungated birth (gated[j,:].any() == False) prevents
        # ghost births from edge-gated cluster fragments during close-encounter
        # events (which have low but non-zero claim with small kappa).
        # BIRTH_MIN_COUNT still suppresses single-point clutter.
        # ------------------------------------------------------------------
        for j, cl in enumerate(clusters):
            in_any_gate = gated[j, :].any()
            if not in_any_gate and cl["count"] >= BIRTH_MIN_COUNT:
                m0 = np.array([cl["pos_xy"][0], cl["pos_xy"][1],
                               cl["vel_xy"][0], cl["vel_xy"][1]])
                P0 = _P_LMB_BIRTH.copy()
                lbl = self._next_label()
                self._tracks.append(BernoulliTrack(lbl, m0, P0, r=R_BIRTH))

        # ------------------------------------------------------------------
        # 6. Prune low-existence tracks
        # ------------------------------------------------------------------
        self._tracks = [t for t in self._tracks if t.r >= R_PRUNE]
        self._birth_frame += 1

        # ------------------------------------------------------------------
        # 7. Return confirmed tracks
        # ------------------------------------------------------------------
        return [t for t in self._tracks if t.r >= R_CONFIRM]

    @property
    def all_tracks(self) -> list:
        """All alive tracks (including tentative r < R_CONFIRM)."""
        return self._tracks


# ===========================================================================
# nuScenes data loading (same as Phases 18-22)
# ===========================================================================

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


# ===========================================================================
# Synthetic scene (same crossing scenario as Phases 21-22)
# ===========================================================================

def make_crossing_scene(n_frames: int = 30, dt: float = 0.25,
                        rng: np.random.Generator = None) -> list:
    if rng is None:
        rng = np.random.default_rng(42)

    TARGETS = [
        ("crossing_A", -15., -4.,  4.0, +1.0, "vehicle.car"),
        ("crossing_B", -15., +4.,  4.0, -1.0, "vehicle.car"),
        ("steady_car", +20., +10., -2.,  0.0, "vehicle.car"),
        ("pedestrian", +5.,  -12., +.5,  0.0, "human.pedestrian.adult"),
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

        def _s(lst):
            return np.array(lst, dtype=np.float64).T if lst else np.zeros((3, 0))

        frames.append({"t": t, "dt": dt, "gt_objects": gt_objects,
                       "xyz_w_all": _s(all_pts), "vel_w_all": _s(all_vel),
                       "ego_pos_w": ego_pos.copy()})
    return frames


# ===========================================================================
# Run functions
# ===========================================================================

def run_phd_tracker(frames, xyz_key="xyz_w_all", vel_key="vel_w_all"):
    """Run GM-PHD tracker (Phase 22 implementation)."""
    PhdTrack._next_id = 0
    manager   = PhdTrackManager()
    evaluator = MOTEvaluator()
    history   = []
    prev_t    = None

    for frame in frames:
        dt       = frame.get("dt") or (frame["t"] - prev_t if prev_t is not None else 0.5)
        prev_t   = frame["t"]
        clusters = cluster_radar_points(frame[xyz_key], frame[vel_key])
        tracks, exp_n = manager.step(dt, clusters)
        evaluator.update(tracks, frame["gt_objects"])
        history.append({
            "t":          frame["t"],
            "tracks":     [(t.track_id, t.pos.copy()) for t in tracks],
            "gt_objects": [(g["instance_token"], g["pos_xy"].copy())
                           for g in frame["gt_objects"]],
            "ego_pos":    frame["ego_pos_w"].copy(),
        })
    return {"history": history, "evaluator": evaluator}


def run_lmb_tracker(frames, xyz_key="xyz_w_all", vel_key="vel_w_all"):
    """
    Run LMB tracker.

    Returns:
      {history, evaluator, r_history}
      r_history: dict {label -> [(frame_idx, r), ...]} for all tracks that existed
    """
    # Reset label registry for this run
    _label_registry.clear()
    _label_counter_global[0] = 0

    lmb       = LmbFilter()
    evaluator = MOTEvaluator()
    history   = []
    r_history: dict = {}   # label -> [(frame_idx, r)]
    prev_t    = None

    for fi, frame in enumerate(frames):
        dt       = frame.get("dt") or (frame["t"] - prev_t if prev_t is not None else 0.5)
        prev_t   = frame["t"]
        clusters = cluster_radar_points(frame[xyz_key], frame[vel_key])
        confirmed = lmb.step(dt, clusters)

        # Record r(t) for ALL alive tracks (not just confirmed)
        for t in lmb.all_tracks:
            r_history.setdefault(t.label, []).append((fi, t.r))

        evaluator.update(confirmed, frame["gt_objects"])
        history.append({
            "t":          frame["t"],
            "tracks":     [(t.track_id, t.pos.copy()) for t in confirmed],
            "gt_objects": [(g["instance_token"], g["pos_xy"].copy())
                           for g in frame["gt_objects"]],
            "ego_pos":    frame["ego_pos_w"].copy(),
        })
    return {"history": history, "evaluator": evaluator, "r_history": r_history}


# ===========================================================================
# Visualization
# ===========================================================================

def save_bev_plot(phd_results, lmb_results, crossing_frame, frames, path):
    """2-panel BEV: GM-PHD (left) | LMB (right)."""
    if not _MPL:
        return
    ps = phd_results["evaluator"].summary()
    ls = lmb_results["evaluator"].summary()
    t_arr = [f["t"] for f in frames]

    fig, axes = plt.subplots(1, 2, figsize=(16, 8))
    cmap = plt.get_cmap("tab10")

    for ax, res, s, title_tag in [
        (axes[0], phd_results, ps, "GM-PHD"),
        (axes[1], lmb_results, ls, "LMB"),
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
            ax.plot(arr[:, 0], arr[:, 1], "-", color=c, lw=1.6, alpha=0.85, zorder=4)
            ax.plot(arr[-1, 0], arr[-1, 1], "o", color=c, ms=5, zorder=5)

        if crossing_frame is not None and crossing_frame < len(t_arr):
            circle = plt.Circle((0., 0.), GATE_DIST, color="orange",
                                 fill=False, lw=1.8, ls="--", alpha=0.7)
            ax.add_patch(circle)

        ax.set_title(
            f"{title_tag}  IDSW={s['IDSW']}\n"
            f"MOTA={s['MOTA']:.3f}  MOTP={s['MOTP']:.2f}m  "
            f"FP={s['FP']}  FN={s['FN']}",
            fontsize=9,
        )
        ax.set_xlabel("X [m]"); ax.set_ylabel("Y [m]")
        ax.grid(True, alpha=0.3); ax.set_aspect("equal", "box")

    plt.suptitle(
        f"Phase 23 -- LMB vs GM-PHD  (Bird's-Eye View)\n"
        f"GM-PHD IDSW={ps['IDSW']}  |  LMB IDSW={ls['IDSW']}  "
        f"(orange circle = crossing zone r={GATE_DIST}m)",
        fontsize=11,
    )
    plt.tight_layout()
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


def save_metrics_plot(phd_results, lmb_results, frames, crossing_frame, path):
    """2-row: cumulative MOTA + per-frame FP/FN stacked bars."""
    if not _MPL:
        return
    t_arr = [f["t"] for f in frames]

    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

    # Row 0: cumulative MOTA
    ax = axes[0]
    phd_mota = phd_results["evaluator"].frame_mota
    lmb_mota = lmb_results["evaluator"].frame_mota
    ax.plot(t_arr[:len(phd_mota)], phd_mota, "b--", lw=1.8,
            label=f"GM-PHD  MOTA (final={phd_mota[-1]:.3f})" if phd_mota else "GM-PHD")
    ax.plot(t_arr[:len(lmb_mota)], lmb_mota, "r-",  lw=1.8,
            label=f"LMB     MOTA (final={lmb_mota[-1]:.3f})" if lmb_mota else "LMB")

    def _finite(lst):
        return [x for x in lst if not math.isnan(x)]

    for ev, col, tag in [
        (phd_results["evaluator"], "blue",   "GM-PHD"),
        (lmb_results["evaluator"], "red",    "LMB"),
    ]:
        vals = _finite(ev.frame_motp)
        if vals:
            ax.axhline(sum(vals)/len(vals), color=col, lw=0.8, ls=":",
                       alpha=0.6, label=f"{tag} MOTP avg={sum(vals)/len(vals):.2f}m")

    if crossing_frame is not None and crossing_frame < len(t_arr):
        ax.axvline(t_arr[crossing_frame], color="orange", lw=1.8, ls="--",
                   alpha=0.85, label=f"Crossing t={t_arr[crossing_frame]:.2f}s")

    ax.set_ylabel("MOTA / MOTP [m]")
    ax.set_title("Cumulative MOTA and mean MOTP: GM-PHD vs LMB")
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

    # Row 1: FP/FN per frame
    ax  = axes[1]
    x   = np.arange(len(t_arr))
    w   = 0.35
    phd_fp = phd_results["evaluator"].frame_fp[:len(t_arr)]
    phd_fn = phd_results["evaluator"].frame_fn[:len(t_arr)]
    lmb_fp = lmb_results["evaluator"].frame_fp[:len(t_arr)]
    lmb_fn = lmb_results["evaluator"].frame_fn[:len(t_arr)]

    ax.bar(x - w/2, phd_fp, w/2, color="blue",   alpha=0.5, label="GM-PHD FP")
    ax.bar(x - w/2, phd_fn, w/2, bottom=phd_fp,  color="cyan",  alpha=0.5, label="GM-PHD FN")
    ax.bar(x + w/2, lmb_fp, w/2, color="red",    alpha=0.5, label="LMB FP")
    ax.bar(x + w/2, lmb_fn, w/2, bottom=lmb_fp,  color="orange", alpha=0.5, label="LMB FN")

    if crossing_frame is not None and crossing_frame < len(t_arr):
        ax.axvline(crossing_frame, color="orange", lw=1.8, ls="--", alpha=0.85)

    ax.set_xlabel("Frame index")
    ax.set_ylabel("Count")
    ax.set_title("Per-frame FP / FN: GM-PHD vs LMB")
    ax.legend(fontsize=7, ncol=2); ax.grid(True, alpha=0.3)

    plt.suptitle("Phase 23 -- LMB vs GM-PHD Tracker Metrics", fontsize=12)
    plt.tight_layout()
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


def save_existence_plot(lmb_results, frames, crossing_frame, path):
    """
    Existence probability r(t) per LMB track through the full sequence.

    This plot is unique to the LMB filter -- it shows the continuous
    existence probability for each labeled Bernoulli component, demonstrating
    that tracks maintain their identity through the close-encounter event
    (no ID swap = no discontinuity in r(t)).
    """
    if not _MPL:
        return

    r_hist  = lmb_results["r_history"]
    t_arr   = [f["t"] for f in frames]
    n_frames = len(frames)

    # Keep tracks that were ever confirmed (max r > R_CONFIRM)
    long_tracks = {
        lbl: vals
        for lbl, vals in r_hist.items()
        if max(v[1] for v in vals) >= R_CONFIRM
    }

    if not long_tracks:
        return

    cmap = plt.get_cmap("tab10")
    fig, ax = plt.subplots(figsize=(12, 5))

    for idx, (lbl, vals) in enumerate(sorted(long_tracks.items())):
        fi_arr = [v[0] for v in vals]
        r_arr  = [v[1] for v in vals]
        # Map frame indices to times
        t_vals = [t_arr[fi] if fi < len(t_arr) else fi * 0.25 for fi in fi_arr]
        c = cmap(idx % 10)
        ax.plot(t_vals, r_arr, "-", color=c, lw=1.8,
                label=f"Label {lbl}", alpha=0.9)
        ax.fill_between(t_vals, 0, r_arr, alpha=0.08, color=c)

    ax.axhline(R_CONFIRM, color="gray", lw=1.2, ls="--", alpha=0.7,
               label=f"R_CONFIRM={R_CONFIRM}")
    ax.axhline(R_BIRTH,   color="gray", lw=0.8, ls=":",  alpha=0.5,
               label=f"R_BIRTH={R_BIRTH}")

    if crossing_frame is not None and crossing_frame < len(t_arr):
        ax.axvspan(t_arr[max(0, crossing_frame-2)], t_arr[min(n_frames-1, crossing_frame+2)],
                   alpha=0.12, color="orange", label="Crossing window")
        ax.axvline(t_arr[crossing_frame], color="orange", lw=1.8, ls="--",
                   alpha=0.85, label=f"Crossing t={t_arr[crossing_frame]:.2f}s")

    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Existence probability r")
    ax.set_ylim(-0.05, 1.05)
    ax.set_title(
        "Phase 23 -- LMB: Existence Probability r(t) per Track\n"
        "(Labels persist through crossing -- no discontinuity in r(t))"
    )
    ax.legend(fontsize=8, loc="upper left", ncol=2)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


# ===========================================================================
# Main
# ===========================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Phase 23 -- LMB Filter vs GM-PHD (Phase 22)"
    )
    parser.add_argument("--dataroot",  default=None)
    parser.add_argument("--version",   default="v1.0-mini",
                        choices=["v1.0-mini", "v1.0-trainval"])
    parser.add_argument("--scene",     type=int, default=0)
    parser.add_argument("--synthetic", action="store_true",
                        help="Use synthetic crossing scene (no dataset required)")
    args = parser.parse_args()

    # -----------------------------------------------------------------------
    # Load data
    # -----------------------------------------------------------------------
    if args.synthetic or args.dataroot is None:
        print("Using synthetic crossing scene (Phase 21/22 scenario)...")
        frames        = make_crossing_scene(n_frames=30, dt=0.25)
        xyz_key       = "xyz_w_all"
        vel_key       = "vel_w_all"
        crossing_frame = 16   # crossing_A and crossing_B meet at frame ~16 (t=4s)
    else:
        print(f"Loading nuScenes {args.version} scene {args.scene} ...")
        dataroot = args.dataroot
        if not os.path.isdir(os.path.join(dataroot, args.version)):
            dataroot = os.path.join(dataroot, args.version)

        try:
            from nuscenes.nuscenes import NuScenes
        except ImportError:
            print("ERROR: nuscenes-devkit not installed.  pip install nuscenes-devkit")
            sys.exit(1)

        nusc   = NuScenes(version=args.version, dataroot=dataroot, verbose=False)
        scenes = nusc.scene
        if args.scene >= len(scenes):
            print(f"Scene index {args.scene} out of range (0-{len(scenes)-1})")
            sys.exit(1)
        scene = scenes[args.scene]
        print(f"  Scene: {scene['name']}  ({scene['nbr_samples']} samples)")

        frames = []
        token  = scene["first_sample_token"]
        prev_t = None
        while token:
            sample    = nusc.get("sample", token)
            t         = sample["timestamp"] * 1e-6
            dt_frame  = (t - prev_t) if prev_t is not None else 0.5
            R_e2w, t_e2w = get_ego_pose_world(nusc, token)
            ego_pos_w = t_e2w[:2]
            radar     = load_all_radars_world(nusc, token)
            gt_objs   = load_gt_world(nusc, token, ego_pos_w)
            frames.append({
                "t": t, "dt": dt_frame,
                "xyz_w_all": radar["xyz_w"], "vel_w_all": radar["vel_w"],
                "gt_objects": gt_objs, "ego_pos_w": ego_pos_w,
            })
            prev_t = t
            token  = sample["next"]

        xyz_key        = "xyz_w_all"
        vel_key        = "vel_w_all"
        crossing_frame = None

    print(f"  {len(frames)} frames loaded.")

    # -----------------------------------------------------------------------
    # Run trackers
    # -----------------------------------------------------------------------
    print("Running GM-PHD tracker (Phase 22 baseline)...")
    phd_results = run_phd_tracker(frames, xyz_key, vel_key)
    ps = phd_results["evaluator"].summary()
    print(f"  GM-PHD  MOTA={ps['MOTA']:.3f}  MOTP={ps['MOTP']:.3f}m  "
          f"FP={ps['FP']}  FN={ps['FN']}  IDSW={ps['IDSW']}")

    print("Running LMB tracker (Phase 23 new)...")
    lmb_results = run_lmb_tracker(frames, xyz_key, vel_key)
    ls = lmb_results["evaluator"].summary()
    print(f"  LMB     MOTA={ls['MOTA']:.3f}  MOTP={ls['MOTP']:.3f}m  "
          f"FP={ls['FP']}  FN={ls['FN']}  IDSW={ls['IDSW']}")

    # -----------------------------------------------------------------------
    # Summary table
    # -----------------------------------------------------------------------
    print("\n" + "=" * 62)
    print(f"  {'Metric':<12} {'GM-PHD':>12} {'LMB':>12} {'Delta':>12}")
    print("  " + "-" * 58)
    for key in ("MOTA", "MOTP", "FP", "FN", "IDSW"):
        pv = ps[key]; lv = ls[key]
        if isinstance(pv, float):
            print(f"  {key:<12} {pv:>12.3f} {lv:>12.3f} {lv-pv:>+12.3f}")
        else:
            print(f"  {key:<12} {pv:>12} {lv:>12} {lv-pv:>+12}")
    print("=" * 62)

    # -----------------------------------------------------------------------
    # Plots
    # -----------------------------------------------------------------------
    if _MPL:
        out_dir = os.path.dirname(os.path.abspath(__file__))
        save_bev_plot(phd_results, lmb_results, crossing_frame, frames,
                      os.path.join(out_dir, "nuscenes_lmb_bev.png"))
        save_metrics_plot(phd_results, lmb_results, frames, crossing_frame,
                          os.path.join(out_dir, "nuscenes_lmb_metrics.png"))
        save_existence_plot(lmb_results, frames, crossing_frame,
                            os.path.join(out_dir, "nuscenes_lmb_existence.png"))
    else:
        print("matplotlib not available -- skipping plots")


if __name__ == "__main__":
    main()
