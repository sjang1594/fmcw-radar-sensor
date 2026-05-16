"""
RadarTracker — Constant-Velocity Kalman Filter Multi-Target Tracker
====================================================================
Tracks world-frame radar detections across frames.

State vector: [x, y, vx, vy]^T   (2D Cartesian, metres / m/s)

Process model (constant velocity):
  F = [[1, 0, dt, 0 ],
       [0, 1, 0,  dt],
       [0, 0, 1,  0 ],
       [0, 0, 0,  1 ]]

Measurement model (observe XY position only):
  H = [[1, 0, 0, 0],
       [0, 1, 0, 0]]

Association: Hungarian algorithm (scipy.optimize.linear_sum_assignment)
  with Euclidean distance gate — globally optimal O(N³) assignment.

Track lifecycle:
  born      → tentative (hit_streak < MIN_HITS)
  tentative → confirmed  (hit_streak >= MIN_HITS)
  confirmed → deleted    (miss_count  > MAX_MISSES)

Usage:
  tracker = RadarTracker(dt=0.05)

  # each tick — merged_detections from FMCWRadarArray.tick_gpu():
  tracks = tracker.update(merged_detections)
  for t in tracks:          # only confirmed tracks returned
      print(t.id, t.pos, t.vel_est)
"""

import numpy as np

# ── Global track-ID counter ────────────────────────────────────────────────────

_next_id = 0


def _new_id() -> int:
    global _next_id
    _next_id += 1
    return _next_id


# ── Track ─────────────────────────────────────────────────────────────────────

class Track:
    """
    Single-target Kalman track.

    Public attributes (read-only):
      id         : unique integer track ID
      state      : [x, y, vx, vy]  (Kalman posterior mean)
      P          : 4×4 covariance matrix
      age        : total frames since birth (predict steps)
      hit_streak : consecutive frames with a matched detection
      miss_count : consecutive frames with no match
      confirmed  : True once hit_streak >= MIN_HITS
      label      : sensor_name of last matched detection
      history    : list of (x, y) posterior positions (one per frame)
    """

    MIN_HITS   = 3    # hits before track is confirmed
    MAX_MISSES = 5    # misses before track is deleted

    def __init__(
        self,
        x: float, y: float,
        vx: float = 0.0, vy: float = 0.0,
        label: str = "",
    ):
        self.id         = _new_id()
        self.state      = np.array([x, y, vx, vy], dtype=np.float64)
        self.P          = np.diag([4.0, 4.0, 9.0, 9.0])   # loose initial uncertainty
        self.age        = 0
        self.hit_streak = 0
        self.miss_count = 0
        self.confirmed  = False
        self.label      = label
        self.history: list[tuple] = [(x, y)]

    # Convenience properties
    @property
    def pos(self) -> np.ndarray:
        """Estimated XY position [m]."""
        return self.state[:2].copy()

    @property
    def vel_est(self) -> np.ndarray:
        """Estimated XY velocity [m/s] from Kalman state."""
        return self.state[2:].copy()

    def __repr__(self) -> str:
        return (
            f"Track(id={self.id}  pos=({self.state[0]:.1f},{self.state[1]:.1f})  "
            f"vel=({self.state[2]:.2f},{self.state[3]:.2f})  "
            f"age={self.age}  hits={self.hit_streak}  miss={self.miss_count}  "
            f"{'CONFIRMED' if self.confirmed else 'tentative'})"
        )


# ── Tracker ───────────────────────────────────────────────────────────────────

class RadarTracker:
    """
    Multi-target Kalman tracker for world-frame radar detections.

    Parameters
    ----------
    dt        : simulation timestep [s]  (1 / frame_rate)
    q_pos     : position process noise  [m²/s²]  — controls smoothness
    q_vel     : velocity process noise  [(m/s)²/s] — controls agility
    r_pos     : position measurement noise [m²]  — set ≈ (range_res/2)²
    gate_dist : max Euclidean distance for association [m]
    """

    def __init__(
        self,
        dt:        float = 0.05,
        q_pos:     float = 0.25,
        q_vel:     float = 4.0,
        r_pos:     float = 0.25,
        gate_dist: float = 6.0,
    ):
        self._dt    = dt
        self._gate  = gate_dist
        self._tracks: list[Track] = []

        # Transition matrix F [4×4]
        self._F = np.array([
            [1.0, 0.0,  dt, 0.0],
            [0.0, 1.0, 0.0,  dt],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ], dtype=np.float64)

        # Observation matrix H [2×4]
        self._H = np.array([
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
        ], dtype=np.float64)

        # Process noise Q [4×4]  — discrete white noise acceleration model
        G  = np.array([[dt**2 / 2], [dt**2 / 2], [dt], [dt]], dtype=np.float64)
        a2 = np.array([q_pos, q_pos, q_vel, q_vel])
        self._Q = np.diag(a2) * dt

        # Measurement noise R [2×2]
        self._R = np.diag([r_pos, r_pos])

    # ── Public API ─────────────────────────────────────────────────────────────

    def update(self, detections: list) -> list[Track]:
        """
        One tracker step: predict → associate → update.

        detections : list of (x_w, y_w, z_w, vel, power, sensor_name)
                     as returned by FMCWRadarArray.tick_gpu()["merged_detections"].
                     z_w and vel/power are ignored by the XY tracker.

        Returns    : list of *confirmed* Track objects only.
                     Use .all_tracks for tentative + confirmed.
        """
        # ── Predict all existing tracks ────────────────────────────────────────
        for t in self._tracks:
            t.state = self._F @ t.state
            t.P     = self._F @ t.P @ self._F.T + self._Q
            t.age  += 1

        # ── Extract XY measurements ────────────────────────────────────────────
        meas = [(float(d[0]), float(d[1]), str(d[5])) for d in detections]

        # ── Associate measurements → tracks ────────────────────────────────────
        matched, unmatched_trk, unmatched_meas = self._associate(meas)

        # ── Update matched tracks ──────────────────────────────────────────────
        for ti, mi in matched:
            t      = self._tracks[ti]
            x_m, y_m, lbl = meas[mi]
            self._kf_update(t, np.array([x_m, y_m], dtype=np.float64))
            t.miss_count  = 0
            t.hit_streak += 1
            t.label       = lbl
            if t.hit_streak >= Track.MIN_HITS:
                t.confirmed = True
            t.history.append((float(t.state[0]), float(t.state[1])))

        # ── Propagate missed tracks ────────────────────────────────────────────
        for ti in unmatched_trk:
            t = self._tracks[ti]
            t.miss_count += 1
            t.hit_streak  = 0
            t.history.append((float(t.state[0]), float(t.state[1])))

        # ── Birth: one tentative track per unmatched measurement ───────────────
        for mi in unmatched_meas:
            x_m, y_m, lbl = meas[mi]
            self._tracks.append(Track(x_m, y_m, 0.0, 0.0, lbl))

        # ── Kill stale tracks ──────────────────────────────────────────────────
        self._tracks = [
            t for t in self._tracks
            if t.miss_count <= Track.MAX_MISSES
        ]

        return [t for t in self._tracks if t.confirmed]

    @property
    def all_tracks(self) -> list[Track]:
        """All tracks including tentative ones."""
        return self._tracks

    def reset(self):
        """Clear all tracks (e.g. on simulation stop)."""
        self._tracks.clear()

    # ── Internals ──────────────────────────────────────────────────────────────

    def _kf_update(self, t: Track, z: np.ndarray):
        """Standard Kalman measurement update."""
        H, R = self._H, self._R
        innov = z - H @ t.state                      # innovation [2]
        S     = H @ t.P @ H.T + R                    # innovation covariance [2,2]
        K     = t.P @ H.T @ np.linalg.inv(S)         # Kalman gain [4,2]
        t.state = t.state + K @ innov
        t.P     = (np.eye(4) - K @ H) @ t.P

    def _associate(
        self,
        meas: list[tuple],
    ) -> tuple[list, list, list]:
        """
        Hungarian assignment (scipy.optimize.linear_sum_assignment).

        Globally optimal O(N³) matching — correct when two tracks are
        equidistant from the same measurement (greedy would be order-dependent).

        Returns (matched, unmatched_track_idx, unmatched_meas_idx).
        Pairs whose cost exceeds gate_dist are rejected post-assignment.
        """
        from scipy.optimize import linear_sum_assignment

        n_t = len(self._tracks)
        n_m = len(meas)

        if n_t == 0:
            return [], [], list(range(n_m))
        if n_m == 0:
            return [], list(range(n_t)), []

        # Build Euclidean distance matrix [n_t × n_m], inf if beyond gate
        cost = np.full((n_t, n_m), np.inf, dtype=np.float64)
        for i, t in enumerate(self._tracks):
            for j, (x_m, y_m, _) in enumerate(meas):
                d = np.hypot(t.state[0] - x_m, t.state[1] - y_m)
                if d < self._gate:
                    cost[i, j] = d

        # Hungarian: replace inf with large sentinel so scipy can solve
        cost_finite = np.where(np.isinf(cost), 1e9, cost)
        row_ind, col_ind = linear_sum_assignment(cost_finite)

        # Accept only pairs that were inside the gate
        matched, used_t, used_m = [], set(), set()
        for ti, mi in zip(row_ind.tolist(), col_ind.tolist()):
            if cost[ti, mi] < self._gate:
                matched.append((ti, mi))
                used_t.add(ti)
                used_m.add(mi)

        unmatched_t = [i for i in range(n_t) if i not in used_t]
        unmatched_m = [j for j in range(n_m) if j not in used_m]
        return matched, unmatched_t, unmatched_m
