"""
Phase 20 -- 4D Imaging Radar: Elevation, Classification & 3D Tracking
======================================================================
The key advancement over traditional 3D radar (range, Doppler, azimuth):
  4D adds ELEVATION angle -> 3D point cloud (x, y, z, vr)
  Like sparse LiDAR, but with direct radial velocity per point.

MIMO virtual aperture (fc=77 GHz, d=lambda/2):
  Tx: 8 antennas (2 azimuth x 4 elevation)
  Rx: 8 antennas (azimuth only)
  Virtual: 16 azimuth x 4 elevation = 64 elements

What elevation adds vs traditional 3D radar:
  3D radar  -> 2D BEV cloud (x, y, vr)   -- height UNKNOWN
  4D radar  -> 3D cloud    (x, y, z, vr) -- height enables classification

Pipeline:
  A. Beam pattern     -- 2D angle FFT on virtual aperture snapshot
  B. Scene simulation -- 4 target classes, extended 3D returns
  C. Classification   -- height-extent + footprint -> pedestrian/car/truck/cyclist
  D. 3D EKF tracking  -- state [x, y, z, vx, vy, vz], 20 frames

Synthetic scene:
  pedestrian : x0=10m  vx=-0.5  height=1.7m
  car        : x0=18m  vx=-2.5  height=1.5m
  truck      : x0=28m  vx= 0.0  height=3.8m  (parked)
  cyclist    : x0=14m  vx=-1.8  height=1.1m

Outputs:
  radar_4d_beampattern.png  -- virtual aperture layout + 2D az-el FFT map
  radar_4d_pointcloud.png   -- 3D point cloud: BEV (color=height) + side view
  radar_4d_tracking.png     -- 3D track history: BEV + elevation panel

Run:
  python standalone/radar_4d.py
"""

import math
import os
import numpy as np
from scipy.optimize import linear_sum_assignment

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    _MPL = True
except ImportError:
    _MPL = False


# =============================================================================
# Constants
# =============================================================================

FC     = 77e9               # carrier frequency [Hz]
C_LIGHT = 3e8               # speed of light [m/s]
LAMBDA = C_LIGHT / FC       # wavelength ~3.896 mm
D      = LAMBDA / 2         # half-wavelength element spacing [m]

# MIMO virtual aperture
NAZ_VIRT = 16               # azimuth virtual elements  (2 Tx_az * 8 Rx)
NEL_VIRT = 4                # elevation virtual elements (4 Tx_el * 1 Rx_el)

# Zero-padded FFT for angle map display
NAZ_FFT = 512
NEL_FFT = 256

# Point cloud measurement noise
SIGMA_R  = 0.10             # [m]   range noise
SIGMA_AZ = math.radians(1.5)  # [rad] azimuth noise
SIGMA_EL = math.radians(3.0)  # [rad] elevation noise (fewer el elements -> coarser)
SIGMA_VR = 0.20             # [m/s] Doppler noise

# Track management
MAX_RANGE = 60.0            # [m]
GATE_3D   = 4.0             # [m]   3D association gate
MAX_MISS  = 3
BIRTH_MIN = 2               # min cluster points for track birth

SIGMA_POS_KF = 0.50         # [m]   EKF process noise (position)
SIGMA_VEL_KF = 0.80         # [m/s] EKF process noise (velocity)

SIGMA_XY_MEAS = 0.30        # [m]   EKF position measurement noise (xy)
SIGMA_Z_MEAS  = 0.60        # [m]   EKF position measurement noise (z -- coarser)

# Height-based classification thresholds
H_LARGE_VEH = 2.5           # z_span > this -> Large Vehicle (truck/bus)
H_SMALL_OBJ = 1.0           # z_span < this -> Cyclist/small
FP_CAR      = 3.0           # footprint area [m^2] > this -> Car (vs pedestrian)

CLASS_COLORS = {
    "Large Vehicle": "#FF5722",
    "Vehicle":       "#2196F3",
    "Pedestrian":    "#4CAF50",
    "Cyclist":       "#FF9800",
    "Unknown":       "#9E9E9E",
}

# Scene
N_FRAMES = 20
DT       = 0.25             # [s] between frames

SCENE_TARGETS = [
    {
        "id": "pedestrian", "x0": 10.0, "y0":  3.0,
        "z_bot": 0.0, "z_top": 1.7,
        "vx": -0.5, "vy":  0.2, "vz": 0.0,
        "w": 0.6, "dep": 0.3,
        "cat": "Pedestrian", "color": "#4CAF50", "npts": 8,
    },
    {
        "id": "car", "x0": 18.0, "y0": -5.0,
        "z_bot": 0.0, "z_top": 1.5,
        "vx": -2.5, "vy":  0.0, "vz": 0.0,
        "w": 1.8, "dep": 4.5,
        "cat": "Vehicle", "color": "#2196F3", "npts": 12,
    },
    {
        "id": "truck", "x0": 28.0, "y0":  9.0,
        "z_bot": 0.0, "z_top": 3.8,
        "vx":  0.0, "vy":  0.0, "vz": 0.0,
        "w": 2.5, "dep": 8.0,
        "cat": "Large Vehicle", "color": "#FF5722", "npts": 16,
    },
    {
        "id": "cyclist", "x0": 14.0, "y0":-11.0,
        "z_bot": 0.0, "z_top": 1.1,
        "vx": -1.8, "vy":  0.3, "vz": 0.0,
        "w": 0.5, "dep": 1.5,
        "cat": "Cyclist", "color": "#FF9800", "npts": 6,
    },
]


# =============================================================================
# Section A -- MIMO virtual aperture geometry
# =============================================================================

def build_virtual_aperture() -> np.ndarray:
    """
    Compute 2D MIMO virtual aperture element positions.

    Array configuration:
      Tx (8 antennas): 2 azimuth positions x 4 elevation positions
        Tx_az in {0, (NAZ_VIRT/2)*D}     -- two az groups, spaced Nrx elements apart
        Tx_el in {0, D, 2D, 3D}          -- four elevation rows
      Rx (8 antennas): 8 azimuth positions
        Rx_az in {0, D, 2D, ..., 7D}

      Virtual element (Tx_i, Rx_j):
        az_pos = Tx_az[i] + Rx_az[j]  -> fills in uniformly at spacing D
        el_pos = Tx_el[i]

      Result: 16 unique azimuth x 4 unique elevation = 64 virtual elements

    Returns:
        virt_pos: [NAZ_VIRT, NEL_VIRT, 2] -- (az_pos, el_pos) in metres
    """
    n_rx    = NAZ_VIRT // 2                 # 8 Rx antennas
    tx_az   = np.array([0, n_rx]) * D      # [m]  two Tx az positions
    tx_el   = np.arange(NEL_VIRT) * D      # [m]  four Tx el positions
    rx_az   = np.arange(n_rx) * D          # [m]  eight Rx az positions

    virt_pos = np.zeros((NAZ_VIRT, NEL_VIRT, 2))

    for i_tax, x_tx in enumerate(tx_az):
        for i_el, z_tx in enumerate(tx_el):
            for i_rx, x_rx in enumerate(rx_az):
                iaz = i_tax * n_rx + i_rx
                iel = i_el
                virt_pos[iaz, iel, 0] = x_tx + x_rx   # azimuth position
                virt_pos[iaz, iel, 1] = z_tx           # elevation position

    return virt_pos


# =============================================================================
# Section B -- 2D angle estimation via virtual aperture FFT
# =============================================================================

def simulate_snapshot(az_deg: float, el_deg: float,
                      snr_db: float, rng: np.random.Generator) -> np.ndarray:
    """
    Simulate the complex received signal on all NAZ_VIRT x NEL_VIRT virtual
    elements for a single point target at (az_deg, el_deg).

    Far-field plane-wave model (half-wavelength spacing, d = lambda/2):
      Phase at element (iaz, iel):
        phi = 2*pi/lambda * (iaz*D * sin(az)*cos(el)  +  iel*D * sin(el))
            = pi * (iaz * u  +  iel * v)
      where u = sin(az)*cos(el),  v = sin(el)

    Returns:
        snapshot: [NAZ_VIRT, NEL_VIRT] complex array
    """
    az  = math.radians(az_deg)
    el  = math.radians(el_deg)
    u   = math.sin(az) * math.cos(el)      # azimuth spatial frequency
    v   = math.sin(el)                      # elevation spatial frequency

    iaz = np.arange(NAZ_VIRT)
    iel = np.arange(NEL_VIRT)
    phi = math.pi * (iaz[:, None] * u + iel[None, :] * v)

    snr_lin = 10 ** (snr_db / 10)
    signal  = math.sqrt(snr_lin) * np.exp(1j * phi)

    # Complex AWGN (unit power per element)
    noise = (rng.standard_normal((NAZ_VIRT, NEL_VIRT))
             + 1j * rng.standard_normal((NAZ_VIRT, NEL_VIRT))) / math.sqrt(2)

    return signal + noise


def angle_fft_2d(snapshot: np.ndarray) -> tuple:
    """
    2D FFT-based angle estimation.  Zero-pads to (NAZ_FFT, NEL_FFT) and
    applies a 2D Hann window to reduce sidelobes.

    Returns:
        power_db : [NAZ_FFT, NEL_FFT]  normalised power map [dB], peak=0
        az_axis  : [NAZ_FFT]           azimuth [deg]
        el_axis  : [NEL_FFT]           elevation [deg]
    """
    padded = np.zeros((NAZ_FFT, NEL_FFT), dtype=complex)

    # 2D Hann window
    win_az = np.hanning(NAZ_VIRT)
    win_el = np.hanning(NEL_VIRT)
    windowed = snapshot * win_az[:, None] * win_el[None, :]

    padded[:NAZ_VIRT, :NEL_VIRT] = windowed

    spectrum = np.fft.fftshift(np.fft.fft2(padded))
    power_db = 20 * np.log10(np.abs(spectrum) + 1e-12)
    power_db -= power_db.max()

    # Spatial frequency axes u, v in [-1, 1] (normalised so d=lambda/2 -> Nyquist at |u|=1)
    u_axis = np.fft.fftshift(np.fft.fftfreq(NAZ_FFT)) * 2
    v_axis = np.fft.fftshift(np.fft.fftfreq(NEL_FFT)) * 2

    # Convert to degrees (u = sin(az)*cos(el_peak), approximate as sin(az) for small el)
    az_axis = np.degrees(np.arcsin(np.clip(u_axis, -1, 1)))
    el_axis = np.degrees(np.arcsin(np.clip(v_axis, -1, 1)))

    return power_db, az_axis, el_axis


# =============================================================================
# Section C -- Extended target 3D point cloud simulation
# =============================================================================

def generate_target_points(tgt: dict, t: float,
                            rng: np.random.Generator) -> np.ndarray:
    """
    Generate noisy 4D radar returns from one extended target at time t.

    Target modelled as a rectangular box in world frame:
      azimuth width   : tgt['w']   [m]
      range depth     : tgt['dep'] [m]
      height          : z_top - z_bot [m]

    Points are sampled uniformly inside the box, then converted to
    (range, azimuth, elevation) in sensor frame, noise is added, and
    converted back to (x, y, z, vr).

    Returns: [N, 4] array of (x, y, z, vr)  or empty if out of range.
    """
    cx = tgt["x0"] + tgt["vx"] * t
    cy = tgt["y0"] + tgt["vy"] * t
    z_bot = tgt["z_bot"]
    z_top = tgt["z_top"] + tgt["vz"] * t
    w, dep = tgt["w"], tgt["dep"]
    n = tgt["npts"]

    # Radial velocity component (x-dominant scene, ego at origin facing +x)
    vr_true = tgt["vx"]

    if math.hypot(cx, cy) > MAX_RANGE:
        return np.zeros((0, 4))

    pts = []
    for _ in range(n):
        # Random point inside target bounding box
        px = cx + rng.uniform(-dep / 2, dep / 2)
        py = cy + rng.uniform(-w / 2,   w / 2)
        pz = rng.uniform(z_bot, z_top)

        # Sensor-frame spherical coordinates
        r_h    = math.sqrt(px ** 2 + py ** 2)
        r_true = math.sqrt(px ** 2 + py ** 2 + pz ** 2)
        az_true = math.atan2(py, px)
        el_true = math.atan2(pz, r_h)

        # Measurement noise in (R, az, el, vr)
        r_m   = r_true  + rng.normal(0, SIGMA_R)
        az_m  = az_true + rng.normal(0, SIGMA_AZ)
        el_m  = el_true + rng.normal(0, SIGMA_EL)
        vr_m  = vr_true + rng.normal(0, SIGMA_VR)

        if r_m < 0.5 or r_m > MAX_RANGE:
            continue

        # Back to Cartesian
        r_h_m = r_m * math.cos(el_m)
        xm = r_h_m * math.cos(az_m)
        ym = r_h_m * math.sin(az_m)
        zm = r_m   * math.sin(el_m)

        pts.append([xm, ym, zm, vr_m])

    return np.array(pts, dtype=np.float64) if pts else np.zeros((0, 4))


def make_4d_scene(rng: np.random.Generator) -> list:
    """
    Generate N_FRAMES frames of 4D radar point clouds.

    Each frame dict:
      t        : float
      pts_4d   : [N, 4] (x, y, z, vr)
      gt_objs  : list of {id, pos [3], cat, z_top, z_bot, color}
    """
    frames = []
    for fi in range(N_FRAMES):
        t = fi * DT
        all_pts = []
        gt_objs = []

        for tgt in SCENE_TARGETS:
            cx = tgt["x0"] + tgt["vx"] * t
            cy = tgt["y0"] + tgt["vy"] * t
            cz = (tgt["z_bot"] + tgt["z_top"]) / 2.0

            if math.hypot(cx, cy) > MAX_RANGE:
                continue

            pts = generate_target_points(tgt, t, rng)
            if len(pts) > 0:
                all_pts.append(pts)

            gt_objs.append({
                "id":    tgt["id"],
                "pos":   np.array([cx, cy, cz]),
                "cat":   tgt["cat"],
                "z_top": tgt["z_top"],
                "z_bot": tgt["z_bot"],
                "color": tgt["color"],
                "w":     tgt["w"],
                "dep":   tgt["dep"],
            })

        pts_4d = np.vstack(all_pts) if all_pts else np.zeros((0, 4))

        # Sparse clutter (0-2 points per frame)
        nc = rng.integers(0, 3)
        if nc > 0:
            cx_c = rng.uniform(5, 50, nc)
            cy_c = rng.uniform(-20, 20, nc)
            cz_c = rng.uniform(0, 0.3, nc)
            cvr  = rng.normal(0, 0.5, nc)
            clut = np.column_stack([cx_c, cy_c, cz_c, cvr])
            pts_4d = np.vstack([pts_4d, clut]) if len(pts_4d) > 0 else clut

        frames.append({"t": t, "pts_4d": pts_4d, "gt_objs": gt_objs})

    return frames


# =============================================================================
# Section D -- Clustering and height-based classification
# =============================================================================

def cluster_3d(pts: np.ndarray, radius: float = 2.5) -> list:
    """
    Greedy radius-based clustering using XY distance (ignore Z for grouping,
    since elevation noise smears points vertically).

    Returns list of cluster dicts:
      indices  : array of point indices
      pts_xyz  : [K, 3]
      vr_mean  : float
      centroid : [3]
      count    : int
    """
    if len(pts) == 0:
        return []

    used = np.zeros(len(pts), dtype=bool)
    clusters = []

    for i in range(len(pts)):
        if used[i]:
            continue
        dxy = np.hypot(pts[:, 0] - pts[i, 0],
                       pts[:, 1] - pts[i, 1])
        members = np.where((~used) & (dxy < radius))[0]
        used[members] = True

        m_pts = pts[members, :3]
        m_vr  = pts[members, 3]

        clusters.append({
            "indices":  members,
            "pts_xyz":  m_pts,
            "vr_mean":  float(m_vr.mean()),
            "centroid": m_pts.mean(axis=0),
            "count":    len(members),
        })

    return clusters


def classify_cluster(cl: dict) -> str:
    """
    Height-extent + footprint-area based classification.

    Rules:
      z_span > H_LARGE_VEH (2.5m)      -> Large Vehicle
      z_span > H_SMALL_OBJ (1.0m)
        AND footprint > FP_CAR (3 m^2) -> Vehicle (Car/SUV)
      z_span > H_SMALL_OBJ (1.0m)      -> Pedestrian
      else                              -> Cyclist / small object

    Note: height-only classification degrades with range (elevation resolution
    is ~R * SIGMA_EL).  Production systems add micro-Doppler, RCS, and
    learned shape features for robust classification.
    """
    pts  = cl["pts_xyz"]
    if len(pts) < 2:
        return "Unknown"

    z_span    = float(pts[:, 2].max() - pts[:, 2].min())
    x_span    = float(pts[:, 0].max() - pts[:, 0].min())
    y_span    = float(pts[:, 1].max() - pts[:, 1].min())
    footprint = max(x_span * y_span, 0.01)

    if z_span > H_LARGE_VEH:
        return "Large Vehicle"
    elif z_span > H_SMALL_OBJ and footprint > FP_CAR:
        return "Vehicle"
    elif z_span > H_SMALL_OBJ:
        return "Pedestrian"
    else:
        return "Cyclist"


# =============================================================================
# Section E -- 3D EKF single-target tracker
# =============================================================================

class EKFTrack3D:
    """
    Constant-velocity EKF in 3D world frame.
    State: [x, y, z, vx, vy, vz]
    Measurement: [x, y, z]  (cluster centroid position)
    Velocity estimated from dynamics.
    """

    _next_id = 0

    def __init__(self, pos3: np.ndarray, cls_label: str):
        self.track_id  = EKFTrack3D._next_id
        EKFTrack3D._next_id += 1
        self.cls_label = cls_label
        self.miss_count = 0
        self.age        = 0

        # State
        self.x = np.array([pos3[0], pos3[1], pos3[2], 0.0, 0.0, 0.0])

        # Initial covariance
        self.P = np.diag([SIGMA_XY_MEAS**2 * 9,
                          SIGMA_XY_MEAS**2 * 9,
                          SIGMA_Z_MEAS **2 * 9,
                          (SIGMA_VEL_KF * 3)**2,
                          (SIGMA_VEL_KF * 3)**2,
                          (SIGMA_VEL_KF * 3)**2])

        # Measurement noise: [x, y, z]
        self.R = np.diag([SIGMA_XY_MEAS**2,
                          SIGMA_XY_MEAS**2,
                          SIGMA_Z_MEAS **2])

    def predict(self, dt: float):
        F = np.eye(6)
        F[0, 3] = dt; F[1, 4] = dt; F[2, 5] = dt

        Q = np.diag([SIGMA_POS_KF**2, SIGMA_POS_KF**2, SIGMA_POS_KF**2,
                     SIGMA_VEL_KF**2, SIGMA_VEL_KF**2, SIGMA_VEL_KF**2])

        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q
        self.age += 1

    def update(self, pos3: np.ndarray):
        """Linear position update: H = [I_3 | 0_3]."""
        H     = np.zeros((3, 6)); H[:3, :3] = np.eye(3)
        innov = pos3 - H @ self.x
        S     = H @ self.P @ H.T + self.R
        K     = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ innov
        self.P = (np.eye(6) - K @ H) @ self.P
        self.miss_count = 0

    @property
    def pos(self): return self.x[:3].copy()

    @property
    def vel(self): return self.x[3:].copy()


class MultiTargetTracker3D:
    """
    3D multi-target tracker using EKFTrack3D.
    Birth, death, and Hungarian association identical to Phase 18/19 logic.
    """

    def __init__(self):
        self.tracks = []

    def step(self, dt: float, clusters: list) -> list:
        """One frame: predict -> associate -> update -> birth -> kill."""

        # Predict
        for t in self.tracks:
            t.predict(dt)

        if clusters:
            track_pos = np.array([t.pos for t in self.tracks])
            cl_pos    = np.array([c["centroid"] for c in clusters])

            if len(self.tracks) > 0:
                cost = np.linalg.norm(
                    track_pos[:, None, :] - cl_pos[None, :, :], axis=2
                )
                row_ind, col_ind = linear_sum_assignment(cost)

                matched_t = set(); matched_c = set()
                for r, c in zip(row_ind, col_ind):
                    if cost[r, c] <= GATE_3D:
                        self.tracks[r].update(cl_pos[c])
                        self.tracks[r].cls_label = clusters[c]["class_label"]
                        matched_t.add(r); matched_c.add(c)

                for ti in range(len(self.tracks)):
                    if ti not in matched_t:
                        self.tracks[ti].miss_count += 1

                for ci, cl in enumerate(clusters):
                    if ci not in matched_c and cl["count"] >= BIRTH_MIN:
                        t = EKFTrack3D(cl["centroid"], cl["class_label"])
                        self.tracks.append(t)
            else:
                for ci, cl in enumerate(clusters):
                    if cl["count"] >= BIRTH_MIN:
                        self.tracks.append(EKFTrack3D(cl["centroid"],
                                                       cl["class_label"]))

        else:
            for t in self.tracks:
                t.miss_count += 1

        self.tracks = [t for t in self.tracks if t.miss_count <= MAX_MISS]
        return self.tracks


# =============================================================================
# Run simulation + tracking
# =============================================================================

def run_simulation(frames: list) -> list:
    """
    Run 3D IMM tracker over all frames.  Returns list of per-frame history dicts.
    """
    EKFTrack3D._next_id = 0
    tracker = MultiTargetTracker3D()
    history = []
    prev_t  = None

    for frame in frames:
        dt = (frame["t"] - prev_t) if prev_t is not None else DT
        prev_t = frame["t"]

        pts = frame["pts_4d"]

        # Cluster + classify
        clusters = cluster_3d(pts, radius=2.5)
        for cl in clusters:
            cl["class_label"] = classify_cluster(cl)

        # Track
        tracks = tracker.step(dt, clusters)

        history.append({
            "t":        frame["t"],
            "tracks":   [(t.track_id, t.pos.copy(), t.cls_label)
                         for t in tracks],
            "clusters": clusters,
            "gt_objs":  frame["gt_objs"],
        })

    return history


# =============================================================================
# Visualisation
# =============================================================================

def save_beampattern_plot(virt_pos: np.ndarray, path: str):
    """
    3-panel beam pattern figure:
      Left  : Virtual aperture element layout
      Middle: 2D az-el angle FFT power map for a target at (az=15 deg, el=10 deg)
      Right : 1D cuts (az and el) through the FFT peak
    """
    if not _MPL:
        print("[skip] matplotlib not available")
        return

    rng = np.random.default_rng(7)
    AZ_TRUE, EL_TRUE, SNR_DB = 15.0, 10.0, 25.0

    snapshot = simulate_snapshot(AZ_TRUE, EL_TRUE, SNR_DB, rng)
    power_db, az_axis, el_axis = angle_fft_2d(snapshot)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # ---- Panel 1: virtual aperture layout -----------------------------------
    ax = axes[0]
    x_mm = virt_pos[:, :, 0].ravel() * 1e3   # m -> mm
    z_mm = virt_pos[:, :, 1].ravel() * 1e3

    # Color by elevation row
    iel_idx = np.tile(np.arange(NEL_VIRT), NAZ_VIRT)
    sc = ax.scatter(x_mm, z_mm, c=iel_idx, cmap="plasma",
                    s=120, edgecolors="k", linewidths=0.5, zorder=3)
    plt.colorbar(sc, ax=ax, label="Elevation row index")
    ax.set_xlabel("Azimuth position [mm]")
    ax.set_ylabel("Elevation position [mm]")
    ax.set_title(
        f"MIMO Virtual Aperture\n"
        f"{NAZ_VIRT} az x {NEL_VIRT} el = {NAZ_VIRT*NEL_VIRT} elements\n"
        f"d = lambda/2 = {D*1e3:.2f} mm  (fc={FC/1e9:.0f} GHz)"
    )
    ax.grid(True, alpha=0.3)
    ax.set_aspect("equal", "box")

    # ---- Panel 2: 2D angle FFT map ------------------------------------------
    ax = axes[1]
    # Clip to +-60 deg for display
    az_mask = (az_axis >= -60) & (az_axis <= 60)
    el_mask = (el_axis >= -30) & (el_axis <= 30)
    P_show  = power_db[np.ix_(az_mask, el_mask)]

    im = ax.imshow(
        P_show.T,
        origin="lower",
        aspect="auto",
        extent=[az_axis[az_mask][0], az_axis[az_mask][-1],
                el_axis[el_mask][0], el_axis[el_mask][-1]],
        vmin=-40, vmax=0,
        cmap="inferno",
    )
    plt.colorbar(im, ax=ax, label="Power [dB]")
    ax.axvline(AZ_TRUE, color="cyan",  lw=1.5, ls="--", label=f"True az={AZ_TRUE:.0f}deg")
    ax.axhline(EL_TRUE, color="lime",  lw=1.5, ls="--", label=f"True el={EL_TRUE:.0f}deg")
    ax.plot(AZ_TRUE, EL_TRUE, "w+", ms=14, mew=2.5, zorder=5)
    ax.set_xlabel("Azimuth [deg]")
    ax.set_ylabel("Elevation [deg]")
    az_res = 2 * math.degrees(math.asin(1 / NAZ_VIRT))
    el_res = 2 * math.degrees(math.asin(1 / NEL_VIRT))
    ax.set_title(
        f"2D Angle FFT  (SNR={SNR_DB:.0f} dB)\n"
        f"Target: az={AZ_TRUE:.0f}deg  el={EL_TRUE:.0f}deg\n"
        f"Resolution: az~{az_res:.1f}deg  el~{el_res:.1f}deg  (Rayleigh, 2D Hann)"
    )
    ax.legend(fontsize=8)

    # ---- Panel 3: 1D cuts ---------------------------------------------------
    ax = axes[2]
    # Azimuth cut at true elevation
    el_peak_idx = int(np.argmin(np.abs(el_axis - EL_TRUE)))
    az_cut = power_db[:, el_peak_idx]
    # Elevation cut at true azimuth
    az_peak_idx = int(np.argmin(np.abs(az_axis - AZ_TRUE)))
    el_cut = power_db[az_peak_idx, :]

    ax.plot(az_axis[az_mask], az_cut[az_mask], "b-",  lw=1.5, label="Azimuth cut")
    ax.plot(el_axis[el_mask], el_cut[el_mask], "r--", lw=1.5, label="Elevation cut")
    ax.axhline(-3, color="gray", lw=0.8, ls=":", alpha=0.7, label="-3 dB")
    ax.axhline(-13, color="gray", lw=0.8, ls="-.", alpha=0.5, label="-13 dB sidelobe")
    ax.set_xlabel("Angle [deg]")
    ax.set_ylabel("Power [dB]")
    ax.set_ylim(-50, 5)
    ax.set_title(
        "1D Angle Cuts\n"
        f"Azimuth mainlobe: ~{az_res:.1f}deg FWHM\n"
        f"Elevation mainlobe: ~{el_res:.1f}deg FWHM"
    )
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    plt.suptitle(
        "Phase 20 -- 4D Imaging Radar: MIMO Virtual Aperture & 2D Beam Pattern\n"
        f"Array: Ntx=8 (2az x 4el), Nrx=8  ->  Virtual: {NAZ_VIRT}az x {NEL_VIRT}el",
        fontsize=11
    )
    plt.tight_layout()
    plt.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


def save_pointcloud_plot(frames: list, path: str):
    """
    2-panel point cloud figure (single representative frame, frame 0).
      Left  : BEV (X-Y), points colored by height Z
      Right : Side elevation (X-Z), points colored by classification label
    """
    if not _MPL:
        return

    # Use frame at index 5 (a few frames in, targets have moved slightly)
    frame = frames[min(5, len(frames) - 1)]
    pts   = frame["pts_4d"]
    gt    = frame["gt_objs"]
    t     = frame["t"]

    clusters = cluster_3d(pts, radius=2.5)
    for cl in clusters:
        cl["class_label"] = classify_cluster(cl)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # ---- Left: BEV colored by height ----------------------------------------
    ax = axes[0]
    if len(pts) > 0:
        sc = ax.scatter(pts[:, 0], pts[:, 1],
                        c=pts[:, 2], cmap="RdYlGn_r",
                        vmin=0, vmax=4, s=18, alpha=0.75, zorder=3)
        plt.colorbar(sc, ax=ax, label="Height Z [m]")

    # GT bounding boxes (BEV footprint)
    for g in gt:
        cx, cy = g["pos"][0], g["pos"][1]
        rect = mpatches.FancyBboxPatch(
            (cx - g["dep"] / 2, cy - g["w"] / 2),
            g["dep"], g["w"],
            boxstyle="round,pad=0.1",
            linewidth=1.8, edgecolor=g["color"], facecolor="none",
            linestyle="--", zorder=4,
        )
        ax.add_patch(rect)
        ax.text(cx, cy + g["w"] / 2 + 0.3, g["cat"],
                ha="center", fontsize=8, color=g["color"], fontweight="bold")

    ax.set_xlabel("X [m] (range)"); ax.set_ylabel("Y [m] (cross-range)")
    ax.set_title(f"BEV: color = height Z  (t={t:.2f}s)\n"
                 "Dashed box = ground-truth footprint")
    ax.grid(True, alpha=0.3); ax.set_aspect("equal", "box")
    ax.set_xlim(-2, 50); ax.set_ylim(-20, 18)

    # ---- Right: side elevation (X-Z) colored by class -----------------------
    ax = axes[1]

    for cl in clusters:
        p3  = cl["pts_xyz"]
        lbl = cl["class_label"]
        col = CLASS_COLORS.get(lbl, "#9E9E9E")
        ax.scatter(p3[:, 0], p3[:, 2], c=col, s=18, alpha=0.80, zorder=3)

    # GT height boxes in XZ plane
    for g in gt:
        cx = g["pos"][0]
        ax.add_patch(mpatches.FancyBboxPatch(
            (cx - g["dep"] / 2, g["z_bot"]),
            g["dep"], g["z_top"] - g["z_bot"],
            boxstyle="round,pad=0.05",
            linewidth=1.8, edgecolor=g["color"], facecolor="none",
            linestyle="--", zorder=4,
        ))
        ax.text(cx, g["z_top"] + 0.15, g["cat"],
                ha="center", fontsize=8, color=g["color"], fontweight="bold")

    # Classification legend
    patches = [mpatches.Patch(color=v, label=k) for k, v in CLASS_COLORS.items()
               if k != "Unknown"]
    ax.legend(handles=patches, fontsize=8, loc="upper right")

    ax.set_xlabel("X [m] (range)"); ax.set_ylabel("Z [m] (height)")
    ax.set_title(f"Side Elevation: color = classified label  (t={t:.2f}s)\n"
                 "Shows height profiles enabling classification")
    ax.grid(True, alpha=0.3)
    ax.set_xlim(-2, 50); ax.set_ylim(-1.5, 6.5)

    plt.suptitle(
        "Phase 20 -- 4D Radar 3D Point Cloud\n"
        "4D adds elevation -> height profile visible (impossible with traditional 3D radar)",
        fontsize=11
    )
    plt.tight_layout()
    plt.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


def save_tracking_plot(history: list, path: str):
    """
    2-panel tracking plot over all N_FRAMES:
      Left  : BEV track history (X-Y), colored by class
      Right : Elevation track history (X-Z), colored by class
    """
    if not _MPL:
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    cmap = plt.get_cmap("tab10")

    # Collect per-track history
    trk_history = {}   # tid -> {pos_list, cls_label}
    gt_history  = {}   # gt_id -> pos_list

    for frame in history:
        for tid, pos, cls in frame["tracks"]:
            if tid not in trk_history:
                trk_history[tid] = {"pos": [], "cls": cls}
            trk_history[tid]["pos"].append(pos)
            trk_history[tid]["cls"] = cls   # latest label

        for g in frame["gt_objs"]:
            gt_history.setdefault(g["id"], {"pos": [], "color": g["color"]})
            gt_history[g["id"]]["pos"].append(g["pos"].copy())

    # ---- Both panels --------------------------------------------------------
    for panel_idx, (ax, xlabel, ylabel, xi, yi) in enumerate([
        (axes[0], "X [m] (range)",   "Y [m] (cross-range)", 0, 1),
        (axes[1], "X [m] (range)",   "Z [m] (height)",      0, 2),
    ]):
        # GT paths (dashed)
        for gid, gh in gt_history.items():
            arr = np.array(gh["pos"])
            ax.plot(arr[:, xi], arr[:, yi], "--", color=gh["color"],
                    lw=1.5, alpha=0.55, label=f"GT {gid}")
            ax.plot(arr[0, xi], arr[0, yi], "o",  color=gh["color"], ms=7, zorder=4)
            ax.plot(arr[-1, xi], arr[-1, yi], "s", color=gh["color"], ms=7, zorder=4)

        # Track paths (solid)
        for i, (tid, th) in enumerate(trk_history.items()):
            arr = np.array(th["pos"])
            cls = th["cls"]
            col = CLASS_COLORS.get(cls, cmap(i % 10))
            ax.plot(arr[:, xi], arr[:, yi], "-", color=col, lw=2, alpha=0.85)
            ax.plot(arr[0, xi], arr[0, yi],  "^", color=col, ms=8, zorder=5)
            ax.plot(arr[-1, xi], arr[-1, yi], "D", color=col, ms=7, zorder=5)
            # Label at track end
            ax.annotate(
                f"T{tid}\n{cls}",
                (arr[-1, xi], arr[-1, yi]),
                textcoords="offset points", xytext=(6, 4),
                fontsize=7, color=col,
            )

        ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)

        if panel_idx == 0:
            ax.set_xlim(-2, 40); ax.set_ylim(-18, 16)
            ax.set_title("BEV Track History\n"
                         "solid=EKF track  dashed=GT  ^=start  square=end")
        else:
            ax.set_xlim(-2, 40); ax.set_ylim(-1.5, 5.5)
            ax.set_title("Elevation Track History\n"
                         "3D EKF estimates height Z from elevation angle")

    # Class legend
    patches = [mpatches.Patch(color=v, label=k)
               for k, v in CLASS_COLORS.items() if k != "Unknown"]
    axes[0].legend(handles=patches, fontsize=8, loc="upper right")

    t_total = history[-1]["t"]
    plt.suptitle(
        f"Phase 20 -- 4D Radar 3D EKF Tracking  ({N_FRAMES} frames, dt={DT}s, "
        f"total {t_total:.1f}s)\n"
        "State: [x, y, z, vx, vy, vz]  --  elevation gives height trajectory",
        fontsize=11
    )
    plt.tight_layout()
    plt.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


# =============================================================================
# Main
# =============================================================================

def main():
    SEP = "=" * 64
    print(SEP)
    print("  Phase 20 -- 4D Imaging Radar: Elevation + Classification")
    print(SEP)

    rng = np.random.default_rng(42)

    # ---- Array geometry ------------------------------------------------
    print("\n[Array] Building MIMO virtual aperture...")
    virt_pos = build_virtual_aperture()
    az_span_mm = virt_pos[:, 0, 0].max() * 1e3
    el_span_mm = virt_pos[0, :, 1].max() * 1e3
    print(f"  Virtual aperture: {NAZ_VIRT} az x {NEL_VIRT} el = "
          f"{NAZ_VIRT*NEL_VIRT} elements")
    print(f"  Azimuth span : {az_span_mm:.2f} mm  "
          f"-> az resolution ~{2*math.degrees(math.asin(1/NAZ_VIRT)):.1f} deg (Rayleigh)")
    print(f"  Elevation span: {el_span_mm:.2f} mm  "
          f"-> el resolution ~{2*math.degrees(math.asin(1/NEL_VIRT)):.1f} deg (Rayleigh)")

    # ---- Scene simulation -----------------------------------------------
    print(f"\n[Scene] Generating {N_FRAMES} frames  (dt={DT}s, "
          f"total {N_FRAMES*DT:.1f}s) ...")
    frames = make_4d_scene(rng)

    total_pts = sum(len(f["pts_4d"]) for f in frames)
    print(f"  Total 4D points: {total_pts}  "
          f"(avg {total_pts/N_FRAMES:.1f}/frame)")

    # Print per-frame point count (first 5)
    for fi in range(min(5, N_FRAMES)):
        n = len(frames[fi]["pts_4d"])
        gt_ids = [g["id"] for g in frames[fi]["gt_objs"]]
        print(f"  Frame {fi:2d}  t={frames[fi]['t']:.2f}s  "
              f"pts={n:3d}  targets={gt_ids}")

    # ---- Classification summary (frame 0) --------------------------------
    print("\n[Classification] Cluster results -- frame 0:")
    f0_clusters = cluster_3d(frames[0]["pts_4d"], radius=2.5)
    for cl in f0_clusters:
        cl["class_label"] = classify_cluster(cl)

    print(f"  {'Centroid (x,y,z)':>30s}  {'count':>5s}  {'label':>15s}")
    print("  " + "-" * 60)
    for cl in sorted(f0_clusters, key=lambda c: -c["count"]):
        cx, cy, cz = cl["centroid"]
        print(f"  ({cx:5.1f},{cy:5.1f},{cz:5.2f})              "
              f"{cl['count']:>5d}  {cl['class_label']:>15s}")

    # ---- Classification accuracy (over all frames) -----------------------
    print("\n[Classification] Per-class accuracy over all frames:")
    correct = {t["cat"]: 0 for t in SCENE_TARGETS}
    total   = {t["cat"]: 0 for t in SCENE_TARGETS}

    for frame in frames:
        clusters = cluster_3d(frame["pts_4d"], radius=2.5)
        for cl in clusters:
            cl["class_label"] = classify_cluster(cl)

        for g in frame["gt_objs"]:
            # Find nearest cluster
            if not clusters:
                continue
            gt_pos = g["pos"]
            dists  = [float(np.linalg.norm(cl["centroid"] - gt_pos))
                      for cl in clusters]
            best_cl = clusters[int(np.argmin(dists))]
            if min(dists) < 3.0:
                total[g["cat"]] = total.get(g["cat"], 0) + 1
                if best_cl["class_label"] == g["cat"]:
                    correct[g["cat"]] = correct.get(g["cat"], 0) + 1

    print(f"  {'Class':>15s}  {'Correct':>8s}  {'Total':>8s}  {'Accuracy':>10s}")
    print("  " + "-" * 48)
    for cat, tot in total.items():
        cor = correct.get(cat, 0)
        acc = cor / tot if tot > 0 else 0.0
        print(f"  {cat:>15s}  {cor:>8d}  {tot:>8d}  {acc:>9.1%}")

    # ---- 3D tracking ----------------------------------------------------
    print("\n[Tracking] Running 3D EKF tracker ...")
    history = run_simulation(frames)

    n_total_tracks = len({entry[0] for h in history for entry in h["tracks"]})
    n_targets      = len(SCENE_TARGETS)
    print(f"  Targets: {n_targets}  |  Tracks created: {n_total_tracks}")

    # Track lifetime summary
    trk_life = {}
    for h in history:
        for tid, pos, cls in h["tracks"]:
            trk_life[tid] = trk_life.get(tid, 0) + 1

    print(f"  Track ID  Frames  Class")
    for tid, frames_alive in sorted(trk_life.items()):
        cls = next(
            (entry[2] for h in history for entry in h["tracks"] if entry[0] == tid),
            "?"
        )
        print(f"    T{tid:<3d}    {frames_alive:>4d}   {cls}")

    # ---- Save plots -------------------------------------------------------
    out_dir = os.path.dirname(os.path.abspath(__file__))
    print("\n[Plots] Saving output figures...")

    save_beampattern_plot(virt_pos,
                          os.path.join(out_dir, "radar_4d_beampattern.png"))
    save_pointcloud_plot(frames,
                         os.path.join(out_dir, "radar_4d_pointcloud.png"))
    save_tracking_plot(history,
                       os.path.join(out_dir, "radar_4d_tracking.png"))

    print(f"\n{SEP}")
    print("Key insights:")
    print("  1. MIMO virtual aperture (64 elements) gives 2D angle resolution:")
    print(f"     Az: ~{2*math.degrees(math.asin(1/NAZ_VIRT)):.1f} deg, "
          f"El: ~{2*math.degrees(math.asin(1/NEL_VIRT)):.1f} deg (Rayleigh, 2D Hann)")
    print("  2. Elevation angle -> z-coordinate -> height profile per cluster")
    print("  3. Height + footprint rules classify pedestrian / car / truck / cyclist")
    print("     without camera -- 4D radar provides class hints in fog/rain/night")
    print("  4. 3D EKF tracks full [x,y,z,vx,vy,vz] state -- height maintained")
    print("     through occlusion via constant-velocity dynamics")
    print(f"  5. Elevation noise (sigma_el={math.degrees(SIGMA_EL):.1f} deg) is the "
          f"limiting factor -- more el elements improves classification range")
    print(SEP)


if __name__ == "__main__":
    main()
