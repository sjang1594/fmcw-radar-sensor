"""
FMCW Radar Phase 7 — Multi-Target Kalman Tracking Demo
=======================================================
Simulates 60 frames of a moving-target scene using synthetic hit arrays,
runs the full GPU radar pipeline each frame, then tracks detections with
the RadarTracker Kalman filter.

Scene (single front-facing sensor at origin):
  T1 : static    at (15,  0) m
  T2 : moving    (10, -7) → (10, -1) m  at +2.0 m/s in Y  (crossing target)
  T3 : approaching (30, 4)  → (15,  4) m  at -3.0 m/s in X  (closing target)

Pipeline per frame:
  synthetic hit arrays → GpuSignalProcessor.process_gpu()
  → CA-CFAR detections → MUSIC DOA azimuth
  → world-frame projection (sensor at origin, facing +X)
  → RadarTracker.update(detections)

Output:
  standalone/track_demo.png — bird's-eye view: true trajectories, raw
                              measurements, Kalman track estimates

Run:
  isaac-sim-standalone-5.1.0\\python.bat standalone\\track_demo.py
"""

import sys, os, time
import numpy as np

# ── Paths ─────────────────────────────────────────────────────────────────────

_ISAAC_ROOT = r"C:\isaacsim\isaac-sim-standalone-5.1.0"
_WARP_PATH  = os.path.join(_ISAAC_ROOT, "extscache", "omni.warp.core-1.8.2+wx64")
if os.path.exists(_WARP_PATH) and _WARP_PATH not in sys.path:
    sys.path.insert(0, _WARP_PATH)

_EXT_PATH = os.path.join(os.path.dirname(__file__), "..", "exts", "fmcw.radar.sensor")
if _EXT_PATH not in sys.path:
    sys.path.insert(0, _EXT_PATH)

import warp as wp
import torch

from fmcw.radar.sensor.radar_params import FMCWRadarParams
from fmcw.radar.sensor.gpu_signal_processor import GpuSignalProcessor
from fmcw.radar.sensor.tracker import RadarTracker, Track


# ── Simulation parameters ─────────────────────────────────────────────────────

N_FRAMES  = 60          # total frames
DT        = 1.0 / 20.0  # 20 Hz — 3 seconds of simulated time

# Sensor: at origin, facing +X → world projection is trivial (identity)
SENSOR_POS  = np.array([0.0, 0.0, 0.0])
SENSOR_QUAT = np.array([0.0, 0.0, 0.0, 1.0])   # [x,y,z,w]

# Target motion: (start_xy, velocity_xy, label, color)
TARGETS_DEF = [
    # x0,  y0   vx    vy    label           color
    (15.0,  0.0, 0.0,  0.0, "T1 static",   "#FFD600"),
    (10.0, -7.0, 0.0, +2.0, "T2 crossing", "#00E676"),
    (30.0,  4.0,-3.0,  0.0, "T3 closing",  "#FF5722"),
]

# Radar noise seed (deterministic demo)
np.random.seed(42)


# ── Scene helpers ─────────────────────────────────────────────────────────────

def target_positions(frame: int) -> list[tuple]:
    """Return [(x, y, z, vel_radial) ...] for each target at this frame."""
    t = frame * DT
    positions = []
    for x0, y0, vx, vy, lbl, _ in TARGETS_DEF:
        x   = x0 + vx * t
        y   = y0 + vy * t
        # Radial velocity toward sensor at origin: v_r = -(v · r̂) where r̂ = (x,y)/R
        r   = np.hypot(x, y)
        vr  = -(vx * x + vy * y) / max(r, 1e-3)   # positive = approaching
        positions.append((x, y, 0.5, float(vr)))
    return positions


def make_hits(positions: list, n_rays: int) -> tuple:
    """Build Warp GPU arrays from target positions (XY world → sensor-local az/range)."""
    hit_dist_np = np.full(n_rays, -1.0, dtype=np.float32)
    hit_amp_np  = np.zeros(n_rays, dtype=np.float32)
    hit_vel_np  = np.zeros(n_rays, dtype=np.float32)
    ray_dirs_np = np.zeros((n_rays, 3), dtype=np.float32)

    for i, (x, y, z, vr) in enumerate(positions):
        r      = float(np.hypot(x, y))
        az_rad = float(np.arctan2(y, x))
        hit_dist_np[i] = r
        hit_amp_np[i]  = 1.0                                  # unit RCS
        hit_vel_np[i]  = vr
        ray_dirs_np[i] = [np.cos(az_rad), np.sin(az_rad), 0.0]

    return (
        wp.array(hit_dist_np, dtype=float),
        wp.array(hit_amp_np,  dtype=float),
        wp.array(hit_vel_np,  dtype=float),
        wp.array(ray_dirs_np, dtype=wp.vec3),
    )


def project_to_world(detections: list, doa_deg: list) -> list:
    """
    Project sensor-frame (range, vel, power) detections to world XY
    using MUSIC DOA azimuth.  Sensor at origin facing +X → trivial:
      x_w = R * cos(az),  y_w = R * sin(az)
    """
    world = []
    for i, (r, v, p) in enumerate(detections):
        az = float(doa_deg[i]) if i < len(doa_deg) else 0.0
        x  = r * np.cos(np.deg2rad(az))
        y  = r * np.sin(np.deg2rad(az))
        world.append((x, y, 0.0, v, p, "radar"))
    return world


# ── Main simulation loop ──────────────────────────────────────────────────────

def main():
    print("=== FMCW Radar Phase 7 — Multi-Target Tracking Demo ===\n")

    wp.init()
    torch.cuda.set_device(0)
    print(f"GPU : {torch.cuda.get_device_name(0)}\n")

    params   = FMCWRadarParams()
    gpu_proc = GpuSignalProcessor(params)
    n_rays   = params.n_rays_az * params.n_rays_el

    tracker = RadarTracker(
        dt        = DT,
        q_pos     = 0.1,
        q_vel     = 2.0,
        r_pos     = params.range_resolution ** 2,   # ≈ (0.30 m)²
        gate_dist = 5.0,
    )

    # Warmup
    print("Warmup (JIT compile)...")
    dummy = make_hits(target_positions(0), n_rays)
    for _ in range(3):
        gpu_proc.process_gpu(*dummy)
        torch.cuda.synchronize()
    print("  Done.\n")

    # ── Per-frame buffers for plotting ────────────────────────────────────────
    # true_traj[i]  = list of (x, y) per frame  (one per target)
    # meas_xy       = all raw measurement positions  (scattered)
    # track_hist    = {track_id: [(x,y), ...]}

    true_traj = [[] for _ in TARGETS_DEF]
    meas_xy   = []     # [(x, y, frame)]
    track_hist: dict[int, list] = {}

    print(f"Simulating {N_FRAMES} frames ({DT*N_FRAMES:.1f}s @ {1/DT:.0f} Hz)...\n")
    print(f"  {'Frame':>5}  {'Dets':>4}  {'Trks':>4}  "
          f"{'Track IDs':>24}  {'ms':>6}")
    print("  " + "─" * 54)

    t_total = time.perf_counter()

    for frame in range(N_FRAMES):
        # True positions this frame
        positions = target_positions(frame)
        for ti, (x, y, *_) in enumerate(positions):
            true_traj[ti].append((x, y))

        # Build synthetic hits
        hits   = make_hits(positions, n_rays)
        result = gpu_proc.process_gpu(*hits)
        torch.cuda.synchronize()

        dets = result.get("detections",   [])
        doa  = result.get("doa_azimuths", [])

        # Project to world frame
        w_dets = project_to_world(dets, doa)
        for (x, y, *_) in w_dets:
            meas_xy.append((x, y, frame))

        # Update tracker
        confirmed = tracker.update(w_dets)
        for t in tracker.all_tracks:
            if t.id not in track_hist:
                track_hist[t.id] = []
            track_hist[t.id].append((float(t.state[0]), float(t.state[1])))

        if frame % 10 == 0 or frame == N_FRAMES - 1:
            ids = " ".join(f"#{t.id}{'*' if t.confirmed else ''}"
                           for t in tracker.all_tracks[:6])
            print(f"  {frame:>5}  {len(dets):>4}  {len(confirmed):>4}  "
                  f"{ids:<24}  (live)")

    elapsed = (time.perf_counter() - t_total) * 1000.0
    print(f"\n  Total: {elapsed:.1f} ms  ({elapsed/N_FRAMES:.2f} ms/frame avg)")

    # ── Final track summary ───────────────────────────────────────────────────
    all_final = tracker.all_tracks
    print(f"\nFinal tracks ({len(all_final)} total):")
    for t in all_final:
        print(f"  {t}")

    # ── Plot ─────────────────────────────────────────────────────────────────
    out = os.path.join(os.path.dirname(__file__), "track_demo.png")
    try:
        plot_results(true_traj, meas_xy, track_hist, all_final, params, out)
    except Exception as e:
        print(f"[Plot] {e}")

    print("\n=== Tracking Demo Complete ===")
    print(f"{N_FRAMES} frames  |  {len(TARGETS_DEF)} targets  |  "
          f"{len(all_final)} final tracks")
    print("Kalman filter: constant-velocity, nearest-neighbour association")


# ── Plot ──────────────────────────────────────────────────────────────────────

def plot_results(
    true_traj:  list,
    meas_xy:    list,
    track_hist: dict,
    final_tracks: list,
    params:     FMCWRadarParams,
    out_path:   str,
):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches

    TARGET_COLORS = [d[5] for d in TARGETS_DEF]
    TRACK_COLORS  = ["#2196F3", "#9C27B0", "#00BCD4", "#FF9800",
                     "#E91E63", "#607D8B"]

    fig, axes = plt.subplots(1, 2, figsize=(16, 8))

    # ── Left: bird's-eye view ─────────────────────────────────────────────────
    ax = axes[0]

    # Measurement scatter (faint)
    if meas_xy:
        mx  = [m[0] for m in meas_xy]
        my  = [m[1] for m in meas_xy]
        mfr = [m[2] for m in meas_xy]
        ax.scatter(mx, my, c=mfr, cmap="Greys", s=15, alpha=0.45,
                   zorder=2, label="Raw measurements")

    # True trajectories
    legend_patches = []
    for ti, (traj, (_, _, _, _, lbl, col)) in enumerate(
            zip(true_traj, TARGETS_DEF)):
        if not traj:
            continue
        xs, ys = zip(*traj)
        ax.plot(xs, ys, "-", color=col, lw=2.5, zorder=4, alpha=0.9)
        ax.plot(xs[0],  ys[0],  "o", color=col, ms=9, zorder=5)   # start
        ax.plot(xs[-1], ys[-1], "s", color=col, ms=9, zorder=5)   # end
        # Velocity arrow at midpoint
        mid  = len(traj) // 2
        if len(traj) > 1:
            dx = xs[min(mid+1, len(xs)-1)] - xs[mid]
            dy = ys[min(mid+1, len(ys)-1)] - ys[mid]
            ax.annotate("", xy=(xs[mid]+dx*3, ys[mid]+dy*3), xytext=(xs[mid], ys[mid]),
                        arrowprops=dict(arrowstyle="->", color=col, lw=1.5))
        legend_patches.append(mpatches.Patch(color=col, label=f"{lbl} (true)"))

    # Kalman track estimates
    for i, (tid, hist) in enumerate(track_hist.items()):
        col  = TRACK_COLORS[i % len(TRACK_COLORS)]
        if not hist:
            continue
        xs, ys = zip(*hist)
        ax.plot(xs, ys, "--", color=col, lw=1.8, zorder=3, alpha=0.85)
        ax.plot(xs[-1], ys[-1], "^", color=col, ms=10, zorder=6,
                markeredgecolor="white", markeredgewidth=0.8)
        legend_patches.append(
            plt.Line2D([0],[0], ls="--", color=col, lw=2,
                       label=f"Track #{tid} (Kalman)")
        )

    # Sensor marker
    ax.plot(0, 0, "D", ms=12, color="#F44336", zorder=7,
            markeredgecolor="white", label="Sensor")
    ax.annotate("sensor\n(origin)", (0, 0),
                textcoords="offset points", xytext=(6, -18),
                fontsize=8, color="#F44336")

    # FOV cone
    fov_half = np.deg2rad(params.fov_azimuth_deg / 2.0)
    r_display = params.max_range
    fov_angs  = np.linspace(-fov_half, fov_half, 40)
    fov_xs    = [0] + [r_display * np.cos(a) for a in fov_angs] + [0]
    fov_ys    = [0] + [r_display * np.sin(a) for a in fov_angs] + [0]
    ax.fill(fov_xs, fov_ys, alpha=0.05, color="#2196F3", zorder=1)
    ax.plot(fov_xs, fov_ys, color="#2196F3", lw=0.6, alpha=0.4)

    legend_patches += [
        mpatches.Patch(color="#888888", alpha=0.5, label="Raw measurements"),
        plt.Line2D([0],[0], marker="D", color="w",
                   markerfacecolor="#F44336", ms=10, label="Sensor"),
    ]

    ax.set_xlim(-5, 38); ax.set_ylim(-12, 12)
    ax.set_xlabel("World X [m]"); ax.set_ylabel("World Y [m]")
    ax.set_title(
        f"Bird's-Eye: True Trajectories (solid) vs Kalman Tracks (dashed)\n"
        f"{N_FRAMES} frames @ {1/DT:.0f} Hz  |  "
        f"circle=start  square=end  triangle=current estimate"
    )
    ax.legend(handles=legend_patches, loc="upper left", fontsize=8)
    ax.grid(True, alpha=0.25)

    # ── Right: position error per track ───────────────────────────────────────
    ax2 = axes[1]

    # Match each track to nearest true trajectory by final position
    for i, (tid, hist) in enumerate(track_hist.items()):
        if len(hist) < 3:
            continue
        col = TRACK_COLORS[i % len(TRACK_COLORS)]
        # Find which true trajectory this track follows (nearest at frame 0)
        start_x, start_y = hist[0]
        best_ti  = 0
        best_d   = np.inf
        for ti, traj in enumerate(true_traj):
            if traj:
                d = np.hypot(traj[0][0] - start_x, traj[0][1] - start_y)
                if d < best_d:
                    best_d, best_ti = d, ti

        # Compute position error at each frame (offset by track birth)
        n_hist   = len(hist)
        true_sub = true_traj[best_ti]
        offset   = max(0, len(true_sub) - n_hist)
        errors   = []
        frames   = []
        for k, (hx, hy) in enumerate(hist):
            true_k = k + offset
            if true_k < len(true_sub):
                tx, ty = true_sub[true_k]
                errors.append(np.hypot(hx - tx, hy - ty))
                frames.append(k + offset)

        if errors:
            ax2.plot(frames, errors, "-", color=col, lw=1.8,
                     label=f"Track #{tid} → {TARGETS_DEF[best_ti][4]}")

    ax2.axhline(params.range_resolution, color="gray", ls="--", lw=1,
                label=f"Range res ({params.range_resolution:.2f} m)")
    ax2.set_xlabel("Frame")
    ax2.set_ylabel("Position Error [m]")
    ax2.set_title(
        "Kalman Track Position Error vs True Trajectory\n"
        f"(converges after {Track.MIN_HITS} hits; dashed = range resolution)"
    )
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim(bottom=0)

    fig.suptitle(
        "FMCW Radar — Constant-Velocity Kalman Multi-Target Tracker\n"
        f"N_rx={params.n_virtual_rx}  MUSIC DOA 0.5° res  "
        f"gate={5.0} m  MIN_HITS={Track.MIN_HITS}  MAX_MISSES={Track.MAX_MISSES}",
        fontsize=12, fontweight="bold",
    )
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\n  Plot saved -> {os.path.abspath(out_path)}")


if __name__ == "__main__":
    main()
