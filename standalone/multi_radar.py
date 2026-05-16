"""
FMCW Radar Phase 6 — Multi-Sensor Vehicle Radar Array Demo
============================================================
Demonstrates a 4-sensor vehicle radar array with shared Warp BVH,
per-sensor GPU pipelines, and world-frame detection fusion.

Sensor layout (vehicle at origin, facing +X):

          +Y
   [left]  ↑  [front]
   (0,1.5) |  (2.5,0)
   fwd=+Y  |  fwd=+X
  ─────────+─────────→ +X
           |
   (0,-1.5)|  (-2.5,0)
   [right] |  [rear]
   fwd=-Y     fwd=-X

Scene: 5 static box targets placed in the sensors' FOVs.

Pipeline per sensor (no USD/Isaac Sim required):
  Warp ray cast (shared BVH) → hit_vel=0 → GpuSignalProcessor.process_gpu()
  → CA-CFAR detections → MUSIC DOA azimuth → world-frame projection

Output:
  standalone/multi_radar.png — bird's-eye view: sensors, FOVs, targets, detections

Run:
  isaac-sim-standalone-5.1.0\\python.bat standalone\\multi_radar.py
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
from fmcw.radar.sensor.radar_array import _quat_rotate, _project_detections

# Re-use Warp kernels + geometry builders from warp_radar.py
sys.path.insert(0, os.path.dirname(__file__))
import importlib.util
_spec = importlib.util.spec_from_file_location(
    "warp_radar", os.path.join(os.path.dirname(__file__), "warp_radar.py")
)
_wr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_wr)
generate_rays_kernel = _wr.generate_rays_kernel
cast_rays_kernel     = _wr.cast_rays_kernel
make_box_np          = _wr.make_box_np
make_ground_np       = _wr.make_ground_np


# ── Sensor array configuration ────────────────────────────────────────────────
# pos_world [m], quat [x,y,z,w]

SENSORS = [
    # name     pos [x,y,z]          quat [x,y,z,w]                direction
    ("front",  [ 2.5,  0.0,  0.3], [0.0,  0.0,  0.0,      1.0 ]),  # +X
    ("rear",   [-2.5,  0.0,  0.3], [0.0,  0.0,  1.0,      0.0 ]),  # -X (180° Z)
    ("left",   [ 0.0,  1.5,  0.3], [0.0,  0.0,  0.70711,  0.70711]),# +Y (90° Z)
    ("right",  [ 0.0, -1.5,  0.3], [0.0,  0.0, -0.70711,  0.70711]),# -Y (−90° Z)
]

SENSOR_COLORS = {
    "front": "#2196F3",   # blue
    "rear":  "#FF5722",   # red-orange
    "left":  "#4CAF50",   # green
    "right": "#9C27B0",   # purple
}

# ── Scene: 5 static box targets ───────────────────────────────────────────────
# (center [x,y,z], half_extents [x,y,z], label)

TARGETS = [
    (( 12.0,   0.0,  0.5), (0.5, 0.5, 0.5), "T1 (front)"),
    ((-10.0,   0.0,  0.5), (0.5, 0.5, 0.5), "T2 (rear)"),
    ((  0.0,   8.0,  0.5), (0.5, 0.5, 0.5), "T3 (left)"),
    ((  0.0,  -8.0,  0.5), (0.5, 0.5, 0.5), "T4 (right)"),
    (( 10.0,   4.0,  0.5), (0.5, 0.5, 0.5), "T5 (front-L)"),
]


# ── Scene geometry ─────────────────────────────────────────────────────────────

def build_multi_scene():
    """Ground plane + 5 target boxes → concatenated verts/indices for shared BVH."""
    all_v, all_i, offset = [], [], 0
    gv, gi = make_ground_np(size=200.0)
    all_v.append(gv); all_i.append(gi + offset); offset += len(gv)
    for (center, half, _) in TARGETS:
        v, i = make_box_np(center, half)
        all_v.append(v); all_i.append(i + offset); offset += len(v)
    return np.concatenate(all_v), np.concatenate(all_i)


# ── Per-sensor pipeline ────────────────────────────────────────────────────────

def run_sensor(
    name:      str,
    pos_np:    np.ndarray,      # [3] world position
    quat_np:   np.ndarray,      # [4] [x,y,z,w]
    warp_mesh: wp.Mesh,
    params:    FMCWRadarParams,
    gpu_proc:  GpuSignalProcessor,
) -> dict:
    """
    Run one full radar frame for a single sensor against the shared BVH.
    Returns process_gpu() result dict augmented with 'world_detections'.
    """
    n_rays = params.n_rays_az * params.n_rays_el

    # Warp sensor pose
    sp = wp.vec3(float(pos_np[0]), float(pos_np[1]), float(pos_np[2]))
    sq = wp.quat(float(quat_np[0]), float(quat_np[1]),
                 float(quat_np[2]), float(quat_np[3]))   # x,y,z,w

    fov_az_half = float(np.deg2rad(params.fov_azimuth_deg  / 2.0))
    fov_el_half = float(np.deg2rad(params.fov_elevation_deg / 2.0))

    # Per-sensor GPU buffers
    ray_origins = wp.zeros(n_rays, dtype=wp.vec3)
    ray_dirs    = wp.zeros(n_rays, dtype=wp.vec3)
    hit_dist    = wp.zeros(n_rays, dtype=float)
    hit_normal  = wp.zeros(n_rays, dtype=wp.vec3)
    hit_amp     = wp.zeros(n_rays, dtype=float)
    hit_face    = wp.zeros(n_rays, dtype=int)
    hit_vel     = wp.zeros(n_rays, dtype=float)   # all targets static → zero

    # Ray generation + BVH cast
    wp.launch(generate_rays_kernel, dim=n_rays,
              inputs=[sp, sq, fov_az_half, fov_el_half,
                      params.n_rays_az, params.n_rays_el,
                      ray_origins, ray_dirs])
    wp.launch(cast_rays_kernel, dim=n_rays,
              inputs=[warp_mesh.id, ray_origins, ray_dirs,
                      params.max_range, n_rays,
                      hit_dist, hit_normal, hit_amp, hit_face])
    wp.synchronize()

    n_hits = int(np.sum(hit_dist.numpy() > 0))

    # Full GPU signal chain: IF → FFT → CFAR → MUSIC DOA
    result = gpu_proc.process_gpu(hit_dist, hit_amp, hit_vel, ray_dirs)
    result["n_hits"] = n_hits

    # Project sensor-local detections → world frame
    dets     = result.get("detections",   [])
    doa      = result.get("doa_azimuths", [])
    w_dets   = _project_detections(dets, doa,
                                   np.array(pos_np,  dtype=np.float64),
                                   np.array(quat_np, dtype=np.float64),
                                   name)
    result["world_detections"] = w_dets

    print(f"  [{name:>5}]  hits={n_hits:>4}  "
          f"detections={len(dets):>2}  world_dets={len(w_dets):>2}")
    return result


# ── Plotting ──────────────────────────────────────────────────────────────────

def plot_results(per_sensor: dict, params: FMCWRadarParams, out_path: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches

    fig, ax = plt.subplots(figsize=(13, 11))
    ax.set_aspect("equal")

    # ── Vehicle footprint ──────────────────────────────────────────────────────
    veh = plt.Rectangle((-2.5, -1.0), 5.0, 2.0,
                        fill=True, facecolor="#37474F", edgecolor="#90A4AE",
                        linewidth=1.5, zorder=2)
    ax.add_patch(veh)
    ax.text(0, 0, "↑\nFWD", color="white", ha="center", va="center",
            fontsize=9, fontweight="bold", zorder=3)

    # ── FOV wedges ────────────────────────────────────────────────────────────
    fov_range = 16.0
    fov_half  = np.deg2rad(params.fov_azimuth_deg / 2.0)
    for name, pos, quat in SENSORS:
        pos_np  = np.array(pos,  dtype=float)
        quat_np = np.array(quat, dtype=float)
        fwd     = _quat_rotate(np.array([1., 0., 0.]), quat_np)
        fwd_az  = np.arctan2(fwd[1], fwd[0])
        angles  = np.linspace(fwd_az - fov_half, fwd_az + fov_half, 40)
        xs = ([pos_np[0]]
              + [pos_np[0] + fov_range * np.cos(a) for a in angles]
              + [pos_np[0]])
        ys = ([pos_np[1]]
              + [pos_np[1] + fov_range * np.sin(a) for a in angles]
              + [pos_np[1]])
        col = SENSOR_COLORS[name]
        ax.fill(xs, ys, alpha=0.07, color=col, zorder=1)
        ax.plot(xs[1:-1], ys[1:-1], "-", color=col, alpha=0.35, lw=0.8)

    # ── True target positions ──────────────────────────────────────────────────
    for (cx, cy, _), _, label in TARGETS:
        ax.plot(cx, cy, "x", ms=16, mew=3.0, color="#FFD600", zorder=5)
        ax.annotate(label, (cx, cy),
                    textcoords="offset points", xytext=(8, 8),
                    fontsize=9, color="#FFD600", fontweight="bold")

    # ── Sensors + detections ───────────────────────────────────────────────────
    legend_patches = [
        mpatches.Patch(color="#37474F", label="Vehicle"),
        plt.Line2D([0], [0], marker="x", color="w",
                   markerfacecolor="#FFD600", markeredgecolor="#FFD600",
                   ms=12, mew=3, label="True target", linestyle="None"),
    ]

    for name, pos, quat in SENSORS:
        pos_np = np.array(pos, dtype=float)
        col    = SENSOR_COLORS[name]
        ax.plot(pos_np[0], pos_np[1], "^", ms=14, color=col,
                markeredgecolor="white", markeredgewidth=0.8, zorder=6)
        ax.annotate(name, (pos_np[0], pos_np[1]),
                    textcoords="offset points", xytext=(6, -14),
                    fontsize=9, color=col, fontweight="bold")

        w_dets = per_sensor.get(name, {}).get("world_detections", [])
        if w_dets:
            xs = [d[0] for d in w_dets]
            ys = [d[1] for d in w_dets]
            ax.scatter(xs, ys, s=90, c=col,
                       edgecolors="white", linewidths=0.8, zorder=7, alpha=0.9)

        n_det = len(per_sensor.get(name, {}).get("world_detections", []))
        legend_patches.append(
            mpatches.Patch(color=col, label=f"{name}  ({n_det} det)")
        )

    ax.set_xlim(-18, 18); ax.set_ylim(-14, 14)
    ax.set_xlabel("World X [m]", fontsize=11)
    ax.set_ylabel("World Y [m]", fontsize=11)
    ax.set_title(
        "FMCW Radar — 4-Sensor Vehicle Array  |  Bird's-Eye View\n"
        "▲ = sensor,  × = true target,  ● = CFAR detection (projected to world)",
        fontsize=12,
    )
    ax.legend(handles=legend_patches, loc="upper right", fontsize=10)
    ax.grid(True, alpha=0.28)
    ax.axhline(0, color="gray", lw=0.5, alpha=0.4)
    ax.axvline(0, color="gray", lw=0.5, alpha=0.4)

    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\n  Plot saved -> {os.path.abspath(out_path)}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("=== FMCW Radar Phase 6 — Multi-Sensor Vehicle Array Demo ===\n")

    wp.init()
    torch.cuda.set_device(0)
    print(f"GPU : {torch.cuda.get_device_name(0)}\n")

    params   = FMCWRadarParams()
    gpu_proc = GpuSignalProcessor(params)

    # ── Shared BVH ────────────────────────────────────────────────────────────
    print("Building shared scene BVH...")
    verts, indices = build_multi_scene()
    warp_mesh = wp.Mesh(
        points  = wp.array(verts,   dtype=wp.vec3),
        indices = wp.array(indices, dtype=int),
    )
    n_tris = len(indices) // 3
    print(f"  BVH: {len(verts)} verts, {n_tris} tris  "
          f"(1 ground + {len(TARGETS)}×12 target tris)\n")

    print("Targets:")
    for (cx, cy, cz), _, lbl in TARGETS:
        print(f"  {lbl:18s}  world=({cx:+.1f}, {cy:+.1f}, {cz:.1f})")

    # ── Warmup (JIT compile) ──────────────────────────────────────────────────
    print("\nWarmup (JIT compile)...")
    n_rays = params.n_rays_az * params.n_rays_el
    _d = wp.zeros(n_rays, dtype=float)
    _a = wp.zeros(n_rays, dtype=float)
    _v = wp.zeros(n_rays, dtype=float)
    _r = wp.zeros(n_rays, dtype=wp.vec3)
    for _ in range(3):
        gpu_proc.process_gpu(_d, _a, _v, _r)
        torch.cuda.synchronize()
    print("  Done.\n")

    # ── Run 4-sensor array ────────────────────────────────────────────────────
    print("Running 4-sensor pipeline...\n")
    per_sensor: dict = {}
    t0 = time.perf_counter()

    for name, pos, quat in SENSORS:
        result = run_sensor(
            name,
            np.array(pos,  dtype=np.float64),
            np.array(quat, dtype=np.float64),
            warp_mesh, params, gpu_proc,
        )
        per_sensor[name] = result

    torch.cuda.synchronize()
    t_ms = (time.perf_counter() - t0) * 1000.0
    print(f"\nTotal: {t_ms:.2f} ms  ({t_ms / len(SENSORS):.2f} ms/sensor avg)")

    # ── Merge world detections ────────────────────────────────────────────────
    merged = []
    for result in per_sensor.values():
        merged.extend(result.get("world_detections", []))
    merged.sort(key=lambda d: -d[4])   # sort by power descending

    print(f"\nMerged detections ({len(merged)} total, sorted by power):")
    print(f"  {'Sensor':>6}  {'X [m]':>8}  {'Y [m]':>8}  {'Z [m]':>7}  "
          f"{'Vel [m/s]':>9}  {'P [dB]':>8}")
    print("  " + "─" * 60)
    for x_w, y_w, z_w, vel, pwr, sname in merged[:20]:
        print(f"  {sname:>6}  {x_w:>8.2f}  {y_w:>8.2f}  {z_w:>7.2f}  "
              f"  {vel:>+7.2f}  {pwr:>8.1f}")

    # ── Plot ──────────────────────────────────────────────────────────────────
    out = os.path.join(os.path.dirname(__file__), "multi_radar.png")
    try:
        plot_results(per_sensor, params, out)
    except Exception as e:
        print(f"[Plot] {e}")

    print("\n=== Multi-Sensor Array Demo Complete ===")
    print(f"Array: {len(SENSORS)} sensors | Scene: {len(TARGETS)} targets | "
          f"Merged: {len(merged)} detections")
    print("Each sensor: ray cast → IF synthesis → Range-Doppler → "
          "CA-CFAR → MUSIC DOA → world frame")


if __name__ == "__main__":
    main()
