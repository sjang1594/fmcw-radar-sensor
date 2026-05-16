"""
FMCW Radar - Phase 3: Physics-Based Signal Model
=================================================
Doppler from moving targets + DOA inter-element phase + full GPU pipeline.

New vs Phase 2:
  hit_face[N_rays]  : BVH face index -> target identity -> radial velocity
  hit_vel[N_rays]   : per-hit radial velocity [m/s]
  ray_dirs[N_rays]  : per-hit ray direction (for azimuth -> element phase)

  IF model: x[rx,m,n] = sum_h A_h * exp(j*2*pi*(f_beat*t_n + f_dop*t_m) + j*phi_rx)
    f_beat = S * 2R/c              (range)
    f_dop  = 2*v_r/lambda          (Doppler; v_r > 0 = approaching)
    phi_rx = pi * rx * sin(az_h)   (ULA element phase, d = lambda/2)

Scene: 3 targets at 10m (+5 m/s), 20m (-3 m/s), 35m (static)

Pipeline (all GPU):
  generate_rays (Warp)  -> ray_origins, ray_dirs
  cast_rays BVH (Warp)  -> hit_dist, hit_amp, hit_face
  assign_hit_vel (Warp) -> hit_vel[N_rays]   (face -> vel LUT)
  IF synthesis (Warp)   -> adc[N_rx, N_chirps, N_samples]
  torch.fft x2          -> rd_cube  (cuFFT)
  GPU CA-CFAR (conv1d)  -> detections

Run:
  isaac-sim-standalone-5.1.0/python.bat standalone/warp_radar.py
"""

import sys, os, time
import numpy as np

# Isaac Sim Warp path
_ISAAC_ROOT = r"C:\isaacsim\isaac-sim-standalone-5.1.0"
_WARP_PATH  = os.path.join(_ISAAC_ROOT, "extscache", "omni.warp.core-1.8.2+wx64")
if os.path.exists(_WARP_PATH) and _WARP_PATH not in sys.path:
    sys.path.insert(0, _WARP_PATH)

# Extension path
_EXT_PATH = os.path.join(os.path.dirname(__file__), "..", "exts", "fmcw.radar.sensor")
if _EXT_PATH not in sys.path:
    sys.path.insert(0, _EXT_PATH)

import warp as wp
import torch

from fmcw.radar.sensor.radar_params import FMCWRadarParams
from fmcw.radar.sensor.if_signal import IFSignalSynthesizer
from fmcw.radar.sensor.signal_processor import SignalProcessor
from fmcw.radar.sensor.gpu_signal_processor import GpuSignalProcessor


# ── Warp kernels (same as Phase 1) ───────────────────────────────────────────

@wp.kernel
def generate_rays_kernel(
    sensor_pos:  wp.vec3,
    sensor_rot:  wp.quat,
    fov_az_half: float,
    fov_el_half: float,
    n_az:        int,
    n_el:        int,
    ray_origins: wp.array(dtype=wp.vec3),
    ray_dirs:    wp.array(dtype=wp.vec3),
):
    tid = wp.tid()
    if tid >= n_az * n_el:
        return
    az_idx = tid % n_az
    el_idx = tid // n_az
    az = -fov_az_half + (float(az_idx) / float(n_az - 1)) * 2.0 * fov_az_half
    el = -fov_el_half + (float(el_idx) / float(n_el - 1)) * 2.0 * fov_el_half
    cos_el    = wp.cos(el)
    local_dir = wp.vec3(wp.cos(az) * cos_el, wp.sin(az) * cos_el, wp.sin(el))
    world_dir = wp.quat_rotate(sensor_rot, local_dir)
    ray_origins[tid] = sensor_pos
    ray_dirs[tid]    = world_dir


@wp.kernel
def cast_rays_kernel(
    mesh:        wp.uint64,
    ray_origins: wp.array(dtype=wp.vec3),
    ray_dirs:    wp.array(dtype=wp.vec3),
    max_range:   float,
    n_rays:      int,
    hit_dist:    wp.array(dtype=float),
    hit_normal:  wp.array(dtype=wp.vec3),
    hit_amp:     wp.array(dtype=float),
    hit_face:    wp.array(dtype=int),     # Phase 3: BVH face index per ray
):
    tid = wp.tid()
    if tid >= n_rays:
        return
    query = wp.mesh_query_ray(mesh, ray_origins[tid], ray_dirs[tid], max_range)
    if query.result:
        hit_dist[tid]   = query.t
        hit_normal[tid] = query.normal
        cos_theta       = wp.dot(query.normal, -ray_dirs[tid])
        hit_amp[tid]    = wp.max(cos_theta, 0.0)
        hit_face[tid]   = query.face      # triangle index in combined BVH mesh
    else:
        hit_dist[tid]   = float(-1.0)
        hit_normal[tid] = wp.vec3(0.0, 0.0, 0.0)
        hit_amp[tid]    = float(0.0)
        hit_face[tid]   = int(-1)         # miss


# ── Phase 3: face-index -> radial velocity lookup ─────────────────────────────
# build_scene() geometry face ranges (must match build_scene order):
#   ground (make_ground_np):  2 triangles  -> faces [0, 2)
#   box target 1:            12 triangles  -> faces [2, 14)
#   box target 2:            12 triangles  -> faces [14, 26)
#   box target 3:            12 triangles  -> faces [26, 38)
_GROUND_END = 2
_T1_END     = 14
_T2_END     = 26

@wp.kernel
def assign_hit_vel_kernel(
    hit_face:   wp.array(dtype=int),    # [N_rays]  face index (-1 = miss)
    n_rays:     int,
    ground_end: int,                    # face threshold for ground
    t1_end:     int,                    # face threshold for target 1
    t2_end:     int,                    # face threshold for target 2
                                        # anything >= t2_end = target 3
    vel_ground: float,
    vel_t1:     float,
    vel_t2:     float,
    vel_t3:     float,
    hit_vel:    wp.array(dtype=float),  # [N_rays]  output: radial vel [m/s]
):
    tid = wp.tid()
    if tid >= n_rays:
        return
    f = hit_face[tid]
    if f < int(0):
        hit_vel[tid] = float(0.0)        # miss
    elif f < ground_end:
        hit_vel[tid] = vel_ground        # ground (static)
    elif f < t1_end:
        hit_vel[tid] = vel_t1            # target 1 velocity
    elif f < t2_end:
        hit_vel[tid] = vel_t2            # target 2 velocity
    else:
        hit_vel[tid] = vel_t3            # target 3 velocity


# ── Scene geometry (numpy) ───────────────────────────────────────────────────

def make_box_np(center, half):
    cx, cy, cz = center
    hx, hy, hz = half
    v = np.array([
        [cx-hx,cy-hy,cz-hz],[cx+hx,cy-hy,cz-hz],[cx+hx,cy+hy,cz-hz],[cx-hx,cy+hy,cz-hz],
        [cx-hx,cy-hy,cz+hz],[cx+hx,cy-hy,cz+hz],[cx+hx,cy+hy,cz+hz],[cx-hx,cy+hy,cz+hz],
    ], dtype=np.float32)
    i = np.array([0,1,2,0,2,3,4,6,5,4,7,6,0,4,5,0,5,1,3,2,6,3,6,7,0,3,7,0,7,4,1,5,6,1,6,2], dtype=np.int32)
    return v, i

def make_ground_np(size=200.0, z=0.0):
    s = size / 2.0
    v = np.array([[-s,-s,z],[s,-s,z],[s,s,z],[-s,s,z]], dtype=np.float32)
    i = np.array([0,1,2,0,2,3], dtype=np.int32)
    return v, i

def build_scene():
    all_v, all_i, offset = [], [], 0
    gv, gi = make_ground_np()
    all_v.append(gv); all_i.append(gi + offset); offset += len(gv)

    targets = [
        ((10.0,  0.0, 0.5),  (0.5,  0.5,  0.5)),
        ((20.0,  1.0, 0.75), (0.75, 0.75, 0.75)),
        ((35.0, -1.0, 0.4),  (0.4,  0.4,  0.4)),
    ]
    for center, half in targets:
        v, i = make_box_np(center, half)
        all_v.append(v); all_i.append(i + offset); offset += len(v)

    return np.concatenate(all_v), np.concatenate(all_i)


# ── Timer utility ─────────────────────────────────────────────────────────────

class CudaTimer:
    def __init__(self, name):
        self.name = name
        self.start_e = torch.cuda.Event(enable_timing=True)
        self.end_e   = torch.cuda.Event(enable_timing=True)
    def __enter__(self):
        self.start_e.record()
        return self
    def __exit__(self, *_):
        self.end_e.record()
        torch.cuda.synchronize()
        self.ms = self.start_e.elapsed_time(self.end_e)


def main():
    print("=== FMCW Radar Phase 2 - End-to-end GPU Pipeline ===\n")

    wp.init()
    torch.cuda.set_device(0)
    print(f"Warp  : {wp.get_preferred_device()}")
    print(f"Torch : {torch.cuda.get_device_name(0)}  ({torch.version.cuda})\n")

    params = FMCWRadarParams()
    params.print_summary()

    # ── Build scene + Warp BVH ────────────────────────────────────────────────
    print("\nBuilding scene...")
    verts, indices = build_scene()
    wp_verts   = wp.array(verts,   dtype=wp.vec3)
    wp_indices = wp.array(indices, dtype=int)
    warp_mesh  = wp.Mesh(points=wp_verts, indices=wp_indices)
    print(f"  BVH: {len(verts)} verts, {len(indices)//3} tris")

    # ── GPU arrays ────────────────────────────────────────────────────────────
    n_rays      = params.n_rays_az * params.n_rays_el
    ray_origins = wp.zeros(n_rays, dtype=wp.vec3)
    ray_dirs    = wp.zeros(n_rays, dtype=wp.vec3)
    hit_dist    = wp.zeros(n_rays, dtype=float)
    hit_normal  = wp.zeros(n_rays, dtype=wp.vec3)
    hit_amp     = wp.zeros(n_rays, dtype=float)
    hit_face    = wp.zeros(n_rays, dtype=int)      # Phase 3: BVH face index
    hit_vel     = wp.zeros(n_rays, dtype=float)    # Phase 3: radial velocity [m/s]

    # ── Target radial velocities [m/s]  (v > 0 = approaching radar) ──────────
    VEL_GROUND = float(0.0)   # ground: static
    VEL_T1     = float(5.0)   # target at 10m: approaching at 5 m/s
    VEL_T2     = float(-3.0)  # target at 20m: receding at 3 m/s
    VEL_T3     = float(0.0)   # target at 35m: static
    print(f"\nTarget velocities:")
    print(f"  10m target: {VEL_T1:+.1f} m/s (approaching)")
    print(f"  20m target: {VEL_T2:+.1f} m/s (receding)")
    print(f"  35m target: {VEL_T3:+.1f} m/s (static)")

    sensor_pos  = wp.vec3(0.0, 0.0, 0.5)
    sensor_quat = wp.quat(0.0, 0.0, 0.0, 1.0)
    fov_az_half = float(np.deg2rad(params.fov_azimuth_deg  / 2.0))
    fov_el_half = float(np.deg2rad(params.fov_elevation_deg / 2.0))

    # ── Processors ────────────────────────────────────────────────────────────
    gpu_proc = GpuSignalProcessor(params)
    cpu_if   = IFSignalSynthesizer(params)
    cpu_proc = SignalProcessor(params)

    # ── Warmup (JIT compile + CUDA stream warmup) ─────────────────────────────
    print("\nWarmup (JIT compile)...")
    for _ in range(3):
        wp.launch(generate_rays_kernel, dim=n_rays,
                  inputs=[sensor_pos, sensor_quat, fov_az_half, fov_el_half,
                          params.n_rays_az, params.n_rays_el, ray_origins, ray_dirs])
        wp.launch(cast_rays_kernel, dim=n_rays,
                  inputs=[warp_mesh.id, ray_origins, ray_dirs,
                          params.max_range, n_rays, hit_dist, hit_normal, hit_amp, hit_face])
        wp.launch(assign_hit_vel_kernel, dim=n_rays,
                  inputs=[hit_face, n_rays, _GROUND_END, _T1_END, _T2_END,
                          VEL_GROUND, VEL_T1, VEL_T2, VEL_T3, hit_vel])
        wp.synchronize()
        gpu_proc.process_gpu(hit_dist, hit_amp, hit_vel, ray_dirs)
        torch.cuda.synchronize()
    print("  Done.\n")

    # ── Benchmark: N_FRAMES frames ────────────────────────────────────────────
    N_FRAMES = 20
    print(f"=== Benchmark: {N_FRAMES} frames ===")

    # --- GPU pipeline ---
    t_ray_total      = 0.0
    t_if_total       = 0.0
    t_fft_total      = 0.0
    t_cfar_gpu_total = 0.0
    t_gpu_total      = 0.0
    last_result_gpu  = None

    for _ in range(N_FRAMES):
        # Ray cast (outputs hit_face for Phase 3 velocity assignment)
        with CudaTimer("ray") as t_ray:
            wp.launch(generate_rays_kernel, dim=n_rays,
                      inputs=[sensor_pos, sensor_quat, fov_az_half, fov_el_half,
                              params.n_rays_az, params.n_rays_el, ray_origins, ray_dirs])
            wp.launch(cast_rays_kernel, dim=n_rays,
                      inputs=[warp_mesh.id, ray_origins, ray_dirs,
                              params.max_range, n_rays, hit_dist, hit_normal, hit_amp, hit_face])
            wp.launch(assign_hit_vel_kernel, dim=n_rays,
                      inputs=[hit_face, n_rays, _GROUND_END, _T1_END, _T2_END,
                              VEL_GROUND, VEL_T1, VEL_T2, VEL_T3, hit_vel])
            wp.synchronize()

        # GPU IF synthesis (Phase 3: Doppler + DOA element phase)
        with CudaTimer("if") as t_if:
            adc_gpu = gpu_proc.synthesize_gpu(hit_dist, hit_amp, hit_vel, ray_dirs)
            torch.cuda.synchronize()

        # GPU FFT + accumulation
        with CudaTimer("fft") as t_fft:
            rd_power = gpu_proc.range_doppler_fft_gpu(adc_gpu)
            torch.cuda.synchronize()

        # GPU CA-CFAR (torch conv1d)
        with CudaTimer("cfar_gpu") as t_cfar_gpu:
            dets_gpu, _ = gpu_proc._cfar_gpu(rd_power)
            torch.cuda.synchronize()

        t_ray_total      += t_ray.ms
        t_if_total       += t_if.ms
        t_fft_total      += t_fft.ms
        t_cfar_gpu_total += t_cfar_gpu.ms
        t_gpu_total      += t_ray.ms + t_if.ms + t_fft.ms + t_cfar_gpu.ms

    rd_np = rd_power.cpu().numpy()
    rd_db = (10.0 * np.log10(rd_np + 1e-30)).astype(np.float32)
    last_result_gpu = {"rd_map": rd_db, "detections": dets_gpu,
                       "range_bins": gpu_proc.range_bins,
                       "vel_bins":   gpu_proc.vel_bins}

    # CPU CFAR timing for comparison (run once on last frame)
    t0 = time.perf_counter()
    gpu_proc._cfar_cpu(rd_np)
    t_cfar_cpu = (time.perf_counter() - t0) * 1000.0

    # --- CPU pipeline ---
    t_cpu_total = 0.0
    last_result_cpu = None

    dist_np_cpu = hit_dist.numpy()
    amp_np_cpu  = hit_amp.numpy()

    for _ in range(N_FRAMES):
        t0 = time.perf_counter()
        adc_cpu = cpu_if.synthesize(dist_np_cpu, amp_np_cpu)
        r_cpu   = cpu_proc.process(adc_cpu)
        t_cpu_total += (time.perf_counter() - t0) * 1000.0
        last_result_cpu = r_cpu

    # ── Results ───────────────────────────────────────────────────────────────
    t_ray_avg      = t_ray_total      / N_FRAMES
    t_if_avg       = t_if_total       / N_FRAMES
    t_fft_avg      = t_fft_total      / N_FRAMES
    t_cfar_gpu_avg = t_cfar_gpu_total / N_FRAMES
    t_gpu_avg      = t_gpu_total      / N_FRAMES
    t_cpu_avg      = t_cpu_total      / N_FRAMES

    print(f"\n{'Pipeline (Phase 3)':<30} {'Time (ms)':>10}  {'vs CPU':>8}")
    print("-" * 52)
    print(f"  Warp ray+vel assign         {t_ray_avg:>10.3f}")
    print(f"  Warp IF (Doppler+DOA)       {t_if_avg:>10.3f}")
    print(f"  torch.fft Range+Doppler     {t_fft_avg:>10.3f}")
    print(f"  GPU CA-CFAR (conv1d)        {t_cfar_gpu_avg:>10.3f}  {t_cfar_cpu/max(t_cfar_gpu_avg,0.001):>7.1f}x")
    print(f"  CPU CA-CFAR (numpy loop)    {t_cfar_cpu:>10.3f}")
    print(f"  GPU total (all stages)      {t_gpu_avg:>10.3f}  {'(baseline)':>8}")
    print(f"  CPU numpy (IF+FFT only)     {t_cpu_avg:>10.3f}  {t_cpu_avg/max(t_if_avg+t_fft_avg,0.001):>7.1f}x")
    print(f"\nGPU speedup (IF+FFT):     {t_cpu_avg / max(t_if_avg + t_fft_avg, 0.001):.1f}x faster than numpy")
    print(f"GPU CA-CFAR speedup:      {t_cfar_cpu / max(t_cfar_gpu_avg, 0.001):.1f}x faster than CPU CA-CFAR")

    n_hits = int(np.sum(dist_np_cpu > 0))
    print(f"\nRay hits: {n_hits}/{n_rays}")
    print(f"GPU detections: {len(dets_gpu)}")
    print(f"CPU detections: {len(last_result_cpu['detections'])}")

    lam = float(params.lambda_c)
    v_res = lam / (2.0 * float(params.chirp_duration + params.idle_time) * params.n_chirps)
    print(f"\nVelocity resolution: {v_res:.3f} m/s")
    print(f"Expected peaks:  10m @ +5.0 m/s  |  20m @ -3.0 m/s  |  35m @ 0.0 m/s")
    print("\nTop GPU detections (by power):")
    for r_m, v_mps, pdb in sorted(dets_gpu, key=lambda x: -x[2])[:10]:
        print(f"  R={r_m:6.2f}m  V={v_mps:+6.3f}m/s  P={pdb:.1f}dB")

    # ── Plot ──────────────────────────────────────────────────────────────────
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        r_bins = last_result_gpu["range_bins"]
        v_bins = last_result_gpu["vel_bins"]

        # GPU RD map
        ax = axes[0, 0]
        rd_gpu_map = last_result_gpu["rd_map"]
        im = ax.imshow(rd_gpu_map,
                       extent=[r_bins[0], r_bins[-1], v_bins[-1], v_bins[0]],
                       aspect="auto", cmap="jet",
                       vmin=np.percentile(rd_gpu_map, 10),
                       vmax=np.percentile(rd_gpu_map, 99))
        plt.colorbar(im, ax=ax, label="Power [dB]")
        for r_t in [10.0, 20.0, 35.0]:
            ax.axvline(r_t, color="cyan", ls="--", lw=1)
        ax.set_xlabel("Range [m]"); ax.set_ylabel("Velocity [m/s]")
        ax.set_title(f"GPU Pipeline - Range-Doppler Map (Phase 3)\n"
                     f"{n_hits} hits | targets: +5m/s @10m, -3m/s @20m, 0 @35m")

        # CPU RD map
        ax = axes[0, 1]
        rd_cpu_map = last_result_cpu["rd_map"]
        im = ax.imshow(rd_cpu_map,
                       extent=[last_result_cpu["range_bins"][0],
                                last_result_cpu["range_bins"][-1],
                                last_result_cpu["vel_bins"][-1],
                                last_result_cpu["vel_bins"][0]],
                       aspect="auto", cmap="jet",
                       vmin=np.percentile(rd_cpu_map, 10),
                       vmax=np.percentile(rd_cpu_map, 99))
        plt.colorbar(im, ax=ax, label="Power [dB]")
        for r_t in [10.0, 20.0, 35.0]:
            ax.axvline(r_t, color="cyan", ls="--", lw=1)
        ax.set_xlabel("Range [m]"); ax.set_ylabel("Velocity [m/s]")
        ax.set_title("CPU Pipeline (numpy) - Phase 2 physics (no Doppler)")

        # Timing bar chart
        ax = axes[1, 0]
        labels = ["Ray+Vel\n(Warp)", "IF P3\n(Warp)", "FFT\n(torch)",
                  "CFAR\n(GPU)", "CFAR\n(CPU)", "CPU total\n(IF+FFT)"]
        times  = [t_ray_avg, t_if_avg, t_fft_avg, t_cfar_gpu_avg, t_cfar_cpu, t_cpu_avg]
        colors = ["#4CAF50", "#2196F3", "#FF9800", "#00BCD4", "#9C27B0", "#F44336"]
        bars = ax.bar(labels, times, color=colors, edgecolor="white", linewidth=0.5)
        for bar, t in zip(bars, times):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
                    f"{t:.2f}ms", ha="center", va="bottom", fontsize=9)
        ax.set_ylabel("Time [ms]")
        ax.set_title(f"Per-Frame Timing ({N_FRAMES} frame avg)")
        ax.grid(True, axis="y", alpha=0.3)

        # Range profile comparison
        ax = axes[1, 1]
        zero_dop_idx_gpu = len(v_bins) // 2
        zero_dop_idx_cpu = len(last_result_cpu["vel_bins"]) // 2
        ax.plot(r_bins, rd_gpu_map[zero_dop_idx_gpu], lw=1.5,
                color="royalblue", label=f"GPU (torch.fft)")
        ax.plot(last_result_cpu["range_bins"],
                rd_cpu_map[zero_dop_idx_cpu], lw=1.2,
                color="tomato", linestyle="--", label="CPU (numpy)")
        for r_t in [10.0, 20.0, 35.0]:
            ax.axvline(r_t, color="gray", ls=":", lw=1)
            ax.text(r_t+0.3, ax.get_ylim()[0] if ax.get_ylim()[0] > -1e9 else 0,
                    f"{r_t:.0f}m", color="gray", fontsize=8)
        ax.set_xlabel("Range [m]"); ax.set_ylabel("Power [dB]")
        ax.set_title("Range Profile Comparison (zero-Doppler slice)")
        ax.legend(); ax.grid(True, alpha=0.3)

        t_cpu_total_all = t_cpu_avg + t_cfar_cpu
        plt.suptitle(
            f"FMCW Radar Phase 3 (Doppler+DOA)  |  GPU {t_gpu_avg:.2f}ms  vs  CPU {t_cpu_total_all:.1f}ms  "
            f"|  Speedup: {t_cpu_total_all/max(t_gpu_avg,0.001):.0f}x",
            fontsize=12, y=1.01
        )
        plt.tight_layout()

        out = os.path.join(os.path.dirname(__file__), "rd_map_phase3.png")
        plt.savefig(out, dpi=150, bbox_inches="tight")
        print(f"\nPlot saved: {out}")

    except Exception as e:
        print(f"[Plot] {e}")

    print("\n=== Phase 3 Complete ===")
    print("Physics: Doppler (moving targets) + DOA inter-element phase (ULA) + full GPU pipeline")
    print("Next: Phase 4 - Isaac Sim Integration (USD mesh BVH, debug draw, omni.ui RD display)")


if __name__ == "__main__":
    main()
