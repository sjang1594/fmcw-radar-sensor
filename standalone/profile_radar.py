"""
FMCW Radar Phase 5 — Nsight Profiling + Bandwidth Analysis
===========================================================
NVTX-annotated GPU pipeline for Nsight Systems / Nsight Compute.

Each pipeline stage is wrapped in a named NVTX range so it appears as a
labeled region in the Nsight Systems timeline and can be targeted by ncu.

Bandwidth analysis:
  - Theoretical peak (RTX 4090): 1008 GB/s DRAM, 82.6 TFLOPS FP32
  - Computes achieved GB/s per stage from timing + data volume

Profiling commands:
  nsys profile --trace=cuda,nvtx,osrt --output=fmcw_profile ^
      isaac-sim-standalone-5.1.0\\python.bat standalone\\profile_radar.py

  ncu --set full --target-processes all --output fmcw_kernel ^
      isaac-sim-standalone-5.1.0\\python.bat standalone\\profile_radar.py --ncu

Run (plain timing only):
  isaac-sim-standalone-5.1.0\\python.bat standalone\\profile_radar.py
"""

import sys, os, time, argparse
import numpy as np
from contextlib import contextmanager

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

# ── Re-use the standalone kernels from warp_radar.py ─────────────────────────
sys.path.insert(0, os.path.dirname(__file__))
import importlib.util
_spec = importlib.util.spec_from_file_location(
    "warp_radar", os.path.join(os.path.dirname(__file__), "warp_radar.py")
)
_wr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_wr)

generate_rays_kernel  = _wr.generate_rays_kernel
cast_rays_kernel      = _wr.cast_rays_kernel
assign_hit_vel_kernel = _wr.assign_hit_vel_kernel
build_scene           = _wr.build_scene
CudaTimer             = _wr.CudaTimer

# ── NVTX context manager ──────────────────────────────────────────────────────

@contextmanager
def nvtx(label: str):
    """Named NVTX range — visible in Nsight Systems timeline."""
    torch.cuda.nvtx.range_push(label)
    try:
        yield
    finally:
        torch.cuda.nvtx.range_pop()


# ── Bandwidth helpers ─────────────────────────────────────────────────────────

def _bw_gbs(bytes_total: int, time_ms: float) -> float:
    """Achieved memory bandwidth [GB/s] from data volume and time."""
    return (bytes_total / 1e9) / (time_ms / 1e3)


def _fmt_bytes(b: int) -> str:
    if b >= 1 << 20:
        return f"{b/(1<<20):.1f} MB"
    return f"{b/(1<<10):.1f} KB"


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ncu", action="store_true",
                        help="Single-frame mode (for ncu kernel profiling)")
    parser.add_argument("--frames", type=int, default=20)
    args = parser.parse_args()

    print("=== FMCW Radar Phase 5 — Nsight Profiling ===\n")
    wp.init()
    torch.cuda.set_device(0)

    device_name = torch.cuda.get_device_name(0)
    peak_bw_gbs = 1008.0  # RTX 4090 theoretical DRAM BW — adjust for your GPU
    print(f"GPU : {device_name}  ({torch.version.cuda})")
    print(f"Peak DRAM BW (theoretical): {peak_bw_gbs:.0f} GB/s\n")

    params   = FMCWRadarParams()
    gpu_proc = GpuSignalProcessor(params)

    # ── Data volume constants ─────────────────────────────────────────────────
    n_rx      = params.n_virtual_rx
    n_chirps  = params.n_chirps
    n_samples = params.n_samples
    n_rays    = params.n_rays_az * params.n_rays_el
    n_range   = n_samples // 2

    adc_bytes  = n_rx * n_chirps * n_samples * 8   # complex64
    rd_bytes   = n_chirps * n_range * 4             # float32
    ray_bytes  = n_rays * (3 + 3 + 1 + 1) * 4      # origins + dirs + dist + amp

    print(f"ADC cube : {n_rx} rx x {n_chirps} chirps x {n_samples} samples  "
          f"({_fmt_bytes(adc_bytes)} complex64)")
    print(f"RD map   : {n_chirps} dop x {n_range} rng  ({_fmt_bytes(rd_bytes)} float32)")
    print(f"Rays     : {n_rays}  ({_fmt_bytes(ray_bytes)} I/O)\n")

    # ── Build scene ───────────────────────────────────────────────────────────
    verts, indices = build_scene()
    warp_mesh      = wp.Mesh(points=wp.array(verts, dtype=wp.vec3),
                             indices=wp.array(indices, dtype=int))

    ray_origins = wp.zeros(n_rays, dtype=wp.vec3)
    ray_dirs    = wp.zeros(n_rays, dtype=wp.vec3)
    hit_dist    = wp.zeros(n_rays, dtype=float)
    hit_normal  = wp.zeros(n_rays, dtype=wp.vec3)
    hit_amp     = wp.zeros(n_rays, dtype=float)
    hit_face    = wp.zeros(n_rays, dtype=int)
    hit_vel     = wp.zeros(n_rays, dtype=float)

    sensor_pos  = wp.vec3(0.0, 0.0, 0.5)
    sensor_quat = wp.quat(0.0, 0.0, 0.0, 1.0)
    fov_az_half = float(np.deg2rad(params.fov_azimuth_deg  / 2.0))
    fov_el_half = float(np.deg2rad(params.fov_elevation_deg / 2.0))

    _GROUND_END = _wr._GROUND_END
    _T1_END     = _wr._T1_END
    _T2_END     = _wr._T2_END
    VEL_T1, VEL_T2, VEL_T3 = 5.0, -3.0, 0.0

    # ── Warmup ────────────────────────────────────────────────────────────────
    print("Warmup (JIT compile)...")
    for _ in range(3):
        wp.launch(generate_rays_kernel, dim=n_rays,
                  inputs=[sensor_pos, sensor_quat, fov_az_half, fov_el_half,
                          params.n_rays_az, params.n_rays_el, ray_origins, ray_dirs])
        wp.launch(cast_rays_kernel, dim=n_rays,
                  inputs=[warp_mesh.id, ray_origins, ray_dirs,
                          params.max_range, n_rays, hit_dist, hit_normal, hit_amp, hit_face])
        wp.launch(assign_hit_vel_kernel, dim=n_rays,
                  inputs=[hit_face, n_rays, _GROUND_END, _T1_END, _T2_END,
                          0.0, VEL_T1, VEL_T2, VEL_T3, hit_vel])
        wp.synchronize()
        gpu_proc.synthesize_gpu(hit_dist, hit_amp, hit_vel, ray_dirs)
        torch.cuda.synchronize()
    print("  Done.\n")

    N = 1 if args.ncu else args.frames
    print(f"=== {'Single-frame (ncu mode)' if args.ncu else f'{N}-frame'} NVTX-annotated run ===\n")

    t_ray_acc = t_if_acc = t_fft_acc = t_cfar_acc = 0.0

    with nvtx("FMCW_Pipeline"):
        for frame in range(N):
            with nvtx(f"Frame_{frame:03d}"):

                with CudaTimer("ray") as t_ray, nvtx("Ray_Cast_BVH"):
                    wp.launch(generate_rays_kernel, dim=n_rays,
                              inputs=[sensor_pos, sensor_quat, fov_az_half, fov_el_half,
                                      params.n_rays_az, params.n_rays_el,
                                      ray_origins, ray_dirs])
                    wp.launch(cast_rays_kernel, dim=n_rays,
                              inputs=[warp_mesh.id, ray_origins, ray_dirs,
                                      params.max_range, n_rays,
                                      hit_dist, hit_normal, hit_amp, hit_face])
                    wp.launch(assign_hit_vel_kernel, dim=n_rays,
                              inputs=[hit_face, n_rays, _GROUND_END, _T1_END, _T2_END,
                                      0.0, VEL_T1, VEL_T2, VEL_T3, hit_vel])
                    wp.synchronize()

                with CudaTimer("if") as t_if, nvtx("IF_Synthesis_Warp"):
                    adc = gpu_proc.synthesize_gpu(hit_dist, hit_amp, hit_vel, ray_dirs)
                    torch.cuda.synchronize()

                with CudaTimer("fft") as t_fft, nvtx("Range_Doppler_FFT_cuFFT"):
                    rd_power = gpu_proc.range_doppler_fft_gpu(adc)
                    torch.cuda.synchronize()

                with CudaTimer("cfar") as t_cfar, nvtx("CA_CFAR_conv1d"):
                    dets, _ = gpu_proc._cfar_gpu(rd_power)
                    torch.cuda.synchronize()

            t_ray_acc  += t_ray.ms
            t_if_acc   += t_if.ms
            t_fft_acc  += t_fft.ms
            t_cfar_acc += t_cfar.ms

    # ── Timing averages ───────────────────────────────────────────────────────
    t_ray_avg  = t_ray_acc  / N
    t_if_avg   = t_if_acc   / N
    t_fft_avg  = t_fft_acc  / N
    t_cfar_avg = t_cfar_acc / N
    t_total    = t_ray_avg + t_if_avg + t_fft_avg + t_cfar_avg

    # ── Bandwidth estimates ───────────────────────────────────────────────────
    # IF synthesis: output = ADC cube (write), input = ray arrays (read, cached)
    bw_if   = _bw_gbs(adc_bytes,           t_if_avg)
    # Range+Doppler FFT: read ADC (2MB) + write RD (64KB) x 2 passes
    bw_fft  = _bw_gbs(2 * adc_bytes + rd_bytes, t_fft_avg)
    # CFAR conv1d: read RD map, write detection mask
    bw_cfar = _bw_gbs(rd_bytes * 2,        t_cfar_avg)

    # ── Results table ─────────────────────────────────────────────────────────
    print(f"\n{'Stage':<30} {'ms':>8}  {'Data':>8}  {'GB/s':>8}  {'% peak':>8}")
    print("-" * 68)
    print(f"  Ray cast + vel assign     {t_ray_avg:>8.3f}  {_fmt_bytes(ray_bytes):>8}  {'(BVH)':>8}")
    print(f"  IF synthesis (Warp)       {t_if_avg:>8.3f}  {_fmt_bytes(adc_bytes):>8}  "
          f"{bw_if:>8.1f}  {bw_if/peak_bw_gbs*100:>7.1f}%")
    print(f"  Range+Doppler FFT (cuFFT) {t_fft_avg:>8.3f}  "
          f"{_fmt_bytes(2*adc_bytes+rd_bytes):>8}  "
          f"{bw_fft:>8.1f}  {bw_fft/peak_bw_gbs*100:>7.1f}%")
    print(f"  CA-CFAR (conv1d)          {t_cfar_avg:>8.3f}  {_fmt_bytes(rd_bytes*2):>8}  "
          f"{bw_cfar:>8.1f}  {bw_cfar/peak_bw_gbs*100:>7.1f}%")
    print(f"  {'Total GPU':25}  {t_total:>8.3f}")
    print(f"\nDetections (last frame): {len(dets)}")
    print(f"Frame rate potential:     {1000.0/t_total:.0f} fps  ({t_total:.2f} ms/frame)")

    # ── Kernel configuration hints ────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("Kernel configuration hints:")
    print(f"  IF synthesis: launch dim = ({n_rx}, {n_chirps}, {n_samples})")
    print(f"    = {n_rx*n_chirps*n_samples:,} threads  x  {n_rays} hits/thread")
    print(f"  Range FFT  : {n_rx*n_chirps} batches of {n_samples}-pt FFT")
    print(f"  Doppler FFT: {n_rx*n_range} batches of {n_chirps}-pt FFT")
    print(f"  CA-CFAR    : conv1d on [{n_chirps}, {n_range}] float32 map")

    # ── Nsight commands ───────────────────────────────────────────────────────
    script = os.path.abspath(__file__)
    python = os.path.join(_ISAAC_ROOT, "python.bat")
    print(f"\n{'='*60}")
    print("Nsight Systems (timeline + NVTX ranges):")
    print(f"  nsys profile --trace=cuda,nvtx,osrt \\")
    print(f"      --output=fmcw_nsys_profile \\")
    print(f"      \"{python}\" \"{script}\"")
    print("\nNsight Compute (kernel-level metrics, DRAM BW, occupancy):")
    print(f"  ncu --set full --target-processes all \\")
    print(f"      --kernel-regex \"if_synthesis_kernel|fft\" \\")
    print(f"      --output=fmcw_ncu_report \\")
    print(f"      \"{python}\" \"{script}\" --ncu")
    print(f"\n{'='*60}")
    print("=== Phase 5 Profiling Complete ===")


if __name__ == "__main__":
    main()
