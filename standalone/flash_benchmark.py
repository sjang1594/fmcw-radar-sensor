"""
FMCW Radar Phase 6 — Flash-IF Benchmark
=========================================
Compares the Warp naive IF synthesis kernel vs the Flash-IF Triton kernel.

Flash Attention connection
--------------------------
Flash Attention (Dao et al., NeurIPS 2022) avoids O(N²) HBM reads by tiling
the K/V sequence and accumulating outputs online — keeping K/V in SRAM.

The IF synthesis kernel has the same pattern:
  Naive : every thread (rx, chirp, sample) reads ALL N_hits from HBM
  Flash : every (rx, chirp) program  reads N_hits ONCE, tiles in registers,
          accumulates over all N_samples simultaneously

HBM reduction (theoretical)
-----------------------------
  Naive : N_rx × N_chirps × N_samples × N_hits reads of hit data
  Flash : N_rx × N_chirps             × N_hits reads
  Ratio : N_samples = 256×

On RTX 4090 with 72 MB L2, small scenes (N_hits ≤ ~200) stay fully in cache
and the ratio is less dramatic.  The Flash kernel wins when:
  - N_hits is large (many reflectors, dense scene)
  - N_samples is large (wide bandwidth / high range resolution)

Outputs:
  flash_benchmark.png  — timing bars + bandwidth comparison

Run:
  isaac-sim-standalone-5.1.0\\python.bat standalone\\flash_benchmark.py
"""

import sys, os, time
import numpy as np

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
from fmcw.radar.sensor.flash_if_kernel import FlashIFKernel, _TRITON_OK

# Re-use scene builder + CudaTimer from warp_radar.py
sys.path.insert(0, os.path.dirname(__file__))
import importlib.util
_spec = importlib.util.spec_from_file_location(
    "warp_radar", os.path.join(os.path.dirname(__file__), "warp_radar.py")
)
_wr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_wr)
build_scene           = _wr.build_scene
generate_rays_kernel  = _wr.generate_rays_kernel
cast_rays_kernel      = _wr.cast_rays_kernel
assign_hit_vel_kernel = _wr.assign_hit_vel_kernel
CudaTimer             = _wr.CudaTimer
_GROUND_END = _wr._GROUND_END
_T1_END     = _wr._T1_END
_T2_END     = _wr._T2_END


# ── Benchmark helper ──────────────────────────────────────────────────────────

def bench(fn, n_warmup: int = 5, n_frames: int = 30) -> float:
    """Return average wall-clock time [ms] for fn() after warmup."""
    for _ in range(n_warmup):
        fn()
        torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end   = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(n_frames):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / n_frames


# ── Memory analysis ───────────────────────────────────────────────────────────

def print_bandwidth_table(params: FMCWRadarParams, flash_if: "FlashIFKernel | None",
                          t_warp_ms: float, t_flash_ms: float):
    n_rx  = params.n_virtual_rx
    n_c   = params.n_chirps
    n_s   = params.n_samples
    n_h   = params.n_rays_az * params.n_rays_el

    # ADC output: [N_rx, N_chirps, N_samples] complex64 = 8 bytes each
    adc_bytes = n_rx * n_c * n_s * 8

    # Hit input (4 arrays × float32 × N_rays): dist, amp, vel, dy
    hit_bytes = n_h * 4 * 4

    # Naive kernel: each of N_rx×N_c×N_s threads reads all N_hits
    naive_hit_rd = n_rx * n_c * n_s * n_h * 4 * 4

    # Flash kernel: each of N_rx×N_c programs reads all N_hits once
    flash_hit_rd = n_rx * n_c * n_h * 4 * 4

    def bw(bytes_total, ms):
        return (bytes_total / 1e9) / (ms / 1e3)

    peak = 1008.0   # RTX 4090 DRAM BW

    print(f"\n{'Metric':<40} {'Naive (Warp)':>18}  {'Flash-IF':>18}")
    print("─" * 80)
    print(f"  {'Time [ms]':<38} {t_warp_ms:>18.3f}  {t_flash_ms:>18.3f}")
    print(f"  {'Speedup vs Warp':<38} {'1.00x':>18}  "
          f"{t_warp_ms/max(t_flash_ms,0.001):>17.2f}x")
    print()
    print(f"  {'ADC output write [MB]':<38} {adc_bytes/1e6:>17.2f}   {adc_bytes/1e6:>17.2f}")
    print(f"  {'Hit data read (theoretical) [MB]':<38} "
          f"{naive_hit_rd/1e6:>17,.0f}   {flash_hit_rd/1e6:>17,.0f}")
    print(f"  {'Hit read reduction':<38} {'1×':>18}  {naive_hit_rd//flash_hit_rd:>17}×")
    print()
    if flash_if is not None:
        warp_bw  = bw(adc_bytes, t_warp_ms)
        flash_bw = bw(adc_bytes, t_flash_ms)
        print(f"  {'Achieved BW (output only) [GB/s]':<38} {warp_bw:>18.1f}  {flash_bw:>18.1f}")
        print(f"  {'% of peak DRAM BW (1008 GB/s)':<38} "
              f"{warp_bw/peak*100:>17.1f}%  {flash_bw/peak*100:>17.1f}%")
    print()
    print(f"  Note: On RTX 4090 (72 MB L2), {hit_bytes/1024:.0f} KB hit array fits in L2.")
    print(f"  Flash advantage grows with N_hits (dense scenes) and N_samples (wide BW).")
    print(f"  Theoretical hit-read reduction: {n_s}× (= N_samples).")


# ── Plot ──────────────────────────────────────────────────────────────────────

def plot_results(
    params:      FMCWRadarParams,
    t_warp:      float,
    t_flash:     float,
    triton_ok:   bool,
    out_path:    str,
):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n_rx = params.n_virtual_rx
    n_c  = params.n_chirps
    n_s  = params.n_samples
    n_h  = params.n_rays_az * params.n_rays_el

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle(
        "Flash-IF vs Warp IF Synthesis  |  Flash Attention Applied to FMCW Radar\n"
        f"N_rx={n_rx}  N_chirps={n_c}  N_samples={n_s}  N_rays={n_h}  "
        f"BLOCK_HITS={FlashIFKernel.BLOCK_HITS if triton_ok else 'N/A'}",
        fontsize=11, y=1.02,
    )

    # ── Left: timing bars ─────────────────────────────────────────────────────
    ax = axes[0]
    labels = ["Warp\n(naive)", "Flash-IF\n(Triton)"]
    times  = [t_warp, t_flash]
    colors = ["#2196F3", "#FF9800" if triton_ok else "#BBBBBB"]
    bars   = ax.bar(labels, times, color=colors, width=0.45,
                    edgecolor="white", linewidth=0.8)
    for bar, t in zip(bars, times):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.005 * max(times),
                f"{t:.3f} ms", ha="center", va="bottom", fontsize=11)
    speedup = t_warp / max(t_flash, 0.001)
    ax.set_ylabel("IF Synthesis time [ms]")
    ax.set_title(f"IF Synthesis Latency\n({'' if triton_ok else 'Triton N/A — '}speedup: {speedup:.2f}×)")
    ax.set_ylim(0, max(times) * 1.25)
    ax.grid(True, axis="y", alpha=0.35)

    # ── Right: HBM traffic comparison ────────────────────────────────────────
    ax2 = axes[1]
    naive_mb = n_rx * n_c * n_s * n_h * 4 * 4 / 1e6
    flash_mb = n_rx * n_c        * n_h * 4 * 4 / 1e6

    bars2 = ax2.bar(
        ["Naive\n(theoretical)", "Flash-IF\n(theoretical)"],
        [naive_mb, flash_mb],
        color=["#F44336", "#4CAF50"],
        width=0.45,
        edgecolor="white", linewidth=0.8,
    )
    for bar, v in zip(bars2, [naive_mb, flash_mb]):
        ax2.text(bar.get_x() + bar.get_width() / 2,
                 bar.get_height() + 0.02 * naive_mb,
                 f"{v:,.0f} MB", ha="center", va="bottom", fontsize=10)

    ax2.set_ylabel("Hit-data HBM reads [MB]")
    ax2.set_title(f"Theoretical Hit-Data HBM Traffic\n"
                  f"Reduction: {int(naive_mb/max(flash_mb,1))}× (= N_samples={n_s})")
    ax2.set_yscale("log")
    ax2.grid(True, which="both", axis="y", alpha=0.35)

    # Add annotation arrow
    ax2.annotate(
        f"÷{n_s}",
        xy=(1, flash_mb), xytext=(0.5, np.sqrt(naive_mb * flash_mb)),
        fontsize=14, color="#4CAF50", fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#4CAF50", lw=1.5),
    )

    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\n  Plot saved -> {os.path.abspath(out_path)}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    N_WARMUP = 5
    N_FRAMES = 30

    print("=== FMCW Radar Phase 6 — Flash-IF Benchmark ===\n")
    print(f"  Triton available : {_TRITON_OK}")

    wp.init()
    torch.cuda.set_device(0)
    print(f"  GPU              : {torch.cuda.get_device_name(0)}")
    print(f"  CUDA             : {torch.version.cuda}\n")

    params   = FMCWRadarParams()
    gpu_proc = GpuSignalProcessor(params)

    n_rays = params.n_rays_az * params.n_rays_el

    # ── Flash-IF kernel ───────────────────────────────────────────────────────
    flash_if = None
    if _TRITON_OK:
        try:
            flash_if = FlashIFKernel(params)
        except Exception as e:
            print(f"  [FlashIF] Init failed: {e}")

    # ── Build BVH scene + cast rays ───────────────────────────────────────────
    print("Building scene + casting rays...")
    verts, indices = build_scene()
    warp_mesh  = wp.Mesh(
        points=wp.array(verts, dtype=wp.vec3),
        indices=wp.array(indices, dtype=int),
    )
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

    def cast_scene():
        wp.launch(generate_rays_kernel, dim=n_rays,
                  inputs=[sensor_pos, sensor_quat, fov_az_half, fov_el_half,
                          params.n_rays_az, params.n_rays_el, ray_origins, ray_dirs])
        wp.launch(cast_rays_kernel, dim=n_rays,
                  inputs=[warp_mesh.id, ray_origins, ray_dirs,
                          params.max_range, n_rays,
                          hit_dist, hit_normal, hit_amp, hit_face])
        wp.launch(assign_hit_vel_kernel, dim=n_rays,
                  inputs=[hit_face, n_rays, _GROUND_END, _T1_END, _T2_END,
                          0.0, 5.0, -3.0, 0.0, hit_vel])
        wp.synchronize()

    cast_scene()
    n_hits = int(np.sum(hit_dist.numpy() > 0))
    print(f"  Hits: {n_hits} / {n_rays}  |  "
          f"Hit data: {n_hits * 4 * 4 / 1024:.1f} KB  (dist, amp, vel, dy)\n")

    # ── Warmup JIT ────────────────────────────────────────────────────────────
    print("Warmup (JIT compile)...")
    for _ in range(N_WARMUP):
        gpu_proc.synthesize_gpu(hit_dist, hit_amp, hit_vel, ray_dirs)
        torch.cuda.synchronize()
    if flash_if:
        for _ in range(N_WARMUP):
            flash_if.synthesize(hit_dist, hit_amp, hit_vel, ray_dirs)
            torch.cuda.synchronize()
    print("  Done.\n")

    # ── Benchmark ─────────────────────────────────────────────────────────────
    print(f"Benchmarking ({N_FRAMES} frames each)...")

    t_warp = bench(
        lambda: gpu_proc.synthesize_gpu(hit_dist, hit_amp, hit_vel, ray_dirs),
        N_WARMUP, N_FRAMES,
    )

    t_flash = t_warp   # default: same (shown as N/A if Triton absent)
    if flash_if:
        t_flash = bench(
            lambda: flash_if.synthesize(hit_dist, hit_amp, hit_vel, ray_dirs),
            N_WARMUP, N_FRAMES,
        )

    # ── Summary ───────────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("Flash Attention Analogy:")
    print(f"  Queries   = (rx, chirp) programs   [{params.n_virtual_rx} × {params.n_chirps}]")
    print(f"  Key/Values= hits (rang,vel,amp,dir) [{n_rays} rays]")
    print(f"  Output    = ADC samples per row     [{params.n_samples}]")
    print(f"  Tile size = BLOCK_HITS              [{FlashIFKernel.BLOCK_HITS if flash_if else 'N/A'}]")
    print(f"  HBM tiles = ceil(N_rays/BLOCK_HITS) [{n_rays // (FlashIFKernel.BLOCK_HITS if flash_if else 1)} passes per program]")

    print_bandwidth_table(params, flash_if, t_warp, t_flash)

    if not _TRITON_OK:
        print("\n  Triton not available — install via: pip install triton")
        print("  Flash-IF timing column shows Warp baseline.")

    # ── Plot ──────────────────────────────────────────────────────────────────
    out = os.path.join(os.path.dirname(__file__), "flash_benchmark.png")
    try:
        plot_results(params, t_warp, t_flash, bool(flash_if), out)
    except Exception as e:
        print(f"[Plot] {e}")

    print("\n=== Flash-IF Benchmark Complete ===")
    print("Key insight: Flash-IF reduces hit-data HBM reads by N_samples=256×,")
    print("matching Flash Attention's K/V-tile strategy for sequence models.")


if __name__ == "__main__":
    main()
