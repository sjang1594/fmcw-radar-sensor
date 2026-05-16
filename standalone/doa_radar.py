"""
FMCW Radar Phase 6 — MUSIC DOA Azimuth Estimation
===================================================
Demonstrates virtual aperture beamforming with the MUSIC algorithm.

Scene (synthetic, no BVH needed):
  Target 1 : R= 10 m  az= -30°  v= +5.0 m/s  (approaching)
  Target 2 : R= 20 m  az=   0°  v= -3.0 m/s  (receding)
  Target 3 : R= 35 m  az= +25°  v=  0.0 m/s  (static)

Pipeline:
  Synthetic hit arrays -> IF synthesis (Warp, GPU)
                       -> Per-element RD cube [N_rx, N_dop, N_rng]
                       -> CA-CFAR detections + bin indices
                       -> MUSIC: covariance eigendecompose -> pseudo-spectrum
                       -> Azimuth estimate per detection

MUSIC algorithm (ULA, single-snapshot per range-Doppler bin):
  x    = rd_cube[:, dop_bin, rng_bin]   steering vector [N_rx]
  R    = x x^H                          [N_rx, N_rx] rank-1 covariance
  eigh(R) -> V                          eigenvectors (ascending eigenvalue)
  V_N  = V[:, :-1]                      noise subspace (N_rx-1 vectors)
  P(θ) = 1 / ||V_N^H a(θ)||^2          MUSIC pseudo-spectrum
  θ̂   = argmax P(θ)                    azimuth estimate

Outputs:
  doa_music.png  — MUSIC pseudo-spectra for each detection (2-panel plot)

Run:
  isaac-sim-standalone-5.1.0\\python.bat standalone\\doa_radar.py
"""

import sys, os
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


# ── Synthetic scene ───────────────────────────────────────────────────────────
# Each entry: (range_m, azimuth_deg, vel_mps)
# Azimuth measured from sensor forward (+X axis), positive = left (+Y direction)
TARGETS = [
    (10.0, -30.0,  5.0),   # T1: 10m, az=-30°, approaching
    (20.0,   0.0, -3.0),   # T2: 20m, az=  0°, receding
    (35.0,  25.0,  0.0),   # T3: 35m, az=+25°, static
]


def make_synthetic_hits(
    targets: list,
    n_rays:  int,
    params:  FMCWRadarParams,
) -> tuple:
    """
    Build Warp GPU arrays simulating point-target ray hits at known azimuths.

    Returns (hit_dist_wp, hit_amp_wp, hit_vel_wp, ray_dirs_wp)
    where entries 0..N_targets-1 contain the target hits,
    remaining entries are misses (hit_dist = -1).
    """
    n_tgt = len(targets)
    hit_dist_np = np.full(n_rays, -1.0, dtype=np.float32)
    hit_amp_np  = np.zeros(n_rays, dtype=np.float32)
    hit_vel_np  = np.zeros(n_rays, dtype=np.float32)
    ray_dirs_np = np.zeros((n_rays, 3), dtype=np.float32)

    for i, (r_m, az_deg, v_mps) in enumerate(targets):
        az_rad = np.deg2rad(az_deg)
        hit_dist_np[i] = r_m
        hit_amp_np[i]  = 1.0                       # unit RCS
        hit_vel_np[i]  = v_mps
        # Ray direction: sensor forward = +X, left = +Y, up = +Z
        ray_dirs_np[i] = [np.cos(az_rad), np.sin(az_rad), 0.0]

    return (
        wp.array(hit_dist_np, dtype=float),
        wp.array(hit_amp_np,  dtype=float),
        wp.array(hit_vel_np,  dtype=float),
        wp.array(ray_dirs_np, dtype=wp.vec3),
    )


# ── DOA accuracy table ────────────────────────────────────────────────────────

def print_doa_table(detections: list, doa_deg: list, targets: list):
    """Print estimated vs true azimuth for each detection matched by range."""
    print(f"\n{'Range [m]':>10}  {'Vel [m/s]':>10}  {'P [dB]':>8}  "
          f"{'Az_est [°]':>10}  {'Az_true [°]':>11}  {'Err [°]':>8}")
    print("  " + "-" * 66)

    for (r_m, v_mps, p_db), az_e in zip(detections, doa_deg):
        # Match detection to nearest target by range
        az_true = None
        best_dr = 999.0
        for r_t, az_t, v_t in targets:
            if abs(r_m - r_t) < best_dr:
                best_dr = abs(r_m - r_t)
                az_true = az_t
        err = az_e - az_true if az_true is not None else float("nan")
        az_t_str = f"{az_true:+.1f}" if az_true is not None else "  N/A"
        print(f"  {r_m:>10.2f}  {v_mps:>+10.3f}  {p_db:>8.1f}  "
              f"  {az_e:>+8.1f}°    {az_t_str:>8}°  {err:>+7.1f}°")


# ── Plot ──────────────────────────────────────────────────────────────────────

def plot_results(
    detections:  list,
    doa_deg:     list,
    spectra:     torch.Tensor,   # [N_det, K] float32 GPU
    theta_grid:  torch.Tensor,   # [K] float32 GPU
    rd_map:      np.ndarray,     # [N_dop, N_rng]
    range_bins:  np.ndarray,
    vel_bins:    np.ndarray,
    targets:     list,
    out_path:    str,
):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    theta_np = theta_grid.cpu().numpy()
    spec_np  = spectra.cpu().numpy()          # [N_det, K]
    n_det    = len(detections)

    # ── Figure layout ─────────────────────────────────────────────────────────
    fig = plt.figure(figsize=(16, 8))
    # Left: Range-Doppler map
    ax_rd = fig.add_subplot(1, 2, 1)
    # Right: MUSIC spectra stacked vertically
    spec_axes = []
    for i in range(n_det):
        ax = fig.add_subplot(n_det, 2, 2 + i * 2)
        spec_axes.append(ax)

    # ── RD map ────────────────────────────────────────────────────────────────
    lo = np.percentile(rd_map, 5)
    hi = np.percentile(rd_map, 99)
    im = ax_rd.imshow(
        rd_map,
        extent=[range_bins[0], range_bins[-1], vel_bins[-1], vel_bins[0]],
        aspect="auto", cmap="jet", vmin=lo, vmax=hi,
    )
    plt.colorbar(im, ax=ax_rd, label="Power [dB]")
    # Mark true target positions
    colors_t = ["#FF6B6B", "#4ECDC4", "#45B7D1"]
    for (r_t, az_t, v_t), c in zip(targets, colors_t):
        ax_rd.axvline(r_t, color=c, ls="--", lw=1.2,
                      label=f"T: {r_t:.0f}m az={az_t:+.0f}°")
    ax_rd.set_xlabel("Range [m]"); ax_rd.set_ylabel("Velocity [m/s]")
    ax_rd.set_title("Range-Doppler Map\n(CFAR detections marked)")
    ax_rd.legend(fontsize=8)

    # Overlay CFAR detections on RD map
    for r_m, v_mps, _ in detections:
        ax_rd.plot(r_m, v_mps, "w+", ms=10, mew=2)

    # ── MUSIC pseudo-spectra ───────────────────────────────────────────────────
    for i, ((r_m, v_mps, p_db), az_e) in enumerate(zip(detections, doa_deg)):
        ax = spec_axes[i]

        # Normalize spectrum for display
        s = spec_np[i]
        s_norm = s / s.max()

        ax.plot(theta_np, 10 * np.log10(s_norm + 1e-10), lw=1.5, color="#2196F3")

        # True azimuth line
        az_true = None
        for r_t, az_t, v_t in targets:
            if abs(r_m - r_t) < 2.0:
                az_true = az_t
        if az_true is not None:
            ax.axvline(az_true, color="red",   ls="--", lw=1.2, label=f"True {az_true:+.0f}°")
        ax.axvline(az_e,    color="lime",  ls="-",  lw=1.5, label=f"Est  {az_e:+.1f}°")
        ax.axvline(az_e,    color="lime",  ls="-",  lw=1.5)

        ax.set_xlim(-90, 90)
        ax.set_ylim(-40, 2)
        ax.set_ylabel("Power [dB]")
        ax.set_title(f"MUSIC spectrum — R={r_m:.1f}m  V={v_mps:+.2f}m/s")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.35)
        if i == n_det - 1:
            ax.set_xlabel("Azimuth [°]")

    plt.suptitle(
        f"FMCW MIMO Virtual Aperture — MUSIC DOA (N={len(targets)} targets, "
        f"N_rx=8 virtual elements, d=λ/2)",
        fontsize=12, y=1.01,
    )
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\n  Plot saved -> {os.path.abspath(out_path)}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("=== FMCW Radar Phase 6 — MUSIC DOA Azimuth Estimation ===\n")

    wp.init()
    torch.cuda.set_device(0)
    print(f"GPU : {torch.cuda.get_device_name(0)}\n")

    params   = FMCWRadarParams()
    gpu_proc = GpuSignalProcessor(params)
    n_rays   = params.n_rays_az * params.n_rays_el

    print("Scene (synthetic, no BVH):")
    print(f"  {'Target':>8}  {'Range':>8}  {'Azimuth':>10}  {'Velocity':>10}")
    print("  " + "-" * 42)
    for i, (r, az, v) in enumerate(TARGETS):
        print(f"  {i+1:>8}  {r:>7.1f}m  {az:>+9.1f}°  {v:>+9.1f} m/s")
    print(f"\n  Virtual array: {params.n_virtual_rx} elements  "
          f"(d = λ/2 = {params.lambda_c/2*1e3:.2f} mm)")
    print(f"  MUSIC angle grid: {gpu_proc.n_music_angles} points  "
          f"(-90° to +90°, 0.5° resolution)\n")

    # ── Build synthetic hit arrays ────────────────────────────────────────────
    hit_dist_wp, hit_amp_wp, hit_vel_wp, ray_dirs_wp = make_synthetic_hits(
        TARGETS, n_rays, params
    )

    # ── Warmup (JIT compile) ──────────────────────────────────────────────────
    print("Warmup (JIT compile)...")
    for _ in range(3):
        gpu_proc.synthesize_gpu(hit_dist_wp, hit_amp_wp, hit_vel_wp, ray_dirs_wp)
        torch.cuda.synchronize()
    print("  Done.\n")

    # ── Full GPU pipeline ─────────────────────────────────────────────────────
    import time
    t0  = time.perf_counter()

    adc      = gpu_proc.synthesize_gpu(hit_dist_wp, hit_amp_wp, hit_vel_wp, ray_dirs_wp)
    rd_cube  = gpu_proc._rd_cube_gpu(adc)
    rd_power = torch.sum(torch.abs(rd_cube) ** 2, dim=0)

    detections, det_idx = gpu_proc._cfar_gpu(rd_power)
    az_est, spectra     = gpu_proc.music_doa_gpu(rd_cube, det_idx)
    torch.cuda.synchronize()

    t_ms = (time.perf_counter() - t0) * 1000.0

    # Convert to numpy / Python
    doa_deg    = az_est.cpu().tolist() if len(az_est) > 0 else []
    rd_power_np = rd_power.cpu().numpy()
    rd_map_db   = (10.0 * np.log10(rd_power_np + 1e-30)).astype(np.float32)

    # ── Print results ─────────────────────────────────────────────────────────
    print(f"Pipeline time (IF+FFT+CFAR+MUSIC): {t_ms:.2f} ms")
    print(f"CFAR detections: {len(detections)}")

    print_doa_table(detections, doa_deg, TARGETS)

    # ── Theoretical resolution limit (Rayleigh criterion for ULA) ────────────
    N_rx = params.n_virtual_rx
    # HPBW ≈ 0.886 * lambda / (N * d) in radians, d = lambda/2
    hpbw_rad = 0.886 * 2.0 / N_rx     # simplified for d = lambda/2
    hpbw_deg = np.rad2deg(hpbw_rad)
    print(f"\nULA theoretical beamwidth (HPBW): {hpbw_deg:.1f}°  "
          f"(N_rx={N_rx}, d=λ/2)")
    print(f"MUSIC resolution: < 1° at SNR >> 0 dB  (super-resolution, beats HPBW)")

    # ── Plot ──────────────────────────────────────────────────────────────────
    out = os.path.join(os.path.dirname(__file__), "doa_music.png")
    try:
        plot_results(
            detections  = detections,
            doa_deg     = doa_deg,
            spectra     = spectra,
            theta_grid  = gpu_proc.theta_grid,
            rd_map      = rd_map_db,
            range_bins  = gpu_proc.range_bins,
            vel_bins    = gpu_proc.vel_bins,
            targets     = TARGETS,
            out_path    = out,
        )
    except Exception as e:
        print(f"[Plot] {e}")

    print("\n=== Phase 6 MUSIC DOA Complete ===")
    print("MIMO virtual aperture: 8 elements, d=λ/2 ULA")
    print("Super-resolution azimuth from single range-Doppler snapshot")


if __name__ == "__main__":
    main()
