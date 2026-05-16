"""
FMCW Radar Phase 6 — Export & Validation
=========================================
Validates simulation output against theoretical predictions and exports data
in MATLAB-compatible (.mat) and CSV formats.

Validation suite (4 tests):
  1. Range accuracy   — detected range vs. beat-frequency theory (Δ < range_res)
  2. Velocity accuracy — detected velocity vs. Doppler theory  (Δ < vel_res)
  3. Power law         — peak power vs. 1/R⁴ radar equation fit  (RMS error [dB])
  4. CFAR false-alarm  — empirical Pfa on noise-only map vs. configured Pfa

Exports:
  standalone/detections.csv     — range, vel, power, az per detection
  standalone/radar_export.mat   — MATLAB struct (rd_map, range/vel bins, params)
  standalone/validation_report.png — 5-panel validation plot

MATLAB quick-start:
  >> d = load('radar_export.mat');
  >> imagesc(d.range_bins, d.vel_bins, d.rd_map_db);
  >> colormap jet; colorbar; xlabel('Range [m]'); ylabel('Vel [m/s]');

Run:
  isaac-sim-standalone-5.1.0\\python.bat standalone\\export_validate.py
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


# ── Synthetic targets for accuracy tests ──────────────────────────────────────
# (range_m, azimuth_deg, vel_mps, rcs_lin)
ACCURACY_TARGETS = [
    (10.0, -30.0,  5.0, 1.0),
    (20.0,   0.0, -3.0, 1.0),
    (35.0,  25.0,  0.0, 1.0),
]

# On-axis ranges for power-law sweep
POWER_LAW_RANGES = [5.0, 10.0, 15.0, 20.0, 25.0, 30.0]  # [m]


# ── Helpers ───────────────────────────────────────────────────────────────────

def make_hits(targets, n_rays):
    """Build synthetic Warp GPU arrays for a list of (range,az,vel,rcs) targets."""
    hit_dist_np = np.full(n_rays, -1.0, dtype=np.float32)
    hit_amp_np  = np.zeros(n_rays, dtype=np.float32)
    hit_vel_np  = np.zeros(n_rays, dtype=np.float32)
    ray_dirs_np = np.zeros((n_rays, 3), dtype=np.float32)
    for i, (r, az_deg, v, rcs) in enumerate(targets):
        az_rad            = np.deg2rad(az_deg)
        hit_dist_np[i]    = r
        hit_amp_np[i]     = rcs
        hit_vel_np[i]     = v
        ray_dirs_np[i]    = [np.cos(az_rad), np.sin(az_rad), 0.0]
    return (
        wp.array(hit_dist_np, dtype=float),
        wp.array(hit_amp_np,  dtype=float),
        wp.array(hit_vel_np,  dtype=float),
        wp.array(ray_dirs_np, dtype=wp.vec3),
    )


def theory_range(rng_bin, params):
    """Convert range FFT bin index to range [m]."""
    return rng_bin * 3e8 * params.sample_rate / (2.0 * params.slope * params.n_samples)


def theory_vel(dop_bin, params):
    """Convert Doppler FFT bin (after fftshift) to velocity [m/s]."""
    tc      = params.chirp_duration + params.idle_time
    vel_res = params.lambda_c / (2.0 * params.n_chirps * tc)
    return (dop_bin - params.n_chirps // 2) * vel_res


# ── Validation 1 + 2: range & velocity accuracy ───────────────────────────────

def validate_accuracy(gpu_proc, params, n_rays):
    print("\n[1/3] Range & Velocity Accuracy")
    print("=" * 60)

    hits   = make_hits(ACCURACY_TARGETS, n_rays)
    result = gpu_proc.process_gpu(*hits)
    dets   = result.get("detections",   [])
    doa    = result.get("doa_azimuths", [])

    range_res = 3e8 / (2.0 * params.bandwidth)
    tc        = params.chirp_duration + params.idle_time
    vel_res   = params.lambda_c / (2.0 * params.n_chirps * tc)

    print(f"\n  {'R_true':>7}  {'R_det':>7}  {'|ΔR|':>6}  "
          f"{'V_true':>7}  {'V_det':>7}  {'|ΔV|':>6}  "
          f"{'Az_true':>8}  {'Az_det':>8}")
    print("  " + "─" * 72)

    rows = []
    for r_t, az_t, v_t, _ in ACCURACY_TARGETS:
        best = min(dets, key=lambda d: abs(d[0] - r_t), default=None)
        if best is None:
            print(f"  {r_t:>7.1f}  *** NOT DETECTED ***")
            continue
        r_d, v_d, p_d = best
        j     = dets.index(best)
        az_d  = float(doa[j]) if j < len(doa) else float("nan")
        dr    = abs(r_d - r_t)
        dv    = abs(v_d - v_t)
        print(f"  {r_t:>7.1f}  {r_d:>7.2f}  {dr:>6.3f}  "
              f"  {v_t:>+6.2f}  {v_d:>+6.2f}  {dv:>6.4f}  "
              f"  {az_t:>+7.1f}°  {az_d:>+7.1f}°")
        rows.append((r_t, r_d, v_t, v_d, az_t, az_d))

    print(f"\n  Range resolution : {range_res*100:.2f} cm")
    print(f"  Velocity resolution: {vel_res*100:.2f} cm/s")
    all_dr = [abs(x[1] - x[0]) for x in rows]
    all_dv = [abs(x[3] - x[2]) for x in rows]
    if all_dr:
        print(f"  Max range error  : {max(all_dr)*100:.2f} cm  "
              f"({max(all_dr)/range_res*100:.1f}% of range_res)")
    if all_dv:
        print(f"  Max vel error    : {max(all_dv)*100:.2f} cm/s  "
              f"({max(all_dv)/vel_res*100:.1f}% of vel_res)")
    return rows, result


# ── Validation 3: power vs range (1/R⁴) ──────────────────────────────────────

def validate_power_law(gpu_proc, params, n_rays):
    print("\n[2/3] Power vs Range  (Radar Equation: P ∝ 1/R⁴)")
    print("=" * 60)

    powers = []
    for r_m in POWER_LAW_RANGES:
        hits   = make_hits([(r_m, 0.0, 0.0, 1.0)], n_rays)
        result = gpu_proc.process_gpu(*hits)
        dets   = result.get("detections", [])
        p_max  = max((d[2] for d in dets), default=float("nan"))
        powers.append(p_max)
        flag   = "" if not np.isnan(p_max) else "  [not detected]"
        print(f"  R = {r_m:5.1f} m   P_det = {p_max:>7.1f} dB{flag}")

    # Fit 1/R⁴ model: P_db = P0_db - 40*log10(R/R0)
    valid = [(r, p) for r, p in zip(POWER_LAW_RANGES, powers) if not np.isnan(p)]
    pred  = []
    rms   = float("nan")
    if len(valid) >= 2:
        r0, p0 = valid[0]
        pred   = [p0 + 40.0 * np.log10(r0 / r) for r in POWER_LAW_RANGES]
        errs   = [p - pp for (r, p), pp in zip(valid, pred[:len(valid)])]
        rms    = float(np.sqrt(np.mean([e**2 for e in errs])))
        print(f"\n  1/R⁴ fit anchored at R={r0:.0f} m, P={p0:.1f} dB")
        print(f"  RMS error vs theory: {rms:.2f} dB")
    return POWER_LAW_RANGES, powers, pred


# ── Validation 4: CFAR false-alarm rate ──────────────────────────────────────

def validate_cfar_pfa(gpu_proc, params, n_rays):
    print("\n[3/3] CFAR False-Alarm Rate")
    print("=" * 60)

    N_TRIALS  = 30
    n_cells   = params.n_chirps * (params.n_samples // 2)
    fa_counts = []

    # Build a "no-target" hit array (all miss: dist = -1)
    d_np = np.full(n_rays, -1.0, dtype=np.float32)
    a_np = np.zeros(n_rays, dtype=np.float32)
    v_np = np.zeros(n_rays, dtype=np.float32)
    r_np = np.zeros((n_rays, 3), dtype=np.float32)

    for _ in range(N_TRIALS):
        d_wp = wp.array(d_np, dtype=float)
        a_wp = wp.array(a_np, dtype=float)
        v_wp = wp.array(v_np, dtype=float)
        r_wp = wp.array(r_np, dtype=wp.vec3)
        result = gpu_proc.process_gpu(d_wp, a_wp, v_wp, r_wp)
        fa_counts.append(len(result.get("detections", [])))

    mean_fa   = float(np.mean(fa_counts))
    emp_pfa   = mean_fa / n_cells
    cfg_pfa   = gpu_proc.cfar_pfa
    ratio     = emp_pfa / max(cfg_pfa, 1e-12)

    print(f"\n  Configured Pfa  : {cfg_pfa:.2e}")
    print(f"  Empirical Pfa   : {emp_pfa:.2e}  ({N_TRIALS} noise-only trials)")
    print(f"  Mean FA / frame : {mean_fa:.2f}  ({n_cells} cells/frame)")
    print(f"  Ratio emp/cfg   : {ratio:.2f}×  (expect ≈1.0)")
    return emp_pfa, cfg_pfa, fa_counts, n_cells


# ── Export ────────────────────────────────────────────────────────────────────

def export_data(result, params, gpu_proc, out_dir):
    dets    = result.get("detections",   [])
    doa     = result.get("doa_azimuths", [])
    rd_map  = result.get("rd_map",       np.zeros((1, 1), dtype=np.float32))

    # ── CSV ───────────────────────────────────────────────────────────────────
    csv_path = os.path.join(out_dir, "detections.csv")
    with open(csv_path, "w") as f:
        f.write("range_m,vel_mps,power_db,az_deg\n")
        for i, (r, v, p) in enumerate(dets):
            az = float(doa[i]) if i < len(doa) else float("nan")
            f.write(f"{r:.4f},{v:.4f},{p:.4f},{az:.4f}\n")
    print(f"\n  CSV    -> {os.path.abspath(csv_path)}  ({len(dets)} rows)")

    # ── .mat / .npz ───────────────────────────────────────────────────────────
    tc      = params.chirp_duration + params.idle_time
    mat_data = {
        "rd_map_db":      rd_map.astype(np.float64),
        "range_bins":     gpu_proc.range_bins.astype(np.float64),
        "vel_bins":       gpu_proc.vel_bins.astype(np.float64),
        "detections":     (np.array([[r, v, p] for r, v, p in dets],
                                    dtype=np.float64).reshape(-1, 3)
                           if dets else np.empty((0, 3))),
        "doa_deg":        np.array(doa, dtype=np.float64),
        # Scalar radar parameters (MATLAB-friendly)
        "fc_hz":          float(params.f_start),
        "bandwidth_hz":   float(params.bandwidth),
        "slope_hzs":      float(params.slope),
        "n_chirps":       float(params.n_chirps),
        "n_samples":      float(params.n_samples),
        "n_virtual_rx":   float(params.n_virtual_rx),
        "lambda_c":       float(params.lambda_c),
        "range_res_m":    float(params.range_resolution),
        "vel_res_mps":    float(params.lambda_c / (2.0 * params.n_chirps * tc)),
        "max_vel_mps":    float(params.max_velocity),
        "cfar_pfa":       float(gpu_proc.cfar_pfa),
        "cfar_guard":     float(gpu_proc.cfar_guard),
        "cfar_train":     float(gpu_proc.cfar_train),
    }

    mat_path = os.path.join(out_dir, "radar_export.mat")
    try:
        import scipy.io
        scipy.io.savemat(mat_path, mat_data)
        kb = os.path.getsize(mat_path) / 1024.0
        print(f"  MAT    -> {os.path.abspath(mat_path)}  ({kb:.1f} KB)")
        print("  MATLAB : >> d = load('radar_export.mat');")
        print("           >> imagesc(d.range_bins, d.vel_bins, d.rd_map_db);")
    except ImportError:
        npz_path = mat_path.replace(".mat", ".npz")
        np.savez(npz_path, **mat_data)
        print(f"  NPZ    -> {os.path.abspath(npz_path)}  (scipy not installed)")
        mat_path = npz_path

    return csv_path, mat_path


# ── Plot ──────────────────────────────────────────────────────────────────────

def plot_validation(
    rows, ranges, powers, pred,
    emp_pfa, cfg_pfa, fa_counts, n_cells,
    result, gpu_proc, params, out_path,
):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec

    rd_map    = result.get("rd_map", np.zeros((1, 1)))
    r_bins    = gpu_proc.range_bins
    v_bins    = gpu_proc.vel_bins
    dets      = result.get("detections", [])
    range_res = params.range_resolution
    tc        = params.chirp_duration + params.idle_time
    vel_res   = params.lambda_c / (2.0 * params.n_chirps * tc)

    fig = plt.figure(figsize=(16, 10))
    gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.40, wspace=0.36)

    # ── Panel 1: RD map ───────────────────────────────────────────────────────
    ax0 = fig.add_subplot(gs[:, 0])
    lo, hi = np.percentile(rd_map, [5, 99])
    ax0.imshow(rd_map,
               extent=[r_bins[0], r_bins[-1], v_bins[-1], v_bins[0]],
               aspect="auto", cmap="jet", vmin=lo, vmax=hi)
    for r_t, az_t, v_t, _ in ACCURACY_TARGETS:
        ax0.plot(r_t, v_t, "w+", ms=12, mew=2.5,
                 label=f"T: {r_t:.0f}m / {v_t:+.0f}m/s")
    ax0.set_xlabel("Range [m]"); ax0.set_ylabel("Velocity [m/s]")
    ax0.set_title("Range-Doppler Map\n3 targets (az= -30°, 0°, +25°)")
    ax0.legend(fontsize=8, loc="upper right")

    # ── Panel 2: Range accuracy scatter ──────────────────────────────────────
    ax1 = fig.add_subplot(gs[0, 1])
    if rows:
        r_true = [x[0] for x in rows]; r_det = [x[1] for x in rows]
        lim    = [min(r_true) - 3, max(r_true) + 3]
        ax1.plot(lim, lim, "k--", lw=1, alpha=0.5, label="ideal")
        ax1.scatter(r_true, r_det, s=80, zorder=5, color="#2196F3")
        for rt, rd in zip(r_true, r_det):
            ax1.annotate(f"Δ={abs(rd-rt)*100:.1f}cm", (rt, rd),
                         textcoords="offset points", xytext=(5, 5), fontsize=8)
        ax1.set_xlabel("True Range [m]"); ax1.set_ylabel("Detected Range [m]")
        ax1.set_title(f"Range Accuracy\nres = {range_res*100:.1f} cm")
        ax1.legend(fontsize=8); ax1.grid(True, alpha=0.3)

    # ── Panel 3: Velocity accuracy scatter ───────────────────────────────────
    ax2 = fig.add_subplot(gs[0, 2])
    if rows:
        v_true = [x[2] for x in rows]; v_det = [x[3] for x in rows]
        lim    = [min(v_true) - 1, max(v_true) + 1]
        ax2.plot(lim, lim, "k--", lw=1, alpha=0.5, label="ideal")
        ax2.scatter(v_true, v_det, s=80, zorder=5, color="#FF9800")
        for vt, vd in zip(v_true, v_det):
            ax2.annotate(f"Δ={abs(vd-vt)*100:.1f}cm/s", (vt, vd),
                         textcoords="offset points", xytext=(5, 5), fontsize=8)
        ax2.set_xlabel("True Velocity [m/s]"); ax2.set_ylabel("Detected Velocity [m/s]")
        ax2.set_title(f"Velocity Accuracy\nres = {vel_res*100:.1f} cm/s")
        ax2.legend(fontsize=8); ax2.grid(True, alpha=0.3)

    # ── Panel 4: Power vs Range ───────────────────────────────────────────────
    ax3 = fig.add_subplot(gs[1, 1])
    valid_r = [r for r, p in zip(ranges, powers) if not np.isnan(p)]
    valid_p = [p for p in powers if not np.isnan(p)]
    ax3.scatter(valid_r, valid_p, s=80, zorder=5, color="#4CAF50", label="Simulation")
    if pred and len(pred) >= 2:
        ax3.plot(ranges[:len(pred)], pred, "r--", lw=1.5, label="Theory 1/R⁴")
        rms = np.sqrt(np.mean([(p - pp)**2
                                for p, pp in zip(valid_p, pred[:len(valid_p)])]))
        ax3.set_title(f"Power vs Range\nRMS vs 1/R⁴ theory: {rms:.2f} dB")
    else:
        ax3.set_title("Power vs Range  (1/R⁴)")
    ax3.set_xlabel("Range [m]"); ax3.set_ylabel("Detected Power [dB]")
    ax3.legend(fontsize=8); ax3.grid(True, alpha=0.3)

    # ── Panel 5: CFAR FA distribution ────────────────────────────────────────
    ax4 = fig.add_subplot(gs[1, 2])
    fa_max = max(fa_counts) if fa_counts else 1
    ax4.hist(fa_counts, bins=range(fa_max + 2), color="#9C27B0",
             edgecolor="white", linewidth=0.8, align="left")
    ax4.axvline(np.mean(fa_counts), color="red", ls="--", lw=1.5,
                label=f"Mean={np.mean(fa_counts):.1f}")
    ratio = emp_pfa / max(cfg_pfa, 1e-12)
    ax4.set_xlabel("False Alarms per Frame")
    ax4.set_ylabel("Count")
    ax4.set_title(f"CFAR False-Alarm Rate\n"
                  f"Emp={emp_pfa:.2e}  Cfg={cfg_pfa:.2e}  ({ratio:.1f}×)")
    ax4.legend(fontsize=8); ax4.grid(True, axis="y", alpha=0.3)

    fig.suptitle(
        "FMCW Radar Simulation — Validation Report (Phase 6)\n"
        "TI AWR1843  |  77 GHz  |  B=500 MHz  |  N_rx=8  |  GPU: Warp+cuFFT+Triton",
        fontsize=12, fontweight="bold",
    )
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\n  Plot   -> {os.path.abspath(out_path)}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("=== FMCW Radar Phase 6 — Export & Validation ===\n")

    wp.init()
    torch.cuda.set_device(0)
    print(f"GPU : {torch.cuda.get_device_name(0)}\n")

    params   = FMCWRadarParams()
    gpu_proc = GpuSignalProcessor(params)
    n_rays   = params.n_rays_az * params.n_rays_el
    out_dir  = os.path.dirname(__file__)

    # Warmup
    print("Warmup (JIT compile)...")
    dummy = make_hits([(10.0, 0.0, 0.0, 1.0)], n_rays)
    for _ in range(3):
        gpu_proc.process_gpu(*dummy)
        torch.cuda.synchronize()
    print("  Done.\n")

    # ── Run validation suite ──────────────────────────────────────────────────
    rows, main_result = validate_accuracy(gpu_proc, params, n_rays)
    ranges, powers, pred = validate_power_law(gpu_proc, params, n_rays)
    emp_pfa, cfg_pfa, fa_counts, n_cells = validate_cfar_pfa(gpu_proc, params, n_rays)

    # ── Export ────────────────────────────────────────────────────────────────
    print("\n[Export]")
    print("=" * 60)
    csv_path, mat_path = export_data(main_result, params, gpu_proc, out_dir)

    # ── Plot ──────────────────────────────────────────────────────────────────
    out = os.path.join(out_dir, "validation_report.png")
    try:
        plot_validation(
            rows, ranges, powers, pred,
            emp_pfa, cfg_pfa, fa_counts, n_cells,
            main_result, gpu_proc, params, out,
        )
    except Exception as e:
        print(f"[Plot] {e}")

    # ── Summary ───────────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("Validation Summary")
    print("=" * 60)
    print(f"  Range  accuracy : {len(rows)}/{len(ACCURACY_TARGETS)} targets detected")
    if rows:
        max_dr = max(abs(x[1] - x[0]) for x in rows)
        print(f"  Max range error : {max_dr*100:.2f} cm  "
              f"(range_res = {params.range_resolution*100:.1f} cm)")
        max_dv = max(abs(x[3] - x[2]) for x in rows)
        tc = params.chirp_duration + params.idle_time
        vr = params.lambda_c / (2.0 * params.n_chirps * tc)
        print(f"  Max vel error   : {max_dv*100:.2f} cm/s  "
              f"(vel_res = {vr*100:.1f} cm/s)")
    valid_p = [p for p in powers if not np.isnan(p)]
    if pred and valid_p:
        rms = np.sqrt(np.mean([(p - pp)**2
                                for p, pp in zip(valid_p, pred[:len(valid_p)])]))
        print(f"  Power law RMS   : {rms:.2f} dB  (vs 1/R⁴ theory)")
    print(f"  CFAR Pfa ratio  : {emp_pfa/max(cfg_pfa, 1e-12):.2f}×  "
          f"(emp={emp_pfa:.2e} / cfg={cfg_pfa:.2e})")
    print(f"\n  Outputs: {os.path.abspath(out_dir)}")
    print("    detections.csv, radar_export.mat, validation_report.png")
    print("\n=== Validation Complete ===")


if __name__ == "__main__":
    main()
