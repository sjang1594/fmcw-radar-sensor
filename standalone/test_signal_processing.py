"""
Standalone test — Isaac Sim 없이 신호처리 파이프라인 검증
==========================================================
Ray caster 는 mock으로 대체:
  - 10m, 20m, 35m 에 정지 타겟 3개
  - 각 타겟 RCS 진폭: 1.0, 0.7, 0.5

Run:
  cd fmcw-radar-sensor
  python standalone/test_signal_processing.py
"""
import sys
import os

# Extension 경로 추가
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "exts", "fmcw.radar.sensor"))

# Standalone 테스트: Isaac Sim 내 Warp 경로 추가
ISAAC_SIM_ROOT = r"C:\isaacsim\isaac-sim-standalone-5.1.0"
WARP_PATH = os.path.join(ISAAC_SIM_ROOT, "extscache", "omni.warp.core-1.8.2+wx64")
if os.path.exists(WARP_PATH) and WARP_PATH not in sys.path:
    sys.path.insert(0, WARP_PATH)

import numpy as np
import matplotlib
matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt

from fmcw.radar.sensor.radar_params import FMCWRadarParams
from fmcw.radar.sensor.if_signal import IFSignalSynthesizer
from fmcw.radar.sensor.signal_processor import SignalProcessor


def mock_ray_cast(params: FMCWRadarParams):
    """
    실제 Warp ray cast 대신 mock 타겟으로 hit_dist, hit_amp 생성.
    """
    n_rays = params.n_rays_az * params.n_rays_el
    hit_dist = np.full(n_rays, -1.0, dtype=np.float32)
    hit_amp  = np.zeros(n_rays, dtype=np.float32)

    # 타겟 3개: 10m, 20m, 35m
    targets = [(10.0, 1.0), (20.0, 0.7), (35.0, 0.5)]
    rays_per_target = n_rays // len(targets)

    for i, (dist, amp) in enumerate(targets):
        start = i * rays_per_target
        end   = start + rays_per_target
        hit_dist[start:end] = dist
        hit_amp[start:end]  = amp

    return hit_dist, hit_amp


def main():
    print("=== FMCW Radar Signal Processing Test (Standalone) ===\n")

    params = FMCWRadarParams()
    params.print_summary()
    print()

    # ── Mock ray cast
    hit_dist, hit_amp = mock_ray_cast(params)
    print(f"Ray cast: {np.sum(hit_dist > 0)} hits / {len(hit_dist)} rays")

    # ── IF Signal
    synth  = IFSignalSynthesizer(params)
    adc    = synth.synthesize(hit_dist, hit_amp)
    print(f"ADC cube shape: {adc.shape}  dtype: {adc.dtype}")
    print(f"ADC power: {10*np.log10(np.mean(np.abs(adc)**2)+1e-30):.1f} dB")

    # ── Signal Processing
    proc   = SignalProcessor(params)
    result = proc.process(adc)

    rd_map  = result["rd_map"]
    r_bins  = result["range_bins"]
    v_bins  = result["vel_bins"]
    dets    = result["detections"]

    print(f"\nRange-Doppler map: {rd_map.shape}  ({r_bins[0]:.2f} ~ {r_bins[-1]:.2f} m)")
    print(f"Velocity axis:     {v_bins[0]:.2f} ~ {v_bins[-1]:.2f} m/s")
    print(f"\nDetections ({len(dets)} total):")
    for r_m, v_mps, pdb in sorted(dets, key=lambda x: -x[2])[:10]:
        print(f"  Range: {r_m:6.2f} m   Vel: {v_mps:+6.3f} m/s   Power: {pdb:6.1f} dB")

    # Expected targets around 10, 20, 35 m
    print("\nExpected targets: 10.0 m, 20.0 m, 35.0 m")
    print("Check detections above match these ranges.")

    # ── Save Range-Doppler plot
    fig, ax = plt.subplots(figsize=(10, 6))
    im = ax.imshow(
        rd_map,
        extent=[r_bins[0], r_bins[-1], v_bins[-1], v_bins[0]],
        aspect="auto",
        cmap="jet",
        vmin=np.percentile(rd_map, 10),
        vmax=np.percentile(rd_map, 99),
    )
    plt.colorbar(im, ax=ax, label="Power [dB]")
    ax.set_xlabel("Range [m]")
    ax.set_ylabel("Velocity [m/s]")
    ax.set_title(f"Range-Doppler Map  (TI AWR1843 params, 3 static targets)")

    out_path = os.path.join(os.path.dirname(__file__), "rd_map_test.png")
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"\nRange-Doppler map saved: {out_path}")

    return len(dets) > 0


if __name__ == "__main__":
    ok = main()
    sys.exit(0 if ok else 1)
