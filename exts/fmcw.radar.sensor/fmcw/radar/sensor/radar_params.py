"""
FMCW Radar Parameters
=====================
TI AWR1843 EVM 기반 기본값 (공개 스펙)
https://www.ti.com/product/AWR1843
"""
from dataclasses import dataclass
import math


@dataclass
class FMCWRadarParams:
    # ── RF Parameters ──────────────────────────────────────────────
    # AWR1843 medium-range config:
    #   B=500 MHz → range_res=0.30m, slope=12.5 GHz/s
    #   f_beat @ 50m = 2*12.5e9*50/3e8 = 4.17 MHz < Nyquist(5 MHz) → unambiguous up to 60m
    # High-res config: B=4 GHz → range_res=3.75cm, but max_range = 7.5m (ADC 10 Msps)
    f_start: float = 77.0e9        # Chirp start frequency [Hz]
    bandwidth: float = 500e6       # Sweep bandwidth B [Hz]  → range res = c/(2B) = 0.30 m
    chirp_duration: float = 40e-6  # Tc: chirp duration [s]
    idle_time: float = 5e-6        # Idle time between chirps [s]

    # ── ADC Sampling ───────────────────────────────────────────────
    n_samples: int = 256           # ADC samples per chirp  (range axis)
    sample_rate: float = 10e6      # Fs [Hz] → Nyquist 5 MHz → max_range ≈ 60 m

    # ── Frame Structure ────────────────────────────────────────────
    n_chirps: int = 128            # Chirps per frame (Doppler axis)
    n_tx: int = 2                  # TX antennas
    n_rx: int = 4                  # RX antennas  → virtual: n_tx * n_rx = 8

    # ── Antenna Array (linear, half-lambda spacing) ────────────────
    lambda_c: float = 3e8 / 77e9  # Center wavelength [m] ≈ 3.9 mm

    # ── Scene / Sensor ─────────────────────────────────────────────
    max_range: float = 50.0        # [m]
    fov_azimuth_deg: float = 120.0 # Horizontal FOV [deg]
    fov_elevation_deg: float = 20.0 # Vertical FOV [deg]
    n_rays_az: int = 64            # Ray grid azimuth resolution
    n_rays_el: int = 16            # Ray grid elevation resolution

    # ── Signal ─────────────────────────────────────────────────────
    tx_power_dbm: float = 12.0     # TX power [dBm]
    noise_figure_db: float = 15.0  # Receiver noise figure [dB]
    temperature_k: float = 290.0   # System temperature [K]

    # ── Derived (computed in __post_init__) ────────────────────────
    slope: float = 0.0             # Chirp slope S = B/Tc [Hz/s]
    range_resolution: float = 0.0  # c / (2*B) [m]
    velocity_resolution: float = 0.0  # lambda / (2 * n_chirps * Tc_total) [m/s]
    max_velocity: float = 0.0      # lambda / (4 * Tc_total) [m/s]
    n_virtual_rx: int = 0          # n_tx * n_rx

    def __post_init__(self):
        c = 3e8
        self.slope             = self.bandwidth / self.chirp_duration
        self.range_resolution  = c / (2.0 * self.bandwidth)
        Tc_total               = self.chirp_duration + self.idle_time
        self.velocity_resolution = self.lambda_c / (2.0 * self.n_chirps * Tc_total)
        self.max_velocity        = self.lambda_c / (4.0 * Tc_total)
        self.n_virtual_rx        = self.n_tx * self.n_rx

    def print_summary(self):
        print("=== FMCW Radar Parameters ===")
        print(f"  Start freq   : {self.f_start/1e9:.1f} GHz")
        print(f"  Bandwidth    : {self.bandwidth/1e9:.1f} GHz")
        print(f"  Range res    : {self.range_resolution*100:.2f} cm")
        print(f"  Max range    : {self.max_range:.1f} m")
        print(f"  Vel res      : {self.velocity_resolution*100:.2f} cm/s")
        print(f"  Max velocity : ±{self.max_velocity:.2f} m/s")
        print(f"  ADC samples  : {self.n_samples} × {self.n_chirps} chirps")
        print(f"  Virtual RX   : {self.n_virtual_rx} ({self.n_tx}TX × {self.n_rx}RX)")
        print(f"  Ray grid     : {self.n_rays_az} az × {self.n_rays_el} el = {self.n_rays_az*self.n_rays_el} rays")
