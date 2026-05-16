"""
EO/IR Sensor Parameters
========================
Dataclasses for LWIR (FLIR Boson 640) and VIS (Sony IMX490 downsampled) sensors.
Derived focal lengths are computed in __post_init__.
"""

import math
from dataclasses import dataclass, field


@dataclass
class LWIRSensorParams:
    """
    LWIR thermal camera parameters — based on FLIR Boson 640.

    Spectral band : 8–14 µm (LWIR)
    Pixel pitch   : 12 µm VOx microbolometer
    """
    # ── Detector geometry ────────────────────────────────────────────────────
    width:           int   = 640
    height:          int   = 512
    fov_h_deg:       float = 57.0    # FLIR ADK horizontal FOV [deg]
    fov_v_deg:       float = 46.0    # FLIR ADK vertical FOV [deg]
    pixel_size_m:    float = 12e-6   # 12 µm VOx pixel pitch

    # ── Spectral band ────────────────────────────────────────────────────────
    lam_lo_um:       float = 8.0     # band lower limit [µm]
    lam_hi_um:       float = 14.0    # band upper limit [µm]

    # ── Noise model ──────────────────────────────────────────────────────────
    netd_mK:         float = 40.0    # NETD [milli-Kelvin] — Boson = 40, Boson+ = 15

    # ── Scene / atmosphere ───────────────────────────────────────────────────
    env_temp_K:      float = 293.0   # ambient temperature [K]
    vis_range_m:     float = 10_000.0  # meteorological visibility [m] (clear: 10 km)

    # ── Planck LUT ───────────────────────────────────────────────────────────
    planck_lut_size: int   = 4000    # LUT points: T = 200..600 K (0.1 K step)
    planck_t_min_K:  float = 200.0   # LUT T minimum [K]
    planck_t_max_K:  float = 600.0   # LUT T maximum [K]

    # ── Derived (populated in __post_init__) ─────────────────────────────────
    fx: float = field(init=False)
    fy: float = field(init=False)
    cx: float = field(init=False)
    cy: float = field(init=False)
    n_rays: int = field(init=False)
    beta:   float = field(init=False)  # Beer-Lambert extinction coeff [1/m]

    def __post_init__(self):
        # Pinhole focal lengths from FOV
        self.fx = (self.width  / 2.0) / math.tan(math.radians(self.fov_h_deg / 2.0))
        self.fy = (self.height / 2.0) / math.tan(math.radians(self.fov_v_deg / 2.0))
        self.cx = self.width  / 2.0
        self.cy = self.height / 2.0
        self.n_rays = self.width * self.height
        # Koschmieder's law: β ≈ 3.912 / vis_range_m
        self.beta = 3.912 / max(self.vis_range_m, 1.0)

    def print_summary(self):
        print(
            f"[LWIRSensorParams]  {self.width}×{self.height} px  "
            f"FOV {self.fov_h_deg}×{self.fov_v_deg}°  "
            f"fx={self.fx:.1f}  fy={self.fy:.1f}  "
            f"NETD={self.netd_mK} mK  beta={self.beta:.5f}/m  "
            f"band {self.lam_lo_um}-{self.lam_hi_um} um"
        )


@dataclass
class VISSensorParams:
    """
    Visible-light camera parameters — Sony IMX490 downsampled to 640×360.

    Full-well capacity: 10,000 e-
    Read noise: 2.5 e-
    ADC: 12-bit
    """
    # ── Detector geometry ────────────────────────────────────────────────────
    width:           int   = 640
    height:          int   = 360
    fov_h_deg:       float = 120.0   # wide-angle automotive FOV
    fov_v_deg:       float = 67.5

    # ── Noise / dynamic range ────────────────────────────────────────────────
    full_well_e:     int   = 10_000  # full-well capacity [e-]
    read_noise_e:    float = 2.5     # read noise [e- RMS]
    dark_current:    float = 0.05    # dark current [e-/s]
    adc_bits:        int   = 12      # ADC resolution

    # ── Scene illumination ───────────────────────────────────────────────────
    ambient_lux:        float = 1000.0   # ambient illuminance [lux] (clear day)
    sun_elevation_deg:  float = 45.0     # sun elevation above horizon [deg]
    integration_time_s: float = 1e-3     # exposure time [s]

    # ── Atmosphere (VIS Beer-Lambert) ────────────────────────────────────────
    vis_range_m:        float = 10_000.0  # meteorological visibility [m]
    sky_irradiance:     float = 0.6       # normalised sky irradiance [0,1]

    # ── Derived (populated in __post_init__) ─────────────────────────────────
    fx:       float = field(init=False)
    fy:       float = field(init=False)
    cx:       float = field(init=False)
    cy:       float = field(init=False)
    n_rays:   int   = field(init=False)
    sun_dir:  tuple = field(init=False)   # (sx, sy, sz) unit vector
    beta_vis: float = field(init=False)   # Koschmieder extinction [1/m]

    def __post_init__(self):
        self.fx = (self.width  / 2.0) / math.tan(math.radians(self.fov_h_deg / 2.0))
        self.fy = (self.height / 2.0) / math.tan(math.radians(self.fov_v_deg / 2.0))
        self.cx = self.width  / 2.0
        self.cy = self.height / 2.0
        self.n_rays = self.width * self.height
        el = math.radians(self.sun_elevation_deg)
        self.sun_dir = (math.cos(el), 0.0, math.sin(el))
        # Koschmieder's law (same formula as LWIR, different visibility range)
        self.beta_vis = 3.912 / max(self.vis_range_m, 1.0)

    def print_summary(self):
        print(
            f"[VISSensorParams]   {self.width}×{self.height} px  "
            f"FOV {self.fov_h_deg}×{self.fov_v_deg}°  "
            f"fx={self.fx:.1f}  fy={self.fy:.1f}  "
            f"FWC={self.full_well_e} e-  ADC={self.adc_bits}-bit  "
            f"lux={self.ambient_lux}"
        )
