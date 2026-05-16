"""
GPU Signal Processor  (Phase 6: MUSIC DOA)
==========================================
Physics-based FMCW: Doppler + DOA inter-element phase + MUSIC azimuth estimation.

IF signal model (per hit h, virtual element rx, chirp m, sample n):
  f_beat  = S * 2*R_h / c                           range beat frequency
  f_dop   = 2 * v_r_h / lambda                      Doppler (v_r > 0 = approaching)
  phi_rx  = pi * rx * sin(az_h)                     ULA inter-element phase (d=lambda/2)

  x[rx,m,n] = A_h * exp(j * 2*pi * (f_beat*t_n + f_dop*t_m) + j*phi_rx)

Pipeline (all GPU, zero CPU round-trips):
  Ray cast (Warp BVH)  -> hit_dist, hit_amp, hit_face  (GPU)
  Vel assignment       -> hit_vel[N_rays]               (GPU, face->vel LUT)
  IF synthesis (Warp)  -> adc[N_rx, N_chirps, N_samples](GPU, vec2f)
  _rd_cube_gpu()       -> rd_cube[N_rx, N_dop, N_rng]  (GPU, complex64, cuFFT)
  non-coherent sum     -> rd_power[N_dop, N_rng]        (GPU, float32)
  GPU CA-CFAR (conv1d) -> detections + bin indices      (GPU -> tiny CPU list)
  MUSIC DOA            -> azimuth per detection          (GPU, torch.linalg.eigh)

Memory layout:
  adc_gpu     : torch.complex64  [N_virt_rx, N_chirps, N_samples]
  rd_cube_gpu : torch.complex64  [N_virt_rx, N_dop,    N_rng]
  rd_power    : torch.float32    [N_dop,     N_rng]
  A_music     : torch.complex64  [N_virt_rx, N_theta]   (pre-computed steering matrix)
"""

import sys, os
import numpy as np
import torch
import torch.nn.functional as F

import warp as wp

from .radar_params import FMCWRadarParams


# ── Constants (compile-time for Warp kernel) ─────────────────────────────────
_C = 3e8   # speed of light


# ── Warp kernel: GPU IF synthesis (Phase 3 — Doppler + DOA) ──────────────────
# Each thread: one (rx, chirp, sample) entry in the ADC cube.
# Loops over all valid hits and accumulates the complex IF signal:
#
#   x[rx,m,n] = sum_h  A_h * exp(j * [2*pi*(f_beat*t_n + f_dop*t_m) + phi_rx])
#
# where:
#   f_beat = S * 2R/c          (range beat)
#   f_dop  = 2*v_r/lambda      (Doppler; v_r > 0 = approaching)
#   phi_rx = pi * rx * sin(az) (ULA element phase, d = lambda/2)
@wp.kernel
def if_synthesis_kernel(
    hit_dist:  wp.array(dtype=float),         # [N_rays]  -1 = no hit
    hit_amp:   wp.array(dtype=float),         # [N_rays]  Lambertian amplitude
    hit_vel:   wp.array(dtype=float),         # [N_rays]  radial velocity [m/s]
    ray_dirs:  wp.array(dtype=wp.vec3),       # [N_rays]  ray unit directions
    n_rays:    int,
    # FMCW parameters
    slope:     float,    # S = B/Tc  [Hz/s]
    fs:        float,    # ADC sample rate [Hz]
    tc_total:  float,    # chirp period (chirp + idle) [s]
    lam:       float,    # wavelength [m]
    d_elem:    float,    # virtual element spacing [m]  (= lambda/2)
    n_chirps:  int,
    n_samples: int,
    # Output
    adc:       wp.array3d(dtype=wp.vec2f),    # [N_rx, N_chirps, N_samples]
):
    rx, chirp, sample = wp.tid()

    t_s = float(sample) / fs           # sample time within chirp
    t_m = float(chirp)  * tc_total     # chirp start time

    real_acc = float(0.0)
    imag_acc = float(0.0)

    pi2 = float(6.283185307179586)     # 2*pi

    for h in range(n_rays):
        dist = hit_dist[h]
        if dist < float(0.0):
            continue

        amp = hit_amp[h]

        # Path loss: 1/R^2 (simplified radar range equation)
        path_loss = amp / (dist * dist + float(1e-6))

        # Beat frequency: f_beat = S * 2R/c
        f_beat = slope * float(2.0) * dist / float(3e8)

        # Doppler frequency: f_dop = 2*v_r/lambda  (v_r > 0 = approaching target)
        f_dop = float(2.0) * hit_vel[h] / lam

        # DOA inter-element phase for ULA (Y-axis array, half-wavelength spacing):
        #   phi = 2*pi * rx * d_elem * sin(az) / lambda
        # With d_elem = lambda/2: phi = pi * rx * sin(az)
        d   = ray_dirs[h]
        az  = wp.atan2(d[1], d[0])                          # azimuth in XY plane
        phi = pi2 * float(rx) * d_elem * wp.sin(az) / lam  # element phase shift

        # Total IF phase: range + Doppler + spatial (DOA)
        phase = pi2 * (f_beat * t_s + f_dop * t_m) + phi

        real_acc = real_acc + path_loss * wp.cos(phase)
        imag_acc = imag_acc + path_loss * wp.sin(phase)

    adc[rx, chirp, sample] = wp.vec2f(real_acc, imag_acc)


class GpuSignalProcessor:
    """
    Full GPU signal processing pipeline for FMCW radar.
    Uses Warp for IF synthesis, torch.fft for Range/Doppler FFT.
    """

    def __init__(self, params: FMCWRadarParams):
        self.p = params
        self.device = "cuda:0"

        # Pre-compute constants
        self.slope     = float(params.slope)
        self.fs        = float(params.sample_rate)
        self.tc_total  = float(params.chirp_duration + params.idle_time)
        self.lam       = float(params.lambda_c)

        # Warp ADC buffer: [N_rx, N_chirps, N_samples] as vec2f
        self.adc_wp = wp.zeros(
            (params.n_virtual_rx, params.n_chirps, params.n_samples),
            dtype=wp.vec2f,
        )

        # Hanning windows (torch, GPU)
        self.win_range   = torch.hann_window(params.n_samples,
                                              device=self.device)  # [N_samples]
        self.win_doppler = torch.hann_window(params.n_chirps,
                                              device=self.device)  # [N_chirps]

        # Range axis [m]
        c = 3e8
        self.range_bins = (
            np.arange(params.n_samples // 2) * c * params.sample_rate
            / (2.0 * params.slope * params.n_samples)
        ).astype(np.float32)

        # Velocity axis [m/s]
        self.vel_bins = np.fft.fftshift(
            np.fft.fftfreq(params.n_chirps, d=self.tc_total) * params.lambda_c / 2.0
        ).astype(np.float32)

        # CFAR parameters
        self.cfar_guard = 2
        self.cfar_train = 8
        self.cfar_pfa   = 1e-4

        # Pre-compute GPU CFAR averaging kernel (reused every frame, zero allocation)
        _g, _t = self.cfar_guard, self.cfar_train
        _ks = 2 * (_g + _t) + 1
        _k  = torch.zeros(_ks, dtype=torch.float32, device=self.device)
        _k[:_t]       = 1.0 / float(2 * _t)   # left training window
        _k[_ks - _t:] = 1.0 / float(2 * _t)   # right training window
        self.cfar_kernel_gpu = _k.view(1, 1, -1)           # [1, 1, kernel_size]
        self.cfar_alpha      = float(_t * (self.cfar_pfa ** (-1.0 / _t) - 1.0))

        # Virtual element spacing: half-wavelength ULA (TI AWR1843 virtual aperture)
        self.d_elem = float(params.lambda_c / 2.0)        # [m]

        # ── MUSIC DOA: pre-compute steering matrix ────────────────────────────
        # theta_grid : [K] azimuths in degrees, -90 to +90 in 0.5° steps
        # A_music    : [N_rx, K] complex steering vectors
        #   a(theta) = [1, e^{j*pi*sin(theta)}, ..., e^{j*(N_rx-1)*pi*sin(theta)}]
        self.n_music_angles = 361   # 0.5° resolution
        self.theta_grid = torch.linspace(
            -90.0, 90.0, self.n_music_angles, device=self.device
        )                                                         # [K] degrees
        sin_theta = torch.sin(torch.deg2rad(self.theta_grid))    # [K]
        n_elem    = torch.arange(
            params.n_virtual_rx, device=self.device, dtype=torch.float32
        )                                                         # [N_rx]
        phases    = torch.pi * n_elem.unsqueeze(1) * sin_theta.unsqueeze(0)
        self.A_music = torch.exp(1j * phases).to(torch.complex64)  # [N_rx, K]

    # ── Step 1: IF synthesis (Warp GPU, Phase 3 physics) ─────────────────────
    def synthesize_gpu(
        self,
        hit_dist_wp: wp.array,    # [N_rays] float — range per hit
        hit_amp_wp:  wp.array,    # [N_rays] float — Lambertian amplitude
        hit_vel_wp:  wp.array,    # [N_rays] float — radial velocity [m/s]
        ray_dirs_wp: wp.array,    # [N_rays] vec3  — ray unit directions
    ) -> torch.Tensor:
        """
        Returns torch.complex64 tensor [N_rx, N_chirps, N_samples] on GPU.
        Includes Doppler phase (hit_vel) and DOA element phase (ray_dirs).
        Zero CPU involvement.
        """
        p = self.p

        wp.launch(
            if_synthesis_kernel,
            dim=(p.n_virtual_rx, p.n_chirps, p.n_samples),
            inputs=[
                hit_dist_wp, hit_amp_wp, hit_vel_wp, ray_dirs_wp,
                p.n_rays_az * p.n_rays_el,
                self.slope, self.fs, self.tc_total, self.lam, self.d_elem,
                p.n_chirps, p.n_samples,
                self.adc_wp,
            ],
        )

        # Convert warp vec2f -> torch complex64
        # adc_wp is [N_rx, N_chirps, N_samples] of vec2f (= float32 pairs)
        # Interpret raw buffer as float32 then view as complex64
        adc_raw = wp.to_torch(self.adc_wp)           # [N_rx, N_chirps, N_samples, 2]
        adc_c64 = torch.view_as_complex(
            adc_raw.reshape(p.n_virtual_rx, p.n_chirps, p.n_samples, 2).contiguous()
        )                                              # [N_rx, N_chirps, N_samples]

        # Add thermal noise (GPU)
        k_B      = 1.38e-23
        nf_lin   = 10 ** (p.noise_figure_db / 10.0)
        pnoise   = k_B * p.temperature_k * p.sample_rate * nf_lin
        std      = float(np.sqrt(pnoise / 2.0))
        noise    = torch.randn_like(adc_c64.real) + 1j * torch.randn_like(adc_c64.real)
        noise    = noise * std

        return adc_c64 + noise.to(torch.complex64)

    # ── Step 2a: Per-element RD cube (needed for MUSIC DOA) ──────────────────
    def _rd_cube_gpu(self, adc: torch.Tensor) -> torch.Tensor:
        """
        Range-Doppler FFT without non-coherent integration.
        Preserves per-element phase information required for MUSIC DOA.

        adc : complex64 [N_rx, N_chirps, N_samples]
        Returns: complex64 [N_rx, N_dop, N_rng]
        """
        p = self.p
        adc_w       = adc * self.win_range.unsqueeze(0).unsqueeze(0)
        range_fft   = torch.fft.fft(adc_w, n=p.n_samples, dim=2)
        range_fft   = range_fft[:, :, :p.n_samples // 2]      # positive freqs only
        range_fft_w = range_fft * self.win_doppler.unsqueeze(0).unsqueeze(2)
        rd_cube     = torch.fft.fft(range_fft_w, n=p.n_chirps, dim=1)
        rd_cube     = torch.fft.fftshift(rd_cube, dim=1)       # center zero-velocity
        return rd_cube   # complex64 [N_rx, N_dop, N_rng]

    # ── Step 2b: Range-Doppler power map (non-coherent integration) ───────────
    def range_doppler_fft_gpu(self, adc: torch.Tensor) -> torch.Tensor:
        """
        adc: complex64 [N_rx, N_chirps, N_samples]
        Returns: float32 [N_dop, N_rng]  (non-coherent power sum across RX)
        """
        rd_cube  = self._rd_cube_gpu(adc)
        rd_power = torch.sum(torch.abs(rd_cube) ** 2, dim=0)   # [N_dop, N_rng]
        return rd_power

    # ── Step 3: Full frame (ray cast -> RD map -> MUSIC DOA) ─────────────────
    def process_gpu(
        self,
        hit_dist_wp: wp.array,
        hit_amp_wp:  wp.array,
        hit_vel_wp:  wp.array,    # [N_rays] radial velocity (Phase 3)
        ray_dirs_wp: wp.array,    # [N_rays] ray directions  (Phase 3)
    ) -> dict:
        """
        Full GPU pipeline (Phase 6: +MUSIC DOA).
        Returns dict: rd_map, detections, doa_azimuths, range_bins, vel_bins.
        """
        # IF synthesis (Warp + torch, GPU)
        adc = self.synthesize_gpu(hit_dist_wp, hit_amp_wp, hit_vel_wp, ray_dirs_wp)

        # Per-element complex RD cube — shared by CFAR and MUSIC
        rd_cube  = self._rd_cube_gpu(adc)                          # [N_rx, N_dop, N_rng]
        rd_power = torch.sum(torch.abs(rd_cube) ** 2, dim=0)       # [N_dop, N_rng] float32

        # GPU CA-CFAR
        detections, det_idx = self._cfar_gpu(rd_power)

        # MUSIC DOA — one azimuth estimate per CFAR detection
        az_est, _ = self.music_doa_gpu(rd_cube, det_idx)
        doa_deg   = az_est.cpu().tolist() if len(az_est) > 0 else []

        # RD map to numpy (visualization only — one transfer per frame)
        rd_power_np = rd_power.cpu().numpy()
        rd_map_db   = (10.0 * np.log10(rd_power_np + 1e-30)).astype(np.float32)

        return {
            "rd_map":        rd_map_db,
            "range_bins":    self.range_bins[:self.p.n_samples // 2],
            "vel_bins":      self.vel_bins,
            "detections":    detections,
            "doa_azimuths":  doa_deg,   # [N_det] degrees, parallel to detections
        }

    # ── CFAR (GPU — torch conv1d along range axis) ────────────────────────────
    def _cfar_gpu(
        self, rd_power: torch.Tensor
    ) -> tuple:
        """
        CA-CFAR using F.conv1d — runs entirely on CUDA.

        Sliding noise estimate along range axis with pre-built averaging kernel:
          kernel = [1/(2T)]*T  [0]*(2G+1)  [1/(2T)]*T
        where T=train, G=guard.  CUT is at the kernel center.

        rd_power : float32 [N_dop, N_rng]  GPU tensor
        Returns  : (detections, det_idx)
          detections : list of (range_m, vel_mps, power_db)
          det_idx    : int64 GPU tensor [N_det, 2] — (dop_bin, rng_bin) for MUSIC DOA
        """
        n_dop, n_rng = rd_power.shape
        margin = self.cfar_guard + self.cfar_train

        noise_est = F.conv1d(
            rd_power.unsqueeze(1),
            self.cfar_kernel_gpu,
            padding=margin,
        ).squeeze(1)

        det_mask = rd_power > self.cfar_alpha * noise_est
        det_mask[:, :margin]         = False
        det_mask[:, n_rng - margin:] = False

        det_idx = torch.nonzero(det_mask, as_tuple=False)   # [N_det, 2] GPU
        if len(det_idx) == 0:
            return [], det_idx

        d_arr  = det_idx[:, 0].cpu().numpy()
        r_arr  = det_idx[:, 1].cpu().numpy()
        pwr_np = rd_power.cpu().numpy()

        detections = [
            (
                float(self.range_bins[int(r)]),
                float(self.vel_bins[int(d)]),
                float(10.0 * np.log10(pwr_np[int(d), int(r)] + 1e-30)),
            )
            for d, r in zip(d_arr, r_arr)
        ]
        return detections, det_idx

    # ── MUSIC DOA (Phase 6) ────────────────────────────────────────────────────
    def music_doa_gpu(
        self,
        rd_cube: torch.Tensor,    # [N_rx, N_dop, N_rng] complex64
        det_idx: torch.Tensor,    # [N_det, 2] int64  (dop_bin, rng_bin)
    ) -> tuple:
        """
        Batched MUSIC azimuth estimation for all CFAR detections.

        Algorithm (single-snapshot, ULA N_rx elements, d = lambda/2):
          1. For each detection, extract steering vector x = rd_cube[:, dop, rng]
          2. Form covariance R = x x^H  [N_rx, N_rx]
          3. Eigendecompose: V = eigh(R)  — ascending eigenvalue order
          4. Noise subspace V_N = V[:, :-1]  (N_rx-1 eigenvectors)
          5. MUSIC spectrum: P(theta) = 1 / ||V_N^H a(theta)||^2
          6. Peak of P -> estimated azimuth

        Returns:
          az_est   : float32 [N_det] — estimated azimuths in degrees
          spectrum : float32 [N_det, K] — full MUSIC pseudo-spectrum (for plotting)
        """
        if len(det_idx) == 0:
            empty = torch.empty(0, device=self.device)
            return empty, empty.unsqueeze(0)

        # Extract steering vectors for all detections at once: [N_det, N_rx]
        dop_bins = det_idx[:, 0]
        rng_bins = det_idx[:, 1]
        X = rd_cube[:, dop_bins, rng_bins].T.contiguous()  # [N_det, N_rx]

        # Batch outer product -> covariance matrices [N_det, N_rx, N_rx]
        R = X.unsqueeze(2) * X.conj().unsqueeze(1)

        # Batched eigendecomposition (eigh returns ascending order, real eigenvalues)
        _, V = torch.linalg.eigh(R)   # V: [N_det, N_rx, N_rx]

        # Noise subspace: N_rx-1 eigenvectors for smallest eigenvalues
        V_N = V[:, :, :-1]           # [N_det, N_rx, N_rx-1]

        # MUSIC pseudo-spectrum:
        #   proj[det, k] = V_N[det]^H @ a(theta_k)  -> [N_det, N_rx-1, K]
        #   P[det, k]    = 1 / ||proj[det, :, k]||^2 -> [N_det, K]
        proj     = V_N.conj().mT @ self.A_music.unsqueeze(0)  # [N_det, N_rx-1, K]
        spectrum = 1.0 / (proj.abs() ** 2).sum(dim=1).clamp(min=1e-10)  # [N_det, K]

        # Peak -> azimuth estimate
        peak_idx = spectrum.argmax(dim=1)            # [N_det]
        az_est   = self.theta_grid[peak_idx]         # [N_det] degrees

        return az_est, spectrum

    # ── CFAR (CPU — kept for benchmark comparison) ────────────────────────────
    def _cfar_cpu(self, rd_power: np.ndarray) -> list:
        guard = self.cfar_guard
        train = self.cfar_train
        alpha = train * (self.cfar_pfa ** (-1.0 / train) - 1.0)
        n_dop, n_rng = rd_power.shape
        detections = []

        for d in range(n_dop):
            row = rd_power[d]
            for r in range(guard + train, n_rng - guard - train):
                left  = row[r - guard - train : r - guard]
                right = row[r + guard + 1    : r + guard + 1 + train]
                noise = (left.sum() + right.sum()) / (2 * train)
                if row[r] > alpha * noise:
                    detections.append((
                        float(self.range_bins[r]),
                        float(self.vel_bins[d]),
                        float(10.0 * np.log10(row[r] + 1e-30)),
                    ))
        return detections
