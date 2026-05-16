"""
FMCW Signal Processor
======================
ADC cube → Range-Doppler Map

Pipeline:
  ADC[N_virt_rx, N_chirps, N_samples]
  → Range FFT:   FFT along N_samples axis → [N_virt_rx, N_chirps, N_range_bins]
  → Doppler FFT: FFT along N_chirps axis  → [N_virt_rx, N_doppler_bins, N_range_bins]
  → Non-coherent integration: sum |X|² across RX channels
  → CFAR: detect peaks (Cell-Averaging CFAR)

numpy.fft 사용 (cuFFT 연동은 다음 단계 — cupy.fft로 GPU 이전)
"""
import numpy as np
from .radar_params import FMCWRadarParams


class SignalProcessor:
    def __init__(self, params: FMCWRadarParams):
        self.params = params

        # Range axis [m]
        c = 3e8
        self.range_bins = (
            np.arange(params.n_samples) * c * params.sample_rate
            / (2.0 * params.slope * params.n_samples)
        )

        # Velocity axis [m/s]
        Tc_total = params.chirp_duration + params.idle_time
        self.vel_bins = np.fft.fftfreq(params.n_chirps, d=Tc_total) * params.lambda_c / 2.0

        # Window functions (reduce sidelobes)
        self.range_window   = np.hanning(params.n_samples).astype(np.float32)
        self.doppler_window = np.hanning(params.n_chirps).astype(np.float32)

    def process(self, adc_cube: np.ndarray) -> dict:
        """
        adc_cube: complex64 [N_virtual_rx, N_chirps, N_samples]
        Returns dict with:
          'rd_map':      float32 [N_doppler_bins, N_range_bins]  (power, log scale)
          'range_bins':  float32 [N_range_bins]   [m]
          'vel_bins':    float32 [N_doppler_bins] [m/s]
          'detections':  list of (range_m, vel_mps, power_db)
        """
        p = self.params

        # ── Range FFT ────────────────────────────────────────────────────────
        # Apply window along sample axis
        windowed = adc_cube * self.range_window[np.newaxis, np.newaxis, :]
        range_fft = np.fft.fft(windowed, n=p.n_samples, axis=2)
        # Keep positive frequencies only (real signal → N/2 bins useful)
        range_fft = range_fft[:, :, :p.n_samples // 2]

        # ── Doppler FFT ───────────────────────────────────────────────────────
        range_fft_w = range_fft * self.doppler_window[np.newaxis, :, np.newaxis]
        rd_cube = np.fft.fft(range_fft_w, n=p.n_chirps, axis=1)  # [Nrx, Ndop, Nrng]
        rd_cube = np.fft.fftshift(rd_cube, axes=1)                # center zero-velocity

        # ── Non-coherent integration across RX channels ───────────────────────
        rd_power = np.sum(np.abs(rd_cube) ** 2, axis=0)           # [Ndop, Nrng]
        rd_map_db = 10.0 * np.log10(rd_power + 1e-30)

        # ── CA-CFAR detection ─────────────────────────────────────────────────
        detections = self._cfar_2d(rd_power)

        return {
            "rd_map":      rd_map_db.astype(np.float32),
            "range_bins":  self.range_bins[:p.n_samples // 2].astype(np.float32),
            "vel_bins":    np.fft.fftshift(self.vel_bins).astype(np.float32),
            "detections":  detections,
        }

    def _cfar_2d(self, rd_power: np.ndarray, guard=2, train=8, pfa=1e-4) -> list:
        """
        Simple 1D CA-CFAR along range axis per Doppler bin.
        Returns list of (range_m, vel_mps, power_db).
        """
        n_dop, n_rng = rd_power.shape
        detections = []

        # Threshold factor: alpha = n_train * (pfa^(-1/n_train) - 1) for CA-CFAR
        alpha = train * (pfa ** (-1.0 / train) - 1.0)

        for d in range(n_dop):
            row = rd_power[d]
            for r in range(guard + train, n_rng - guard - train):
                # Training cells (exclude guard cells)
                left  = row[r - guard - train : r - guard]
                right = row[r + guard + 1    : r + guard + 1 + train]
                noise_est = (np.sum(left) + np.sum(right)) / (2 * train)
                threshold = alpha * noise_est

                if row[r] > threshold:
                    r_m   = self.range_bins[r]
                    v_mps = np.fft.fftshift(self.vel_bins)[d]
                    pdb   = 10.0 * np.log10(row[r] + 1e-30)
                    detections.append((float(r_m), float(v_mps), float(pdb)))

        return detections
