"""
IF Signal Synthesis
====================
Ray casting 결과 (range, amplitude) → FMCW IF signal 생성

FMCW IF Signal 공식:
  IF beat frequency: f_beat = S * 2R/c   (S=slope, R=range)
  IF signal:         x(t) = A * exp(j * 2π * f_beat * t)

  Doppler shift:     f_doppler = 2 * v_r / lambda  (v_r = radial velocity)
  Full IF signal over chirps:
    x[n_sample, n_chirp] = A * exp(j * 2π * (f_beat*t_s + f_doppler*t_chirp))

Range FFT  → range bins   (N_samples point FFT per chirp)
Doppler FFT → velocity bins (N_chirps point FFT across chirps per range bin)

현재 구현:
  - 단순 radial velocity = 0 (정지 타겟)
  - Ray 당 1개의 hit point에서 IF sample 생성
  - N_rays × N_samples 크기의 ADC 데이터 큐브 생성
"""
import numpy as np
from .radar_params import FMCWRadarParams


class IFSignalSynthesizer:
    def __init__(self, params: FMCWRadarParams):
        self.params = params
        p = params
        c = 3e8

        # Time axis per chirp [N_samples]
        self.t_samples = np.arange(p.n_samples, dtype=np.float32) / p.sample_rate

        # Chirp time axis (for Doppler) [N_chirps]
        Tc_total = p.chirp_duration + p.idle_time
        self.t_chirps = np.arange(p.n_chirps, dtype=np.float32) * Tc_total

        # Noise power (thermal noise floor)
        k_B = 1.38e-23
        noise_power = k_B * p.temperature_k * p.sample_rate
        noise_power_linear = noise_power * (10 ** (p.noise_figure_db / 10.0))
        self.noise_std = np.sqrt(noise_power_linear / 2.0)  # complex noise std

    def synthesize(
        self,
        hit_dist: np.ndarray,  # [N_rays] range to hit, -1 = no hit
        hit_amp: np.ndarray,   # [N_rays] reflected amplitude [0,1]
        radial_vel: np.ndarray = None,  # [N_rays] radial velocity [m/s], optional
    ) -> np.ndarray:
        """
        Returns ADC data cube: complex64 [N_virtual_rx, N_chirps, N_samples]
        (simplified: all virtual RX channels get same signal with phase offset)
        """
        p = self.params
        c = 3e8

        # [N_virtual_rx, N_chirps, N_samples]
        adc_cube = np.zeros(
            (p.n_virtual_rx, p.n_chirps, p.n_samples), dtype=np.complex64
        )

        if radial_vel is None:
            radial_vel = np.zeros_like(hit_dist)

        # Valid hits only
        valid = hit_dist > 0

        if not np.any(valid):
            adc_cube += self._add_noise(adc_cube.shape)
            return adc_cube

        ranges = hit_dist[valid]    # [N_hits]
        amps   = hit_amp[valid]     # [N_hits]
        vels   = radial_vel[valid]  # [N_hits]

        # Beat frequency per hit: f_b = S * 2R/c
        f_beat = p.slope * 2.0 * ranges / c   # [N_hits]

        # Doppler frequency: f_d = 2*v/lambda
        f_doppler = 2.0 * vels / p.lambda_c   # [N_hits]

        # Path loss: A_rx ∝ amp / R^4  (simplified radar range equation)
        # Normalized so max_range gives ~0 dB
        path_loss = amps / (ranges ** 2 + 1e-6)
        path_loss /= (p.max_range ** (-2))     # normalize

        # Build IF signal
        # x[chirp, sample] = sum over hits of: A * exp(j2π*(f_b*t_s + f_d*t_chirp))
        # Shape broadcasting: [N_hits, N_samples] + [N_hits, N_chirps]
        phase_range = np.outer(f_beat,    self.t_samples)   # [N_hits, N_samples]
        phase_doppler = np.outer(f_doppler, self.t_chirps)  # [N_hits, N_chirps]

        for h in range(len(ranges)):
            # IF signal for this hit
            # [N_chirps, N_samples]
            if_signal = path_loss[h] * np.exp(
                1j * 2 * np.pi * (
                    phase_range[h][np.newaxis, :] +       # [1, N_samples]
                    phase_doppler[h][:, np.newaxis]        # [N_chirps, 1]
                )
            ).astype(np.complex64)

            # Add to all virtual RX channels (with inter-element phase shift for DOA)
            for rx in range(p.n_virtual_rx):
                # Half-lambda spacing → phase shift per element
                az_angle = 0.0  # TODO: compute per-ray azimuth angle
                element_phase = np.exp(1j * np.pi * rx * np.sin(az_angle))
                adc_cube[rx] += (if_signal * element_phase).astype(np.complex64)

        # Add thermal noise
        adc_cube += self._add_noise(adc_cube.shape)
        return adc_cube

    def _add_noise(self, shape):
        return (
            self.noise_std * np.random.randn(*shape) +
            1j * self.noise_std * np.random.randn(*shape)
        ).astype(np.complex64)
