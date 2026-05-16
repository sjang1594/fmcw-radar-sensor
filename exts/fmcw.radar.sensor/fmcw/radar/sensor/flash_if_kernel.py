"""
Flash-IF Synthesis Kernel  (Phase 6)
=====================================
Tiled GPU IF synthesis inspired by Flash Attention's IO-aware computation.

Flash Attention analogy
-----------------------
Flash Attention avoids materializing the full N_query × N_key attention matrix
by tiling the key-value sequence and accumulating the output with an online
algorithm — reducing HBM reads from O(N²) to O(N).

The IF synthesis kernel has the identical memory bottleneck:

  Naive kernel  : N_rx × N_chirps × N_samples threads
                  each reads ALL N_hits from HBM
                  → N_rx × N_chirps × N_samples × N_hits reads

  Flash-IF      : N_rx × N_chirps Triton programs (one per output row)
                  each loads hits in tiles of BLOCK_HITS → keeps in registers
                  then accumulates over ALL N_samples simultaneously
                  → N_rx × N_chirps × N_hits reads  (N_samples× reduction)

  With N_samples = 256 → 256× fewer HBM reads of the hit array.

Mapping to Flash Attention terms
---------------------------------
  Queries   ≡ (rx, chirp)   — each "head + sequence position" needs an output row
  Key/Values ≡ hits          — the sequence we attend over
  Output    ≡ ADC samples    — complex IF signal for that (rx, chirp) pair

  Flash Attention tiles K/V to keep them in SRAM.
  Flash-IF   tiles hits  to keep them in registers / L1.

Kernel parameters
-----------------
  BLOCK_HITS    : hits per tile  (power-of-2, fits hit data in registers)
  BLOCK_SAMPLES : samples per program (= n_samples, covers full output row)

  Grid: (n_virtual_rx, n_chirps)  — one Triton program per ADC row

Key simplification (no atan2 needed)
-------------------------------------
  ray_dir = [cos(az), sin(az), 0]  → ray_dir_y = sin(az)
  phi_rx  = pi * rx * sin(az)      → phi_rx = pi * rx * ray_dir_y

Run via flash_benchmark.py:
  isaac-sim-standalone-5.1.0\\python.bat standalone\\flash_benchmark.py
"""

import numpy as np
import torch

from .radar_params import FMCWRadarParams

# ── Triton import (graceful fallback) ─────────────────────────────────────────

try:
    import triton
    import triton.language as tl
    _TRITON_OK = True
except ImportError:
    _TRITON_OK = False
    print("[FlashIF] triton not available — Flash-IF disabled (Warp fallback active).")


# ── Triton kernel ─────────────────────────────────────────────────────────────

if _TRITON_OK:
    @triton.jit
    def _flash_if_kernel(
        # Hit arrays [N_rays] — the "key-value sequence"
        hit_dist_ptr,           # float32 [N_rays]  range per hit (-1 = miss)
        hit_amp_ptr,            # float32 [N_rays]  Lambertian amplitude
        hit_vel_ptr,            # float32 [N_rays]  radial velocity [m/s]
        ray_dy_ptr,             # float32 [N_rays]  ray dir Y = sin(azimuth)

        # Output [N_rx × N_chirps × N_samples], separate real/imag float32
        out_real_ptr,
        out_imag_ptr,

        # FMCW scalars
        slope    : tl.constexpr,   # S = B/Tc  [Hz/s]
        fs       : tl.constexpr,   # ADC sample rate  [Hz]
        tc_total : tl.constexpr,   # chirp period (chirp + idle)  [s]
        lam      : tl.constexpr,   # wavelength  [m]

        # Layout
        n_rays   ,               # runtime int
        n_chirps ,               # runtime int
        n_samples,               # runtime int

        # Tile sizes (compile-time)
        BLOCK_HITS    : tl.constexpr,
        BLOCK_SAMPLES : tl.constexpr,
    ):
        """
        One Triton program per (rx, chirp) pair.
        Iterates over hit tiles (Flash Attention style),
        accumulating the complex IF signal for all N_samples at once.
        """
        rx    = tl.program_id(0)   # virtual RX element index
        chirp = tl.program_id(1)   # chirp index

        t_m  = chirp.to(tl.float32) * tc_total   # chirp start time [s]
        pi2  = 2.0 * 3.14159265358979323846

        # Sample time vector: t_s[n] = n / fs  — covers all BLOCK_SAMPLES samples
        samp_offs = tl.arange(0, BLOCK_SAMPLES)   # [BS]
        t_s       = samp_offs.to(tl.float32) / fs  # [BS]

        # ── Running accumulators for the full output row ───────────────────────
        # Equivalent to the online-accumulation in Flash Attention,
        # but without softmax normalisation (we're doing a linear sum).
        acc_r = tl.zeros([BLOCK_SAMPLES], dtype=tl.float32)
        acc_i = tl.zeros([BLOCK_SAMPLES], dtype=tl.float32)

        # ── Tile over hits (Flash-style: load once, reuse across all samples) ──
        for hit_start in range(0, n_rays, BLOCK_HITS):
            h_offs = hit_start + tl.arange(0, BLOCK_HITS)   # [BH]
            mask_h = h_offs < n_rays

            # Load hit tile from HBM → registers  (the K/V tile load in Flash Attn)
            dist = tl.load(hit_dist_ptr + h_offs, mask=mask_h, other=-1.0)
            amp  = tl.load(hit_amp_ptr  + h_offs, mask=mask_h, other=0.0)
            vel  = tl.load(hit_vel_ptr  + h_offs, mask=mask_h, other=0.0)
            dy   = tl.load(ray_dy_ptr   + h_offs, mask=mask_h, other=0.0)
            # dy = sin(azimuth), because ray_dir = [cos(az), sin(az), 0]

            # ── Per-hit scalars [BH] ───────────────────────────────────────────
            valid     = (dist >= 0.0) & mask_h
            path_loss = tl.where(valid, amp / (dist * dist + 1e-6), 0.0)
            f_beat    = slope * 2.0 * dist / 3e8          # beat frequency
            f_dop     = 2.0 * vel / lam                   # Doppler frequency
            phi       = 3.14159265358979 * rx * dy        # ULA element phase
            # phi = 2*pi * rx * (lam/2) * sin(az) / lam = pi * rx * sin(az)

            # ── Outer product: phase[h, n] — [BH, BS] ─────────────────────────
            # This is the "attention score" computation, but linear (no softmax).
            # Each hit contributes a complex exponential to every sample.
            phase = (pi2 * (
                f_beat[:, None] * t_s[None, :]    # range phase  [BH, BS]
                + f_dop[:, None] * t_m            # Doppler phase [BH, 1] broadcast
            ) + phi[:, None])                     # element phase [BH, 1] broadcast

            # ── Weighted accumulation across hits → output row ────────────────
            pl = path_loss[:, None]               # [BH, 1]
            acc_r += tl.sum(pl * tl.cos(phase), axis=0)   # [BS]
            acc_i += tl.sum(pl * tl.sin(phase), axis=0)   # [BS]

        # ── Write completed output row to HBM ─────────────────────────────────
        base     = (rx * n_chirps + chirp) * n_samples
        out_offs = base + samp_offs
        mask_s   = samp_offs < n_samples
        tl.store(out_real_ptr + out_offs, acc_r, mask=mask_s)
        tl.store(out_imag_ptr + out_offs, acc_i, mask=mask_s)


# ── Wrapper class ─────────────────────────────────────────────────────────────

class FlashIFKernel:
    """
    Flash-IF synthesis: wraps the Triton tiled kernel.

    Interface mirrors GpuSignalProcessor.synthesize_gpu():
      adc = flash_if.synthesize(hit_dist_wp, hit_amp_wp, hit_vel_wp, ray_dirs_wp)
      # adc: torch.complex64 [N_rx, N_chirps, N_samples]

    Falls back to a clear error if Triton is unavailable.
    """

    BLOCK_HITS    = 16    # hit tile size (power-of-2)
    # BLOCK_SAMPLES is set dynamically to params.n_samples at construction

    def __init__(self, params: FMCWRadarParams):
        if not _TRITON_OK:
            raise RuntimeError(
                "FlashIFKernel requires Triton. "
                "Install via: pip install triton"
            )
        self.p        = params
        self.device   = "cuda:0"
        self.n_rx     = params.n_virtual_rx
        self.n_chirps = params.n_chirps
        self.n_samp   = params.n_samples
        self.n_rays   = params.n_rays_az * params.n_rays_el

        # Pre-allocate output buffers (reused every frame, zero-copy)
        total = self.n_rx * self.n_chirps * self.n_samp
        self._out_real = torch.empty(total, dtype=torch.float32, device=self.device)
        self._out_imag = torch.empty(total, dtype=torch.float32, device=self.device)

        # Thermal noise parameters (same as GpuSignalProcessor)
        import warp as wp
        k_B    = 1.38e-23
        nf_lin = 10 ** (params.noise_figure_db / 10.0)
        pnoise = k_B * params.temperature_k * params.sample_rate * nf_lin
        self._noise_std = float(np.sqrt(pnoise / 2.0))

        print(f"[FlashIFKernel] Initialized  "
              f"BLOCK_HITS={self.BLOCK_HITS}  BLOCK_SAMPLES={self.n_samp}  "
              f"grid=({self.n_rx}, {self.n_chirps})")

    # ── Synthesis ──────────────────────────────────────────────────────────────

    def synthesize(
        self,
        hit_dist_wp,   # wp.array [N_rays] float — range (-1 = miss)
        hit_amp_wp,    # wp.array [N_rays] float — amplitude
        hit_vel_wp,    # wp.array [N_rays] float — radial velocity [m/s]
        ray_dirs_wp,   # wp.array [N_rays] vec3  — unit ray directions
    ) -> torch.Tensor:
        """
        Returns torch.complex64 [N_rx, N_chirps, N_samples] on GPU.
        Tiled over hits (Flash-IF) — N_samples× fewer HBM reads of hit data
        vs the naive Warp kernel.
        """
        import warp as wp

        p = self.p

        # Convert Warp arrays to flat torch tensors
        dist_t = wp.to_torch(hit_dist_wp)                   # [N_rays] float32
        amp_t  = wp.to_torch(hit_amp_wp)
        vel_t  = wp.to_torch(hit_vel_wp)
        # ray_dirs is [N_rays] vec3 — stored as [N_rays, 3] float32
        dirs_t = wp.to_torch(ray_dirs_wp).view(self.n_rays, 3)
        dy_t   = dirs_t[:, 1].contiguous()  # sin(azimuth) = Y-component

        # Zero-fill output buffers
        self._out_real.zero_()
        self._out_imag.zero_()

        # Launch Triton kernel
        grid = (self.n_rx, self.n_chirps)
        _flash_if_kernel[grid](
            dist_t, amp_t, vel_t, dy_t,
            self._out_real, self._out_imag,
            # FMCW scalars (constexpr — baked into compiled PTX)
            float(p.slope),
            float(p.sample_rate),
            float(p.chirp_duration + p.idle_time),
            float(p.lambda_c),
            # Layout
            self.n_rays, self.n_chirps, self.n_samp,
            # Tile sizes
            self.BLOCK_HITS,
            self.n_samp,   # BLOCK_SAMPLES = n_samples (exact fit, no masking)
        )

        # Combine real + imag → complex64 [N_rx, N_chirps, N_samples]
        shape = (self.n_rx, self.n_chirps, self.n_samp)
        adc   = (self._out_real.view(shape)
                 + 1j * self._out_imag.view(shape)).to(torch.complex64)

        # Thermal noise
        noise = (torch.randn_like(adc.real)
                 + 1j * torch.randn_like(adc.real)) * self._noise_std
        return adc + noise.to(torch.complex64)

    # ── Bandwidth helpers ──────────────────────────────────────────────────────

    def hbm_bytes_naive(self) -> int:
        """
        Theoretical HBM bytes read by the naive (Warp) kernel for hit data.
        Every thread reads all N_rays hits:
          N_rx × N_chirps × N_samples threads × N_rays × 5 floats × 4 bytes
        """
        n_threads = self.n_rx * self.n_chirps * self.n_samp
        return n_threads * self.n_rays * 5 * 4   # dist, amp, vel, dx, dy

    def hbm_bytes_flash(self) -> int:
        """
        Theoretical HBM bytes read by Flash-IF for hit data.
        Each (rx, chirp) program reads N_rays hits once:
          N_rx × N_chirps × N_rays × 4 floats × 4 bytes  (dist,amp,vel,dy — dx unused)
        """
        n_programs = self.n_rx * self.n_chirps
        return n_programs * self.n_rays * 4 * 4   # dist, amp, vel, dy
