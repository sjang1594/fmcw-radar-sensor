"""
Radiance Processor -- LWIR & VIS
=================================
GPU (Warp) + CPU processing pipeline:

LWIR:
  face_id -> prim_id -> (T, eps) -> Planck LUT -> Beer-Lambert -> NETD noise -> inferno RGBA

VIS:
  face_id -> prim_id -> albedo -> Lambertian shading -> sensor noise -> gray uint8

Planck LUT is computed on CPU and uploaded to GPU once at init.
Colormap (inferno 256-entry) is precomputed on CPU.

Physics notes:
  LWIR: Beer-Lambert tau = exp(-beta * dist) for atmospheric attenuation.
  VIS:  Pinhole camera images extended Lambertian surfaces -- no 1/r^2 falloff.
        (Distance falloff cancels: smaller solid angle * larger apparent area = constant.)
        Irradiance per pixel: I = albedo * (ambient + sun * NdotL), clamped to [0,1].
"""

import numpy as np

try:
    import warp as wp
    _WARP_OK = True
except ImportError:
    _WARP_OK = False


# ── Physical constants ────────────────────────────────────────────────────────

_H  = 6.62607015e-34   # Planck constant [J s]
_C  = 2.99792458e8     # speed of light [m/s]
_KB = 1.380649e-23     # Boltzmann constant [J/K]


def _planck_band_integral(T_K: float, lam_lo_um: float, lam_hi_um: float,
                          n_pts: int = 200) -> float:
    """
    Integrate Planck spectral radiance L_bb(lam, T) over [lam_lo, lam_hi].
    Uses trapezoidal rule with n_pts wavelength samples.
    Returns band-integrated radiance [W/(m^2 sr)].
    """
    lam = np.linspace(lam_lo_um * 1e-6, lam_hi_um * 1e-6, n_pts)
    num = 2.0 * _H * _C**2 / lam**5
    den = np.exp(_H * _C / (lam * _KB * T_K)) - 1.0
    L   = num / den
    return float(np.trapz(L, lam))


def _build_planck_lut(t_min: float, t_max: float, n: int,
                      lam_lo_um: float, lam_hi_um: float) -> tuple:
    """
    Build T and L arrays for the Planck LUT.
    Returns (T_arr [n], L_arr [n]) as float32.
    """
    T_arr = np.linspace(t_min, t_max, n, dtype=np.float32)
    L_arr = np.array(
        [_planck_band_integral(float(T), lam_lo_um, lam_hi_um) for T in T_arr],
        dtype=np.float32,
    )
    return T_arr, L_arr


def _inferno_rgba(n: int = 256) -> np.ndarray:
    """
    Approximate inferno colormap, n entries -> [n, 4] uint8 RGBA.
    Uses piecewise linear approximation of the matplotlib inferno palette.
    """
    t = np.linspace(0.0, 1.0, n)
    stops = np.array([
        [0.00, 0.001462, 0.000466, 0.013866],
        [0.25, 0.341500, 0.062325, 0.429425],
        [0.50, 0.735683, 0.215906, 0.330245],
        [0.75, 0.978422, 0.557937, 0.034931],
        [1.00, 0.988362, 0.998364, 0.644924],
    ], dtype=np.float32)
    r = np.interp(t, stops[:, 0], stops[:, 1])
    g = np.interp(t, stops[:, 0], stops[:, 2])
    b = np.interp(t, stops[:, 0], stops[:, 3])
    a = np.ones(n, dtype=np.float32)
    rgba = (np.stack([r, g, b, a], axis=-1) * 255).astype(np.uint8)
    return rgba


# ── Warp kernels ──────────────────────────────────────────────────────────────

if _WARP_OK:

    @wp.kernel
    def lwir_radiance_kernel(
        hit_dist:  wp.array(dtype=float),   # [N] hit distance [m]; -1 = miss
        hit_face:  wp.array(dtype=int),     # [N] BVH face index; -1 = miss
        face2prim: wp.array(dtype=int),     # [F] face -> prim index
        T_lut:     wp.array(dtype=float),   # [L] temperature LUT [K]
        L_lut:     wp.array(dtype=float),   # [L] Planck radiance LUT [W/(m^2 sr)]
        prim_T:    wp.array(dtype=float),   # [P] prim temperatures [K]
        prim_eps:  wp.array(dtype=float),   # [P] prim emissivities [0,1]
        L_env:     float,                   # ambient radiance [W/(m^2 sr)]
        beta:      float,                   # Beer-Lambert extinction [1/m]
        n_rays:    int,
        L_out:     wp.array(dtype=float),   # [N] output measured radiance
    ):
        """
        Per-pixel LWIR radiance via Planck LUT + Beer-Lambert attenuation.

        Physics:
          L_bb      = Planck LUT interpolation at prim temperature T
          L_surface = eps * L_bb + (1 - eps) * L_env   (emitted + reflected)
          tau       = exp(-beta * dist)                 (Beer-Lambert)
          L_meas    = L_surface * tau + L_env * (1 - tau)  (atmospheric mixing)
          miss ray  -> L_env * 0.8  (sky is slightly colder than ground average)
        """
        tid = wp.tid()
        if tid >= n_rays:
            return

        face = hit_face[tid]
        dist = hit_dist[tid]

        # ── Miss ray: sky radiance ────────────────────────────────────────
        if face < 0:
            L_out[tid] = L_env * float(0.8)
            return

        # ── Face bounds guard ─────────────────────────────────────────────
        if face >= face2prim.shape[0]:
            L_out[tid] = L_env * float(0.8)
            return

        prim_id = face2prim[face]
        T   = prim_T[prim_id]
        eps = prim_eps[prim_id]
        n   = T_lut.shape[0]

        # ── Planck LUT: binary search + linear interpolation ──────────────
        lo = int(0)
        hi = n - 1
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if T_lut[mid] <= T:
                lo = mid
            else:
                hi = mid

        # FIX: direct assignment -- no dummy initialisation needed
        frac = (T - T_lut[lo]) / (T_lut[hi] - T_lut[lo] + float(1e-12))
        L_bb = L_lut[lo] + frac * (L_lut[hi] - L_lut[lo])

        # ── Emissivity + reflected ambient ────────────────────────────────
        L_surface = eps * L_bb + (float(1.0) - eps) * L_env

        # ── Beer-Lambert atmospheric attenuation ──────────────────────────
        tau    = wp.exp(-beta * dist)
        L_meas = L_surface * tau + L_env * (float(1.0) - tau)

        L_out[tid] = L_meas


    @wp.kernel
    def vis_shading_kernel(
        hit_dist:    wp.array(dtype=float),    # [N]
        hit_face:    wp.array(dtype=int),      # [N]
        hit_normal:  wp.array(dtype=wp.vec3),  # [N]
        face2prim:   wp.array(dtype=int),      # [F]
        prim_albedo: wp.array(dtype=float),    # [P]
        sun_dir:     wp.vec3,                  # unit vector, world space
        sun_intens:  float,                    # direct sun fraction [0,1]
        ambient:     float,                    # ambient fraction [0,1]
        beta_vis:    float,                    # Beer-Lambert extinction [1/m]
        sky_irr:     float,                    # sky normalised irradiance [0,1]
        n_rays:      int,
        I_out:       wp.array(dtype=float),    # [N] output normalised irradiance [0,1]
    ):
        """
        Per-pixel VIS Lambertian shading + Beer-Lambert atmospheric attenuation.

        Physics:
          I_surface = albedo * (ambient + sun * NdotL)   [no 1/r^2: extended surface]
          tau       = exp(-beta_vis * dist)               [Beer-Lambert, VIS band]
          I_meas    = I_surface * tau + sky_irr * (1-tau) [atmospheric mixing toward sky]
          miss ray  -> sky_irr
        """
        tid = wp.tid()
        if tid >= n_rays:
            return

        face = hit_face[tid]
        dist = hit_dist[tid]

        # ── Miss ray: sky ─────────────────────────────────────────────────
        if face < 0:
            I_out[tid] = sky_irr
            return

        # ── Face bounds guard ─────────────────────────────────────────────
        if face >= face2prim.shape[0]:
            I_out[tid] = sky_irr
            return

        prim_id = face2prim[face]
        albedo  = prim_albedo[prim_id]
        normal  = hit_normal[tid]

        # ── Lambertian NdotL (no 1/r^2: extended Lambertian surface) ──────
        ndotl     = wp.max(wp.dot(normal, sun_dir), float(0.0))
        shading   = ambient + sun_intens * ndotl
        I_surface = albedo * shading

        # ── Beer-Lambert atmospheric attenuation (VIS) ────────────────────
        tau    = wp.exp(-beta_vis * dist)
        I_meas = I_surface * tau + sky_irr * (float(1.0) - tau)

        I_out[tid] = wp.min(wp.max(I_meas, float(0.0)), float(1.0))


# ── RadianceProcessor ─────────────────────────────────────────────────────────

class RadianceProcessor:
    """
    Two-channel (LWIR + VIS) radiance processor.

    Lifecycle:
        proc = RadianceProcessor(lwir_params, vis_params)
        proc.upload_material_arrays(thermal_props, vis_props, face_info_lwir, face_info_vis)
        # per tick:
        lwir_result = proc.process_lwir(hit_dist_wp, hit_face_wp)
        vis_result  = proc.process_vis(hit_dist_wp, hit_face_wp, hit_normal_wp, ray_dirs_wp)
    """

    def __init__(self, lwir_params, vis_params):
        self.lp = lwir_params
        self.vp = vis_params

        print(f"[RadianceProcessor] Building Planck LUT "
              f"(T={lwir_params.planck_t_min_K}-{lwir_params.planck_t_max_K} K, "
              f"n={lwir_params.planck_lut_size})...")
        T_np, L_np = _build_planck_lut(
            lwir_params.planck_t_min_K, lwir_params.planck_t_max_K,
            lwir_params.planck_lut_size,
            lwir_params.lam_lo_um, lwir_params.lam_hi_um,
        )
        self._T_lut_np = T_np
        self._L_lut_np = L_np
        print(f"  LUT range: {L_np.min():.3e} - {L_np.max():.3e} W/(m^2 sr)")

        # Inferno colormap (256 entries)
        self._inferno = _inferno_rgba(256)   # [256, 4] uint8

        # GPU arrays (allocated in upload_material_arrays)
        self._T_lut_wp    = None
        self._L_lut_wp    = None
        self._prim_T_wp   = None
        self._prim_eps_wp = None
        self._prim_alb_wp = None
        self._f2p_lwir_wp = None
        self._f2p_vis_wp  = None
        self._L_out_wp    = None
        self._I_out_wp    = None

        # L_env: Planck radiance at ambient temperature
        self._L_env = float(
            _planck_band_integral(lwir_params.env_temp_K,
                                  lwir_params.lam_lo_um, lwir_params.lam_hi_um)
        )
        print(f"  L_env ({lwir_params.env_temp_K} K) = {self._L_env:.3e} W/(m^2 sr)")

    # ── Material upload ───────────────────────────────────────────────────────

    def upload_material_arrays(
        self,
        thermal_props:  dict,   # {prim_path: (T_K, emissivity)}
        vis_props:      dict,   # {prim_path: albedo}
        face_info_lwir: list,   # [(prim_path, face_start, face_end), ...]
        face_info_vis:  list,
    ):
        """
        Build face-to-prim LUTs and upload material arrays to GPU.
        Must be called after load_meshes_from_stage() on both casters.
        """
        # ── LWIR arrays ───────────────────────────────────────────────────
        prim_paths_l = [fi[0] for fi in face_info_lwir]
        n_prims_l    = len(prim_paths_l)
        prim_T   = np.zeros(n_prims_l, dtype=np.float32)
        prim_eps = np.zeros(n_prims_l, dtype=np.float32)
        for i, path in enumerate(prim_paths_l):
            T, eps      = thermal_props.get(path, (self.lp.env_temp_K, 0.95))
            prim_T[i]   = float(T)
            prim_eps[i] = float(eps)

        n_faces_l = max((fi[2] for fi in face_info_lwir), default=1)
        f2p_lwir  = np.zeros(n_faces_l, dtype=np.int32)
        for i, (_, fs, fe) in enumerate(face_info_lwir):
            f2p_lwir[fs:fe] = i

        # ── VIS arrays ────────────────────────────────────────────────────
        prim_paths_v = [fi[0] for fi in face_info_vis]
        n_prims_v    = len(prim_paths_v)
        prim_alb = np.zeros(n_prims_v, dtype=np.float32)
        for i, path in enumerate(prim_paths_v):
            prim_alb[i] = float(vis_props.get(path, 0.3))

        n_faces_v = max((fi[2] for fi in face_info_vis), default=1)
        f2p_vis   = np.zeros(n_faces_v, dtype=np.int32)
        for i, (_, fs, fe) in enumerate(face_info_vis):
            f2p_vis[fs:fe] = i

        # ── GPU upload ────────────────────────────────────────────────────
        if _WARP_OK:
            self._T_lut_wp    = wp.array(self._T_lut_np, dtype=float)
            self._L_lut_wp    = wp.array(self._L_lut_np, dtype=float)
            self._prim_T_wp   = wp.array(prim_T,         dtype=float)
            self._prim_eps_wp = wp.array(prim_eps,       dtype=float)
            self._prim_alb_wp = wp.array(prim_alb,       dtype=float)
            self._f2p_lwir_wp = wp.array(f2p_lwir,       dtype=int)
            self._f2p_vis_wp  = wp.array(f2p_vis,        dtype=int)
            self._L_out_wp    = wp.zeros(self.lp.n_rays, dtype=float)
            self._I_out_wp    = wp.zeros(self.vp.n_rays, dtype=float)

        print(f"[RadianceProcessor] Materials uploaded: "
              f"{n_prims_l} LWIR prims, {n_prims_v} VIS prims")

    # ── LWIR processing ───────────────────────────────────────────────────────

    def process_lwir(self, hit_dist_wp, hit_face_wp) -> dict:
        """
        GPU LWIR kernel -> radiance -> apparent temperature -> NETD noise -> RGBA.

        Returns dict:
            T_apparent : [H, W] float32 [K]  (with NETD noise)
            rgba       : [H, W, 4] uint8      (inferno false-colour)
            T_min, T_max : float [K]
        """
        lp = self.lp

        if _WARP_OK and self._L_out_wp is not None:
            wp.launch(
                lwir_radiance_kernel,
                dim=lp.n_rays,
                inputs=[
                    hit_dist_wp, hit_face_wp,
                    self._f2p_lwir_wp,
                    self._T_lut_wp, self._L_lut_wp,
                    self._prim_T_wp, self._prim_eps_wp,
                    float(self._L_env), float(lp.beta),
                    int(lp.n_rays),
                    self._L_out_wp,
                ],
            )
            wp.synchronize()
            L_np = self._L_out_wp.numpy()
        else:
            # CPU fallback (no Warp)
            L_np = np.full(lp.n_rays, self._L_env * 0.8, dtype=np.float32)

        # Radiance -> apparent temperature via inverse LUT
        T_app = np.interp(L_np, self._L_lut_np, self._T_lut_np).astype(np.float32)
        T_app = T_app.reshape(lp.height, lp.width)

        # NETD noise (Gaussian, sigma = NETD in Kelvin)
        sigma   = float(lp.netd_mK) / 1000.0
        T_noisy = (T_app
                   + np.random.normal(0.0, sigma, T_app.shape).astype(np.float32))

        # Inferno false-colour
        T_min  = float(T_noisy.min())
        T_max  = float(T_noisy.max())
        span   = max(T_max - T_min, 0.1)
        t_norm = np.clip((T_noisy - T_min) / span, 0.0, 1.0)
        idx    = (t_norm * 255.0).astype(np.int32).clip(0, 255)
        rgba   = self._inferno[idx]   # [H, W, 4] uint8

        return {
            "T_apparent": T_noisy,
            "rgba":       rgba,
            "T_min":      T_min,
            "T_max":      T_max,
        }

    # ── VIS processing ────────────────────────────────────────────────────────

    def process_vis(self, hit_dist_wp, hit_face_wp, hit_normal_wp, _ray_dirs_wp) -> dict:
        """
        GPU VIS kernel -> normalised irradiance -> sensor noise -> uint8 gray -> RGBA.

        Returns dict:
            gray   : [H, W] uint8
            rgba   : [H, W, 4] uint8
            snr_db : float [dB]
        """
        vp = self.vp
        sd = vp.sun_dir   # (sx, sy, sz) tuple

        if _WARP_OK and self._I_out_wp is not None:
            sun_wp = wp.vec3(float(sd[0]), float(sd[1]), float(sd[2]))
            wp.launch(
                vis_shading_kernel,
                dim=vp.n_rays,
                inputs=[
                    hit_dist_wp, hit_face_wp, hit_normal_wp,
                    self._f2p_vis_wp, self._prim_alb_wp,
                    sun_wp,
                    float(0.85),              # sun_intens
                    float(0.15),              # ambient
                    float(vp.beta_vis),       # Beer-Lambert VIS extinction
                    float(vp.sky_irradiance), # sky mixing value
                    int(vp.n_rays),
                    self._I_out_wp,
                ],
            )
            wp.synchronize()
            I_np = self._I_out_wp.numpy()
        else:
            I_np = np.full(vp.n_rays, 0.5, dtype=np.float32)

        I_np = I_np.reshape(vp.height, vp.width)

        # ── Sensor noise model ────────────────────────────────────────────
        # I_np is normalised relative irradiance [0,1].
        # Map to electrons: I=1.0 -> full well.
        # (Equivalent to auto-exposure: brightest surface fills the well.)
        S = np.clip(I_np * float(vp.full_well_e), 0.0, float(vp.full_well_e))

        dark  = vp.dark_current * vp.integration_time_s
        sigma = np.sqrt(S + dark + vp.read_noise_e**2).astype(np.float32)
        S_noisy = S + np.random.normal(0.0, 1.0, S.shape).astype(np.float32) * sigma
        S_noisy = np.clip(S_noisy, 0.0, float(vp.full_well_e))

        # ADC: top 8 bits of 12-bit output
        dn_max = float(2**vp.adc_bits - 1)
        DN     = (S_noisy / float(vp.full_well_e) * dn_max).astype(np.uint16)
        gray8  = (DN >> (vp.adc_bits - 8)).astype(np.uint8)

        # SNR
        S_mean = float(np.mean(S))
        N_mean = float(np.mean(sigma))
        snr_db = 20.0 * np.log10(max(S_mean / max(N_mean, 1e-9), 1e-9))

        rgba = np.stack([gray8, gray8, gray8,
                         np.full_like(gray8, 255)], axis=-1)

        return {
            "gray":   gray8,
            "rgba":   rgba,
            "snr_db": float(snr_db),
        }
