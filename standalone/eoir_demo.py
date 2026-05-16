"""
EO/IR Sensor — Standalone Demo
================================
Validates the full LWIR + VIS pipeline WITHOUT Isaac Sim or Warp.
Uses a synthetic 2.5D scene (three flat-polygon prims: road, person, car).

Run:
    python standalone/eoir_demo.py

Outputs:
    eoir_demo_lwir.png  — LWIR false-colour image (inferno)
    eoir_demo_vis.png   — VIS grayscale image
    eoir_demo_overlay.png — side-by-side composite

Requires only: numpy, matplotlib
"""

import sys
import os
import math
import time
import numpy as np

# ── Make the extension importable from standalone/ ────────────────────────────
_ROOT = os.path.join(os.path.dirname(__file__), "..", "exts", "eoir.sensor")
sys.path.insert(0, _ROOT)

from eoir.sensor.sensor_params      import LWIRSensorParams, VISSensorParams
from eoir.sensor.radiance_processor import (
    _planck_band_integral, _build_planck_lut, _inferno_rgba
)


# ── Synthetic scene definition ────────────────────────────────────────────────

# Sensor pose (looking along +Z axis, camera at origin)
SENSOR_POS  = np.array([0.0, 0.0, 0.0])
SENSOR_QUAT = np.array([0.0, 0.0, 0.0, 1.0])   # identity

# Scene prims: (name, T_K, emissivity, albedo, z_depth [m], rect [x0,x1,y0,y1] in image)
SCENE_PRIMS = [
    # name        T_K    ε      albedo  depth   x0   x1    y0   y1
    ("road",      293.0, 0.94,  0.15,   8.0,   -10,  10,  -10,  10),
    ("person_01", 310.0, 0.98,  0.35,   5.0,   -0.5, 0.5, -1.0, 1.0),
    ("car_01",    315.0, 0.89,  0.25,   6.0,    1.5, 3.5, -1.0, 1.0),
]


# ── CPU-only ray caster (rectangular prims in image plane) ────────────────────

def cpu_cast_scene(lwir_params, vis_params):
    """
    Synthetic ray cast: each pixel gets the nearest overlapping prim.
    Returns:
        hit_dist  [H_l, W_l]  LWIR hit distances
        hit_prim  [H_l, W_l]  prim index (-1=sky)
        hit_dist_v [H_v, W_v]
        hit_prim_v [H_v, W_v]
        hit_normal_v [H_v, W_v, 3]
    """
    lp, vp = lwir_params, vis_params

    def _cast(p, fx, fy, cx, cy, w, h):
        # Per-pixel ray directions in camera frame (z=forward)
        u = np.arange(w)
        v = np.arange(h)
        uu, vv = np.meshgrid(u, v)
        dx = (uu - cx) / fx
        dy = (vv - cy) / fy
        dz = np.ones_like(dx)
        inv = 1.0 / np.sqrt(dx**2 + dy**2 + dz**2)
        dx, dy, dz = dx*inv, dy*inv, dz*inv

        # For each pixel, intersect with scene prims
        hit_dist  = np.full((h, w), 1e6, dtype=np.float32)
        hit_prim  = np.full((h, w), -1, dtype=np.int32)
        # Synthetic normals point toward the camera (+z toward viewer = -z in cam space
        # but we want illumination, so use outward face normal = (0, 0, 1) in world)
        hit_nx    = np.zeros((h, w), dtype=np.float32)
        hit_ny    = np.zeros((h, w), dtype=np.float32)
        hit_nz    = np.ones((h, w), dtype=np.float32)   # facing camera (toward -z sensor)

        for pid, (name, T, eps, alb, depth, x0, x1, y0, y1) in enumerate(p):
            # Ray-plane intersection: plane at z=depth
            # t = depth / dz  (only forward rays)
            t = depth / np.where(dz > 1e-6, dz, 1e6)
            # World intersection point
            wx = dx * t
            wy = dy * t
            in_rect = (wx >= x0) & (wx <= x1) & (wy >= y0) & (wy <= y1) & (t > 0)
            mask = in_rect & (t < hit_dist)
            hit_dist = np.where(mask, t.astype(np.float32), hit_dist)
            hit_prim = np.where(mask, pid, hit_prim)

        hit_dist = np.where(hit_prim >= 0, hit_dist, -1.0)
        return hit_dist, hit_prim, np.stack([hit_nx, hit_ny, hit_nz], axis=-1)

    hit_dist_l, hit_prim_l, _ = _cast(
        SCENE_PRIMS, lp.fx, lp.fy, lp.cx, lp.cy, lp.width, lp.height
    )
    hit_dist_v, hit_prim_v, hit_norm_v = _cast(
        SCENE_PRIMS, vp.fx, vp.fy, vp.cx, vp.cy, vp.width, vp.height
    )
    return hit_dist_l, hit_prim_l, hit_dist_v, hit_prim_v, hit_norm_v


# ── LWIR CPU rendering ────────────────────────────────────────────────────────

def render_lwir(hit_dist, hit_prim, lwir_params):
    lp = lwir_params
    H, W = lp.height, lp.width

    # Build Planck LUT
    print("  Building Planck LUT...", end=" ")
    T_lut, L_lut = _build_planck_lut(
        lp.planck_t_min_K, lp.planck_t_max_K,
        lp.planck_lut_size,
        lp.lam_lo_um, lp.lam_hi_um,
    )
    print("done")

    L_env = float(_planck_band_integral(lp.env_temp_K, lp.lam_lo_um, lp.lam_hi_um))

    L_out = np.full(H * W, L_env * 0.8, dtype=np.float32)
    dist_flat  = hit_dist.flatten()
    prim_flat  = hit_prim.flatten()

    for pid, (name, T, eps, alb, depth, *_) in enumerate(SCENE_PRIMS):
        L_bb  = float(_planck_band_integral(T, lp.lam_lo_um, lp.lam_hi_um))
        L_surf = eps * L_bb + (1.0 - eps) * L_env
        mask = (prim_flat == pid)
        d = np.where(mask, dist_flat, 0.0)
        tau = np.exp(-lp.beta * d)
        L_meas = L_surf * tau + L_env * (1.0 - tau)
        L_out = np.where(mask, L_meas.astype(np.float32), L_out)

    # Radiance → apparent temperature (inverse LUT)
    T_app = np.interp(L_out, L_lut, T_lut).reshape(H, W).astype(np.float32)

    # NETD noise
    sigma   = float(lp.netd_mK) / 1000.0
    T_noisy = T_app + np.random.normal(0.0, sigma, T_app.shape).astype(np.float32)

    # Inferno false-colour
    T_min = float(T_noisy.min())
    T_max = float(T_noisy.max())
    t_norm = np.clip((T_noisy - T_min) / max(T_max - T_min, 0.1), 0.0, 1.0)
    inferno = _inferno_rgba(256)
    idx  = (t_norm * 255).astype(np.int32).clip(0, 255)
    rgba = inferno[idx]

    return {"T_apparent": T_noisy, "rgba": rgba, "T_min": T_min, "T_max": T_max}


# ── VIS CPU rendering ─────────────────────────────────────────────────────────

def render_vis(hit_dist, hit_prim, hit_normal, vis_params):
    vp = vis_params
    H, W = vp.height, vp.width

    # For synthetic demo: sun from camera side so flat prims are lit
    # (prim faces point toward +z, sun at [0.5, 0.3, 0.8] → strong frontal)
    _sun = np.array([0.5, 0.3, 0.8], dtype=np.float32)
    sun_dir = _sun / np.linalg.norm(_sun)

    I_out = np.full(H * W, 0.6, dtype=np.float32)
    dist_flat   = hit_dist.flatten()
    prim_flat   = hit_prim.flatten()
    normal_flat = hit_normal.reshape(-1, 3)

    sky_irr = vp.sky_irradiance
    for pid, (name, T, eps, alb, depth, *_) in enumerate(SCENE_PRIMS):
        mask    = (prim_flat == pid)
        normal  = normal_flat
        ndotl   = np.clip(np.dot(normal, sun_dir), 0.0, 1.0)
        shading = 0.15 + 0.85 * ndotl
        I_surf  = np.clip(alb * shading, 0.0, 1.0)
        # Beer-Lambert atmospheric attenuation (VIS)
        tau  = np.exp(-vp.beta_vis * dist_flat)
        I    = I_surf * tau + sky_irr * (1.0 - tau)
        I    = np.clip(I, 0.0, 1.0)
        I_out = np.where(mask, I.astype(np.float32), I_out)

    I_2d = I_out.reshape(H, W)

    # Sensor noise: I_2d is normalised relative irradiance [0,1],
    # map directly to electrons (avoids saturation in synthetic scene)
    S = I_2d * float(vp.full_well_e)
    S = np.clip(S, 0, float(vp.full_well_e))
    dark  = vp.dark_current * vp.integration_time_s
    sigma = np.sqrt(S + dark + vp.read_noise_e**2).astype(np.float32)
    S_noisy = S + np.random.normal(0.0, 1.0, S.shape) * sigma
    S_noisy = np.clip(S_noisy, 0.0, float(vp.full_well_e))

    dn_max = float(2**vp.adc_bits - 1)
    DN     = (S_noisy / float(vp.full_well_e) * dn_max).astype(np.uint16)
    gray8  = (DN >> (vp.adc_bits - 8)).astype(np.uint8)

    S_mean = float(np.mean(S))
    N_mean = float(np.mean(sigma))
    snr_db = 20.0 * math.log10(max(S_mean / max(N_mean, 1e-9), 1e-9))

    rgba = np.stack([gray8, gray8, gray8, np.full_like(gray8, 255)], axis=-1)
    return {"gray": gray8, "rgba": rgba, "snr_db": float(snr_db)}


# ── Save PNG ──────────────────────────────────────────────────────────────────

def save_png(rgba: np.ndarray, path: str):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 1, figsize=(rgba.shape[1]/100, rgba.shape[0]/100), dpi=100)
        ax.imshow(rgba)
        ax.axis("off")
        plt.tight_layout(pad=0)
        plt.savefig(path, bbox_inches="tight", pad_inches=0)
        plt.close(fig)
        print(f"  Saved: {path}")
    except ImportError:
        # Fallback: raw PPM
        ppm_path = path.replace(".png", ".ppm")
        rgb = rgba[:, :, :3]
        H, W, _ = rgb.shape
        with open(ppm_path, "wb") as f:
            f.write(f"P6\n{W} {H}\n255\n".encode())
            f.write(rgb.tobytes())
        print(f"  Saved (PPM fallback): {ppm_path}")


def save_overlay(lwir_rgba, vis_rgba, path: str):
    """Side-by-side composite."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        ax1.imshow(lwir_rgba)
        ax1.set_title("LWIR Thermal (inferno false-colour)", fontsize=10)
        ax1.axis("off")
        ax2.imshow(vis_rgba)
        ax2.set_title("VIS Grayscale (IMX490 noise model)", fontsize=10)
        ax2.axis("off")
        plt.suptitle("EO/IR Dual-Modal Sensor - Synthetic Demo", fontsize=12)
        plt.tight_layout()
        plt.savefig(path, dpi=120, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved: {path}")
    except ImportError:
        print("  matplotlib not available — overlay not saved.")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("EO/IR Sensor - Standalone Demo")
    print("=" * 60)

    out_dir = os.path.dirname(os.path.abspath(__file__))

    # Parameters
    lp = LWIRSensorParams()
    vp = VISSensorParams()
    lp.print_summary()
    vp.print_summary()

    print("\n[Scene]")
    for name, T, eps, alb, depth, *rect in SCENE_PRIMS:
        print(f"  {name:12s}  T={T}K  ε={eps}  alb={alb}  depth={depth}m")

    # Synthetic ray cast
    print("\n[Ray cast]")
    t0 = time.perf_counter()
    hit_dist_l, hit_prim_l, hit_dist_v, hit_prim_v, hit_norm_v = \
        cpu_cast_scene(lp, vp)
    cast_ms = (time.perf_counter() - t0) * 1000.0

    n_hits_l = int(np.sum(hit_prim_l >= 0))
    n_hits_v = int(np.sum(hit_prim_v >= 0))
    print(f"  LWIR: {n_hits_l}/{lp.n_rays} hits  "
          f"VIS: {n_hits_v}/{vp.n_rays} hits  ({cast_ms:.1f} ms)")

    # LWIR render
    print("\n[LWIR rendering]")
    t0 = time.perf_counter()
    lwir_result = render_lwir(hit_dist_l, hit_prim_l, lp)
    lwir_ms = (time.perf_counter() - t0) * 1000.0
    print(f"  T_min={lwir_result['T_min']:.1f}K  T_max={lwir_result['T_max']:.1f}K  "
          f"({lwir_ms:.1f} ms)")

    # VIS render
    print("\n[VIS rendering]")
    t0 = time.perf_counter()
    vis_result = render_vis(hit_dist_v, hit_prim_v, hit_norm_v, vp)
    vis_ms = (time.perf_counter() - t0) * 1000.0
    print(f"  SNR={vis_result['snr_db']:.1f} dB  ({vis_ms:.1f} ms)")

    # Save outputs
    print("\n[Saving outputs]")
    save_png(lwir_result["rgba"],
             os.path.join(out_dir, "eoir_demo_lwir.png"))
    save_png(vis_result["rgba"],
             os.path.join(out_dir, "eoir_demo_vis.png"))
    save_overlay(lwir_result["rgba"], vis_result["rgba"],
                 os.path.join(out_dir, "eoir_demo_overlay.png"))

    # Summary
    total_ms = cast_ms + lwir_ms + vis_ms
    print(f"\n{'='*60}")
    print(f"Total pipeline: {total_ms:.1f} ms  ({1000/total_ms:.1f} FPS theoretical)")
    print(f"LWIR: {lp.width}×{lp.height}={lp.n_rays:,} rays | "
          f"VIS: {vp.width}×{vp.height}={vp.n_rays:,} rays")
    print("Demo complete.")


if __name__ == "__main__":
    main()
