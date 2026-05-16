"""
Phase 14 -- Warp Kernel Unit Test
==================================
Tests lwir_radiance_kernel and vis_shading_kernel with synthetic GPU arrays.
No Isaac Sim required; only Warp (comes with Isaac Sim, or pip install warp-lang).

Covers:
  1. Kernel compilation (no crash)
  2. Miss rays -> sky radiance / sky irradiance
  3. Hit rays -> radiance in physical range [L_env*0.8, L_bb_max]
  4. Face bounds guard (face >= n_faces -> treated as miss)
  5. Apparent temperature conversion via inverse LUT
  6. VIS: output clamped to [0, 1]
  7. Timing: LWIR + VIS kernel latency for full-res (640x512 + 640x360)

Run:
    python standalone/test_warp_kernels.py

Expected output (RTX 4090):
    LWIR kernel (327680 rays): ~0.5 ms
    VIS  kernel (230400 rays): ~0.3 ms
"""

import sys
import os
import time
import numpy as np

# ── Path setup ────────────────────────────────────────────────────────────────
_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                     "..", "exts", "eoir.sensor")
sys.path.insert(0, _ROOT)

# ── Warp import ───────────────────────────────────────────────────────────────
try:
    import warp as wp
    wp.init()
    WARP_OK = True
    print(f"[Warp] version={wp.__version__}  device={wp.get_preferred_device()}")
except ImportError:
    WARP_OK = False
    print("[SKIP] warp not installed -- run inside Isaac Sim Python environment.")
    sys.exit(0)

# ── Extension imports ─────────────────────────────────────────────────────────
from eoir.sensor.sensor_params import LWIRSensorParams, VISSensorParams
from eoir.sensor.radiance_processor import (
    _build_planck_lut,
    _planck_band_integral,
    lwir_radiance_kernel,
    vis_shading_kernel,
)

PASS = "[PASS]"
FAIL = "[FAIL]"


def check(name: str, cond: bool, detail: str = ""):
    tag = PASS if cond else FAIL
    print(f"  {tag}  {name}" + (f"  ({detail})" if detail else ""))
    if not cond:
        raise AssertionError(f"FAILED: {name}")


# ── Shared test data ──────────────────────────────────────────────────────────

def make_synthetic_data(n_rays: int, n_prims: int = 3, n_faces_per_prim: int = 100):
    """Generate synthetic hit arrays for kernel tests."""
    n_faces = n_prims * n_faces_per_prim

    rng = np.random.default_rng(42)

    hit_dist = rng.uniform(2.0, 80.0, n_rays).astype(np.float32)
    hit_dist[::10] = float(-1.0)    # 10% miss rays

    hit_face = rng.integers(0, n_faces, n_rays).astype(np.int32)
    hit_face[hit_dist < 0] = int(-1)

    # Extra: some faces deliberately out of bounds
    hit_face[1::50] = n_faces + 5   # should be treated as miss

    face2prim = np.repeat(np.arange(n_prims, dtype=np.int32), n_faces_per_prim)

    # Synthetics normals roughly toward camera (-Z in world)
    normals = np.zeros((n_rays, 3), dtype=np.float32)
    normals[:, 2] = -1.0   # face toward camera
    # Add slight random tilt
    normals[:, :2] = rng.uniform(-0.2, 0.2, (n_rays, 2)).astype(np.float32)
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    normals /= norms

    prim_T   = np.array([293.0, 310.0, 315.0], dtype=np.float32)
    prim_eps = np.array([0.94,  0.98,  0.89],  dtype=np.float32)
    prim_alb = np.array([0.15,  0.35,  0.25],  dtype=np.float32)

    return hit_dist, hit_face, face2prim, normals, prim_T, prim_eps, prim_alb


# ── Test 1: LWIR kernel ───────────────────────────────────────────────────────

def test_lwir_kernel():
    print("\n=== Test 1: lwir_radiance_kernel ===")

    lp = LWIRSensorParams()
    N  = lp.n_rays    # 640 * 512 = 327,680

    hit_dist_np, hit_face_np, f2p_np, _, prim_T_np, prim_eps_np, _ = \
        make_synthetic_data(N)

    print(f"  N_rays={N}  n_hits={int(np.sum(hit_face_np >= 0))}"
          f"  n_miss={int(np.sum(hit_face_np < 0))}")

    # Build Planck LUT
    T_lut_np, L_lut_np = _build_planck_lut(
        lp.planck_t_min_K, lp.planck_t_max_K, lp.planck_lut_size,
        lp.lam_lo_um, lp.lam_hi_um,
    )
    L_env = float(_planck_band_integral(lp.env_temp_K,
                                        lp.lam_lo_um, lp.lam_hi_um))
    L_max = float(L_lut_np.max())

    # Upload to GPU
    hit_dist_wp  = wp.array(hit_dist_np,  dtype=float)
    hit_face_wp  = wp.array(hit_face_np,  dtype=int)
    f2p_wp       = wp.array(f2p_np,       dtype=int)
    T_lut_wp     = wp.array(T_lut_np,     dtype=float)
    L_lut_wp     = wp.array(L_lut_np,     dtype=float)
    prim_T_wp    = wp.array(prim_T_np,    dtype=float)
    prim_eps_wp  = wp.array(prim_eps_np,  dtype=float)
    L_out_wp     = wp.zeros(N,            dtype=float)

    # Warmup (kernel compilation happens on first launch)
    wp.launch(lwir_radiance_kernel, dim=N, inputs=[
        hit_dist_wp, hit_face_wp, f2p_wp,
        T_lut_wp, L_lut_wp, prim_T_wp, prim_eps_wp,
        float(L_env), float(lp.beta), int(N), L_out_wp,
    ])
    wp.synchronize()

    # Timed run (10 iterations)
    N_ITERS = 10
    t0 = time.perf_counter()
    for _ in range(N_ITERS):
        wp.launch(lwir_radiance_kernel, dim=N, inputs=[
            hit_dist_wp, hit_face_wp, f2p_wp,
            T_lut_wp, L_lut_wp, prim_T_wp, prim_eps_wp,
            float(L_env), float(lp.beta), int(N), L_out_wp,
        ])
    wp.synchronize()
    ms = (time.perf_counter() - t0) / N_ITERS * 1000.0

    L_np = L_out_wp.numpy()

    # ── Assertions ────────────────────────────────────────────────────────
    miss_mask = (hit_face_np < 0) | (hit_face_np >= len(f2p_np))
    hit_mask  = ~miss_mask

    sky_expected = L_env * 0.8
    check("Miss rays -> sky radiance",
          np.allclose(L_np[miss_mask], sky_expected, rtol=1e-4),
          f"got {L_np[miss_mask].mean():.3e} vs {sky_expected:.3e}")

    check("Hit radiance >= 0",
          float(L_np[hit_mask].min()) >= 0.0,
          f"min={L_np[hit_mask].min():.3e}")

    check("Hit radiance <= L_max * 1.05",
          float(L_np[hit_mask].max()) <= L_max * 1.05,
          f"max={L_np[hit_mask].max():.3e} L_max={L_max:.3e}")

    # Apparent temperature via inverse LUT
    T_app = np.interp(L_np[hit_mask], L_lut_np, T_lut_np)
    check("Apparent T in [200, 600] K",
          float(T_app.min()) >= 200.0 and float(T_app.max()) <= 600.0,
          f"T=[{T_app.min():.1f}, {T_app.max():.1f}] K")

    check("3 distinct temperature bands present",
          len(np.unique(np.round(T_app, 0))) >= 3,
          f"unique T counts: {len(np.unique(np.round(T_app, 0)))}")

    print(f"  Timing: {ms:.3f} ms / frame  ({N:,} rays)")
    print(f"  L range: {L_np.min():.3e} - {L_np.max():.3e} W/(m^2 sr)")
    print(f"  T_apparent range: {T_app.min():.1f} - {T_app.max():.1f} K")


# ── Test 2: VIS kernel ────────────────────────────────────────────────────────

def test_vis_kernel():
    print("\n=== Test 2: vis_shading_kernel ===")

    vp = VISSensorParams()
    N  = vp.n_rays   # 640 * 360 = 230,400

    hit_dist_np, hit_face_np, f2p_np, normals_np, _, _, prim_alb_np = \
        make_synthetic_data(N)

    # Upload to GPU
    hit_dist_wp  = wp.array(hit_dist_np,  dtype=float)
    hit_face_wp  = wp.array(hit_face_np,  dtype=int)
    hit_norm_wp  = wp.array(normals_np,   dtype=wp.vec3)
    f2p_wp       = wp.array(f2p_np,       dtype=int)
    prim_alb_wp  = wp.array(prim_alb_np,  dtype=float)
    I_out_wp     = wp.zeros(N,            dtype=float)

    sd = vp.sun_dir
    sun_wp = wp.vec3(float(sd[0]), float(sd[1]), float(sd[2]))

    vp = VISSensorParams()
    beta_vis = vp.beta_vis
    sky_irr  = vp.sky_irradiance

    # Warmup
    wp.launch(vis_shading_kernel, dim=N, inputs=[
        hit_dist_wp, hit_face_wp, hit_norm_wp,
        f2p_wp, prim_alb_wp,
        sun_wp, float(0.85), float(0.15),
        float(beta_vis), float(sky_irr), int(N), I_out_wp,
    ])
    wp.synchronize()

    # Timed run
    N_ITERS = 10
    t0 = time.perf_counter()
    for _ in range(N_ITERS):
        wp.launch(vis_shading_kernel, dim=N, inputs=[
            hit_dist_wp, hit_face_wp, hit_norm_wp,
            f2p_wp, prim_alb_wp,
            sun_wp, float(0.85), float(0.15),
            float(beta_vis), float(sky_irr), int(N), I_out_wp,
        ])
    wp.synchronize()
    ms = (time.perf_counter() - t0) / N_ITERS * 1000.0

    I_np = I_out_wp.numpy()

    # ── Assertions ────────────────────────────────────────────────────────
    check("All I in [0, 1]",
          float(I_np.min()) >= 0.0 and float(I_np.max()) <= 1.0,
          f"range=[{I_np.min():.4f}, {I_np.max():.4f}]")

    miss_mask = (hit_face_np < 0) | (hit_face_np >= len(f2p_np))
    check("Miss rays -> 0.6 (sky)",
          np.allclose(I_np[miss_mask], 0.6, atol=1e-5),
          f"got {I_np[miss_mask].mean():.4f}")

    hit_mask = ~miss_mask
    check("Hit rays > 0 (illuminated)",
          float(I_np[hit_mask].max()) > 0.0,
          f"max_hit={I_np[hit_mask].max():.4f}")

    check("Hit rays <= max_albedo (0.35)",
          float(I_np[hit_mask].max()) <= 0.36,
          f"max_hit={I_np[hit_mask].max():.4f}")

    print(f"  Timing: {ms:.3f} ms / frame  ({N:,} rays)")
    print(f"  I range: {I_np.min():.4f} - {I_np.max():.4f}")


# ── Test 3: Full-res end-to-end timing ───────────────────────────────────────

def test_full_res_timing():
    print("\n=== Test 3: Full-resolution timing (LWIR + VIS) ===")

    lp = LWIRSensorParams()
    vp = VISSensorParams()

    # Build minimal material arrays (1 prim, 100 faces)
    N_L = lp.n_rays
    N_V = vp.n_rays

    rng = np.random.default_rng(0)
    T_lut_np, L_lut_np = _build_planck_lut(
        lp.planck_t_min_K, lp.planck_t_max_K, lp.planck_lut_size,
        lp.lam_lo_um, lp.lam_hi_um,
    )
    L_env = float(_planck_band_integral(lp.env_temp_K, lp.lam_lo_um, lp.lam_hi_um))

    def _rand_hits(n, n_faces):
        d = rng.uniform(1.0, 100.0, n).astype(np.float32)
        d[::8] = float(-1.0)
        f = rng.integers(0, n_faces, n).astype(np.int32)
        f[d < 0] = int(-1)
        return d, f

    N_FACES = 1000
    f2p_np = np.zeros(N_FACES, dtype=np.int32)   # all prim 0
    prim_T_np   = np.array([305.0], dtype=np.float32)
    prim_eps_np = np.array([0.95],  dtype=np.float32)
    prim_alb_np = np.array([0.30],  dtype=np.float32)
    normals_np  = np.tile([0.0, 0.0, -1.0], (N_V, 1)).astype(np.float32)

    hd_l, hf_l = _rand_hits(N_L, N_FACES)
    hd_v, hf_v = _rand_hits(N_V, N_FACES)

    # Upload
    hd_l_wp  = wp.array(hd_l, dtype=float);  hf_l_wp = wp.array(hf_l, dtype=int)
    hd_v_wp  = wp.array(hd_v, dtype=float);  hf_v_wp = wp.array(hf_v, dtype=int)
    hn_v_wp  = wp.array(normals_np, dtype=wp.vec3)
    f2p_wp   = wp.array(f2p_np, dtype=int)
    T_lut_wp = wp.array(T_lut_np, dtype=float)
    L_lut_wp = wp.array(L_lut_np, dtype=float)
    pT_wp    = wp.array(prim_T_np,   dtype=float)
    pE_wp    = wp.array(prim_eps_np, dtype=float)
    pA_wp    = wp.array(prim_alb_np, dtype=float)
    L_out_wp = wp.zeros(N_L, dtype=float)
    I_out_wp = wp.zeros(N_V, dtype=float)
    sd = vp.sun_dir
    sun_wp = wp.vec3(float(sd[0]), float(sd[1]), float(sd[2]))

    def _lwir():
        wp.launch(lwir_radiance_kernel, dim=N_L, inputs=[
            hd_l_wp, hf_l_wp, f2p_wp, T_lut_wp, L_lut_wp, pT_wp, pE_wp,
            float(L_env), float(lp.beta), int(N_L), L_out_wp,
        ])

    def _vis():
        wp.launch(vis_shading_kernel, dim=N_V, inputs=[
            hd_v_wp, hf_v_wp, hn_v_wp, f2p_wp, pA_wp,
            sun_wp, float(0.85), float(0.15),
            float(vp.beta_vis), float(vp.sky_irradiance), int(N_V), I_out_wp,
        ])

    # Warmup
    _lwir(); _vis(); wp.synchronize()

    # Timed
    N_ITERS = 20
    t0 = time.perf_counter()
    for _ in range(N_ITERS):
        _lwir()
        _vis()
    wp.synchronize()
    total_ms = (time.perf_counter() - t0) / N_ITERS * 1000.0

    print(f"  LWIR: {N_L:,} rays  |  VIS: {N_V:,} rays")
    print(f"  Combined GPU kernel time: {total_ms:.3f} ms / frame")
    # Soft threshold: any discrete GPU should handle this in < 50 ms
    # Expected: RTX 4090 ~0.5 ms, RTX 3060 ~2 ms, integrated ~20 ms
    check("GPU kernels < 50 ms / frame",
          total_ms < 50.0,
          f"{total_ms:.2f} ms")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("EO/IR Warp Kernel Unit Tests (Phase 14)")
    print("=" * 60)

    passed = 0
    failed = 0
    for test_fn in [test_lwir_kernel, test_vis_kernel, test_full_res_timing]:
        try:
            test_fn()
            passed += 1
        except AssertionError as e:
            print(f"  {FAIL} {e}")
            failed += 1
        except Exception as e:
            print(f"  [ERROR] {test_fn.__name__}: {e}")
            failed += 1

    print(f"\n{'='*60}")
    print(f"Results: {passed} passed, {failed} failed")
    if failed == 0:
        print("All tests PASSED. GPU kernels are correct.")
    else:
        print("Some tests FAILED. Fix before Isaac Sim integration.")
    return failed


if __name__ == "__main__":
    sys.exit(main())
