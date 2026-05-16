"""
FMCWRadarSensor — Phase 4: GPU Pipeline + Multi-Prim Support
=============================================================
Orchestrates the full Phase 3 GPU signal chain inside Isaac Sim.

attach_to_stage() loads multiple USD collision prims into one Warp BVH,
recording face ranges so each prim can carry its own radial velocity.

tick_gpu() runs one radar frame entirely on GPU:
  cast_warp()           -> hit_dist, hit_amp, hit_face, ray_dirs  (Warp)
  assign_hit_vel_kernel -> hit_vel per ray                         (Warp)
  GpuSignalProcessor    -> ADC -> Range-Doppler FFT -> CA-CFAR     (GPU)

Usage in extension:
  sensor    = FMCWRadarSensor(params)
  face_info = sensor.attach_to_stage(stage, [
      ("/World/defaultGroundPlane/Plane", 0.0),
      ("/World/target_car",               12.0),   # 12 m/s approaching
  ])
  result = sensor.tick_gpu(sensor_pos, sensor_quat)
  # result keys: rd_map, range_bins, vel_bins, detections, n_hits
"""

import numpy as np
import warp as wp

from .radar_params import FMCWRadarParams
from .ray_caster import WarpRayCaster
from .gpu_signal_processor import GpuSignalProcessor


# ── GPU kernel: BVH face index -> radial velocity (linear prim scan) ──────────
# prim_face_ends[p]  = cumulative face-end index for prim p
# prim_radial_vel[p] = radial velocity toward sensor for prim p
@wp.kernel
def assign_hit_vel_kernel(
    hit_face:        wp.array(dtype=int),     # [N_rays]  -1 = miss
    n_rays:          int,
    prim_face_ends:  wp.array(dtype=int),     # [N_prims] cumulative face ends
    prim_radial_vel: wp.array(dtype=float),   # [N_prims] radial vel [m/s]
    n_prims:         int,
    hit_vel:         wp.array(dtype=float),   # [N_rays]  output
):
    tid = wp.tid()
    if tid >= n_rays:
        return

    f = hit_face[tid]
    if f < int(0):
        hit_vel[tid] = float(0.0)   # miss
        return

    for p in range(n_prims):
        if f < prim_face_ends[p]:
            hit_vel[tid] = prim_radial_vel[p]
            return

    hit_vel[tid] = float(0.0)      # beyond last prim face (shouldn't happen)


class FMCWRadarSensor:
    """
    Top-level sensor orchestrator for Isaac Sim Phase 4.

    Supports:
      - Multi-prim USD scene with per-prim radial velocity (static config)
      - Dynamic velocity update via set_prim_velocity() for moving objects
      - Full GPU pipeline: ray cast -> velocity assign -> IF -> FFT -> CFAR
      - CPU fallback tick() for compatibility
    """

    def __init__(self, params: FMCWRadarParams = None):
        self.params     = params or FMCWRadarParams()
        self.ray_caster = WarpRayCaster(self.params)
        self.gpu_proc   = GpuSignalProcessor(self.params)

        n = self.params.n_rays_az * self.params.n_rays_el
        self.hit_vel = wp.zeros(n, dtype=float)

        self._prim_face_info  = []    # [(prim_path, face_start, face_end, vel_mps)]
        self._face_ends_wp    = None  # wp.array [N_prims] int
        self._vels_wp         = None  # wp.array [N_prims] float  (mutable)
        self._vels_np         = None  # np mirror — updated by set_prim_velocity()
        self._attached        = False

    # ── Scene attachment ──────────────────────────────────────────────────────

    def attach_to_stage(self, stage, prim_configs: list) -> list:
        """
        Load multiple USD mesh prims into a single Warp BVH mesh.

        prim_configs: list of (prim_path, radial_vel_mps)
          prim_path       : USD path of collision mesh prim
          radial_vel_mps  : initial radial velocity [m/s]
                            > 0 = approaching sensor, < 0 = receding

        Returns list of (prim_path, face_start, face_end, vel_mps).
        """
        face_info = self.ray_caster.load_meshes_from_stage(stage, prim_configs)
        if not face_info:
            print("[FMCWRadar] attach_to_stage: no prims loaded.")
            return []

        self._prim_face_info = face_info
        self._vels_np        = np.array([fi[3] for fi in face_info], dtype=np.float32)
        self._face_ends_wp   = wp.array(
            np.array([fi[2] for fi in face_info], dtype=np.int32), dtype=int
        )
        self._vels_wp = wp.array(self._vels_np, dtype=float)
        self._attached = True

        print(f"[FMCWRadar] Attached {len(face_info)} prims to BVH:")
        for ppath, fs, fe, v in face_info:
            print(f"  {ppath}: faces [{fs},{fe})  vel={v:+.1f} m/s")
        return face_info

    def mark_dynamic(self, prim_path: str):
        """
        Mark a prim as kinematically moving.  Its BVH vertices will be
        re-transformed every call to update_dynamic_prims().
        Call after attach_to_stage().
        """
        self.ray_caster.mark_dynamic(prim_path)

    def update_dynamic_prims(self, stage) -> bool:
        """
        Re-transform marked dynamic prims and refit the BVH.
        Call once per tick BEFORE tick_gpu() when prims have moved.
        Returns True if the BVH was updated.
        """
        return self.ray_caster.update_dynamic_prims(stage)

    def set_prim_velocity(self, prim_path: str, radial_vel_mps: float):
        """
        Update radial velocity for a prim at runtime (call each tick for moving objects).
        For physical rigid bodies, query USD/isaacsim.core.prims and call this.
        """
        for idx, (ppath, fs, fe, _) in enumerate(self._prim_face_info):
            if ppath == prim_path:
                self._vels_np[idx] = float(radial_vel_mps)
                self._prim_face_info[idx] = (ppath, fs, fe, float(radial_vel_mps))
                # Push updated array to GPU (full copy — N_prims is tiny)
                self._vels_wp = wp.array(self._vels_np, dtype=float)
                return
        print(f"[FMCWRadar] set_prim_velocity: prim not found: {prim_path}")

    # ── GPU tick (Phase 3 + 4 pipeline) ──────────────────────────────────────

    def tick_gpu(
        self,
        sensor_pos:  np.ndarray,   # [3] world position [m]
        sensor_quat: np.ndarray,   # [4] quaternion [x,y,z,w]
    ) -> dict:
        """
        One radar frame — all GPU.
        Returns: {rd_map, range_bins, vel_bins, detections, n_hits}
        """
        if not self._attached:
            raise RuntimeError("No mesh attached. Call attach_to_stage() first.")

        n_prims = len(self._prim_face_info)
        n_rays  = self.params.n_rays_az * self.params.n_rays_el

        # Step 1: Ray cast -> Warp GPU arrays (no CPU copy)
        hit_dist_wp, hit_amp_wp, hit_face_wp, ray_dirs_wp = \
            self.ray_caster.cast_warp(sensor_pos, sensor_quat)

        # Step 2: Assign radial velocity per hit (GPU face-index LUT)
        wp.launch(
            assign_hit_vel_kernel,
            dim=n_rays,
            inputs=[
                hit_face_wp, n_rays,
                self._face_ends_wp, self._vels_wp, n_prims,
                self.hit_vel,
            ],
        )

        # Step 3: IF synthesis (Doppler + DOA) + Range-Doppler FFT + CA-CFAR
        result = self.gpu_proc.process_gpu(
            hit_dist_wp, hit_amp_wp, self.hit_vel, ray_dirs_wp
        )

        # Append hit count for diagnostics / widget display
        result["n_hits"] = int(np.sum(hit_dist_wp.numpy() > 0))
        return result

    # ── CPU fallback (Phase 1/2, no GPU needed) ───────────────────────────────

    def tick(
        self,
        sensor_pos:  np.ndarray,
        sensor_quat: np.ndarray,
        radial_vel:  np.ndarray = None,
    ) -> dict:
        """
        CPU pipeline for compatibility (Phase 1/2 physics, numpy).
        Uses IFSignalSynthesizer + SignalProcessor.
        """
        from .if_signal import IFSignalSynthesizer
        from .signal_processor import SignalProcessor

        if not hasattr(self, "_cpu_if"):
            self._cpu_if  = IFSignalSynthesizer(self.params)
            self._cpu_sig = SignalProcessor(self.params)

        hit_dist_np, hit_amp_np = self.ray_caster.cast(sensor_pos, sensor_quat)
        adc    = self._cpu_if.synthesize(hit_dist_np, hit_amp_np, radial_vel)
        result = self._cpu_sig.process(adc)
        result["n_hits"] = int(np.sum(hit_dist_np > 0))
        result["hit_dist"] = hit_dist_np
        result["hit_amp"]  = hit_amp_np
        return result

    def print_detections(self, result: dict):
        dets = result.get("detections", [])
        print(f"[FMCWRadar] {len(dets)} detections:")
        for r_m, v_mps, pdb in sorted(dets, key=lambda x: -x[2])[:10]:
            print(f"  R={r_m:.2f}m  V={v_mps:+.2f}m/s  P={pdb:.1f}dB")
