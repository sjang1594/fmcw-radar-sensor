"""
EO/IR Sensor Orchestrator
==========================
EOIRSensor coordinates two EoirRayCasters (LWIR + VIS) and one
RadianceProcessor. It mirrors the FMCWRadarSensor API used by the
extension lifecycle (attach_to_stage → tick each frame).

Usage:
    sensor = EOIRSensor(lwir_params, vis_params)
    sensor.attach_to_stage(stage, thermal_props, vis_props)
    # per tick:
    lwir_result, vis_result = sensor.tick(
        lwir_pos, lwir_quat, vis_pos, vis_quat
    )
"""

import numpy as np

from .ray_caster import EoirRayCaster
from .radiance_processor import RadianceProcessor


class EOIRSensor:
    """
    Dual-modal EO/IR sensor.

    Parameters
    ----------
    lwir_params : LWIRSensorParams
    vis_params  : VISSensorParams
    """

    def __init__(self, lwir_params, vis_params):
        self.lwir_params = lwir_params
        self.vis_params  = vis_params

        self.lwir_caster = EoirRayCaster(lwir_params)
        self.vis_caster  = EoirRayCaster(vis_params)
        self.rad_proc    = RadianceProcessor(lwir_params, vis_params)

        self._attached   = False

    # ── Stage attachment ──────────────────────────────────────────────────────

    def attach_to_stage(
        self,
        stage,
        thermal_props: dict,   # {prim_path: (T_K, emissivity)}
        vis_props:     dict,   # {prim_path: albedo}
    ) -> bool:
        """
        Load USD meshes into Warp BVHs and upload material arrays.

        Returns True on success.
        """
        lwir_paths = list(thermal_props.keys())
        vis_paths  = list(vis_props.keys())

        print("[EOIRSensor] Loading LWIR BVH...")
        face_info_lwir = self.lwir_caster.load_meshes_from_stage(stage, lwir_paths)
        print("[EOIRSensor] Loading VIS BVH...")
        face_info_vis  = self.vis_caster.load_meshes_from_stage(stage, vis_paths)

        if not face_info_lwir or not face_info_vis:
            print("[EOIRSensor] WARNING: No geometry loaded.")
            return False

        self.rad_proc.upload_material_arrays(
            thermal_props, vis_props,
            face_info_lwir, face_info_vis,
        )

        self._attached = True
        print("[EOIRSensor] Ready — "
              f"{len(face_info_lwir)} LWIR prims, {len(face_info_vis)} VIS prims.")
        return True

    # ── Per-frame tick ────────────────────────────────────────────────────────

    def tick(
        self,
        lwir_pos:  np.ndarray,   # [3] world position [m]
        lwir_quat: np.ndarray,   # [4] quaternion [x, y, z, w]
        vis_pos:   np.ndarray,
        vis_quat:  np.ndarray,
    ) -> tuple:
        """
        Run one sensor frame.

        Returns
        -------
        (lwir_result, vis_result)

        lwir_result: {
            "T_apparent": [H, W] float32 [K],
            "rgba":       [H, W, 4] uint8,
            "T_min":      float,
            "T_max":      float,
        }
        vis_result: {
            "gray":   [H, W] uint8,
            "rgba":   [H, W, 4] uint8,
            "snr_db": float,
        }
        """
        if not self._attached:
            raise RuntimeError("Call attach_to_stage() before tick().")

        # ── LWIR ray cast ─────────────────────────────────────────────────
        hit_dist_l, hit_face_l, hit_norm_l, ray_dirs_l = \
            self.lwir_caster.cast_warp(lwir_pos, lwir_quat)

        lwir_result = self.rad_proc.process_lwir(hit_dist_l, hit_face_l)

        # ── VIS ray cast ──────────────────────────────────────────────────
        hit_dist_v, hit_face_v, hit_norm_v, ray_dirs_v = \
            self.vis_caster.cast_warp(vis_pos, vis_quat)

        vis_result = self.rad_proc.process_vis(
            hit_dist_v, hit_face_v, hit_norm_v, ray_dirs_v
        )

        return lwir_result, vis_result

    # ── Dynamic BVH helpers ───────────────────────────────────────────────────

    def mark_dynamic(self, prim_path: str):
        """Mark a prim as kinematic in both BVHs (if present)."""
        self.lwir_caster.mark_dynamic(prim_path)
        self.vis_caster.mark_dynamic(prim_path)

    def update_dynamic_prims(self, stage):
        """Re-fit BVHs for all dynamic prims. Call before tick()."""
        self.lwir_caster.update_dynamic_prims(stage)
        self.vis_caster.update_dynamic_prims(stage)
