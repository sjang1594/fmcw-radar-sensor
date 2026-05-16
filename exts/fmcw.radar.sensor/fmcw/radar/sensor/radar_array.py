"""
FMCWRadarArray — Phase 6: Multi-Sensor Vehicle Radar Array
===========================================================
Manages multiple FMCWRadarSensor instances with individual poses, runs them
in sequence each simulation tick, and merges detections into world-frame
coordinates using MUSIC DOA azimuth estimates.

Typical 4-sensor vehicle layout (sensor_pos in world frame [m]):

       [rear]  ←-X        +Y ↑       +X→  [front]
       (-2.5, 0, 0.3)             (2.5, 0, 0.3)

                        [vehicle]
                        (0, 0, 0)

           [left] (0, +1.5, 0.3) facing +Y
           [right](0, -1.5, 0.3) facing -Y

Usage (Isaac Sim extension):
  array = FMCWRadarArray()
  array.add_sensor("front", [ 2.5, 0,    0.3], [0, 0,      0,      1])
  array.add_sensor("rear",  [-2.5, 0,    0.3], [0, 0,      1,      0])
  array.add_sensor("left",  [ 0,   1.5,  0.3], [0, 0,  0.7071, 0.7071])
  array.add_sensor("right", [ 0,  -1.5,  0.3], [0, 0, -0.7071, 0.7071])

  # on PLAY event:
  array.attach_to_stage(stage, prim_configs)

  # each tick:
  result = array.tick_gpu()
  merged = result["merged_detections"]    # [(x, y, z, vel, power, sensor_name)]
  per_s  = result["per_sensor"]           # {sensor_name: tick_result_dict}
"""

import numpy as np

from .radar_params import FMCWRadarParams
from .fmcw_sensor  import FMCWRadarSensor


# ── Geometry helpers ──────────────────────────────────────────────────────────

def _quat_rotate(v: np.ndarray, q: np.ndarray) -> np.ndarray:
    """
    Rotate vector v by unit quaternion q = [x, y, z, w].
    Uses the double-cross formula: v' = v + 2w(t) + 2(q_vec × t)
    where t = q_vec × v.
    """
    x, y, z, w = q
    qv = np.array([x, y, z], dtype=float)
    t  = 2.0 * np.cross(qv, np.asarray(v, dtype=float))
    return np.asarray(v, dtype=float) + w * t + np.cross(qv, t)


def _project_detections(
    detections: list,      # [(range_m, vel_mps, power_db), ...]
    doa_deg:    list,      # [N_det] azimuth estimates [°] (from MUSIC)
    sensor_pos: np.ndarray,
    sensor_quat: np.ndarray,
    sensor_name: str,
) -> list:
    """
    Transform detections from sensor-local frame to world frame.

    Sensor-local convention (matches IF synthesis kernel):
      +X = sensor forward (boresight)
      +Y = sensor left
      +Z = sensor up

    Detection world position:
      local = [R*cos(az), R*sin(az), 0]
      world = sensor_pos + rotate(sensor_quat, local)

    Returns list of (x_w, y_w, z_w, vel_mps, power_db, sensor_name).
    """
    world_dets = []
    for i, (r_m, v_mps, p_db) in enumerate(detections):
        az_deg = float(doa_deg[i]) if i < len(doa_deg) else 0.0
        az_rad = np.deg2rad(az_deg)
        # Local-frame 3-D position (elevation = 0 in Phase 6)
        local = np.array([r_m * np.cos(az_rad),
                          r_m * np.sin(az_rad),
                          0.0], dtype=float)
        world = sensor_pos + _quat_rotate(local, sensor_quat)
        world_dets.append((
            float(world[0]),
            float(world[1]),
            float(world[2]),
            float(v_mps),
            float(p_db),
            sensor_name,
        ))
    return world_dets


# ── Array class ───────────────────────────────────────────────────────────────

class FMCWRadarArray:
    """
    Vehicle-mounted multi-radar sensor array.

    Each sensor is a full FMCWRadarSensor instance with its own:
      - Warp BVH (built from the same USD prims — small duplicate, read-only)
      - GPU ray/hit buffers
      - GpuSignalProcessor (IF synthesis → Range-Doppler → CFAR → MUSIC DOA)

    Per-tick work:
      for each sensor:
        cast_warp() → assign_vel() → IF synthesis → FFT → CFAR → MUSIC DOA
      project sensor-local detections → world frame
      merge all world-frame detections into one list
    """

    def __init__(self):
        self._entries: list[dict] = []

    # ── Configuration ─────────────────────────────────────────────────────────

    def add_sensor(
        self,
        name:       str,
        pos_world:  "list | np.ndarray",   # [3] world position [m]
        quat_world: "list | np.ndarray",   # [4] quaternion [x,y,z,w]
        params:     FMCWRadarParams = None,
    ):
        """
        Add a radar sensor to the array.

        pos_world  : [x, y, z] sensor origin in world space [m]
        quat_world : [x, y, z, w] sensor orientation quaternion
                     identity [0,0,0,1] = sensor forward aligns with world +X
        params     : FMCWRadarParams — if None, uses default TI AWR1843 config
        """
        params = params or FMCWRadarParams()
        sensor = FMCWRadarSensor(params)
        pos    = np.array(pos_world,  dtype=np.float32)
        quat   = np.array(quat_world, dtype=np.float32)
        fwd    = _quat_rotate(np.array([1., 0., 0.]), quat).astype(np.float32)

        self._entries.append({
            "name":   name,
            "sensor": sensor,
            "pos":    pos,
            "quat":   quat,
            "fwd":    fwd,
            "params": params,
        })
        print(f"[FMCWRadarArray] Added '{name}'  "
              f"pos={pos.tolist()}  fwd={fwd.round(3).tolist()}")

    @property
    def n_sensors(self) -> int:
        return len(self._entries)

    # ── Scene attachment ───────────────────────────────────────────────────────

    def attach_to_stage(self, stage, prim_configs: list) -> dict:
        """
        Attach all sensors to the USD stage (builds a BVH per sensor).

        prim_configs : list of (prim_path, radial_vel_mps)  — same for all sensors.
        Returns      : {sensor_name: face_info_list}
        """
        face_infos = {}
        for e in self._entries:
            fi = e["sensor"].attach_to_stage(stage, prim_configs)
            face_infos[e["name"]] = fi
            n = len(fi)
            print(f"[FMCWRadarArray] '{e['name']}': {n} prim(s) in BVH")
        return face_infos

    def set_prim_velocity(self, prim_path: str, radial_vel_mps: float):
        """Update radial velocity for a dynamic prim across all sensors."""
        for e in self._entries:
            e["sensor"].set_prim_velocity(prim_path, radial_vel_mps)

    # ── Per-tick GPU pipeline ─────────────────────────────────────────────────

    def tick_gpu(self) -> dict:
        """
        Run one radar frame for every sensor, merge results.

        Returns:
          merged_detections : [(x_w, y_w, z_w, vel, power, sensor_name), ...]
                              Sorted by power (descending).
          per_sensor        : {name: tick_gpu() result dict}
          n_sensors         : number of active sensors
          total_detections  : count across all sensors
        """
        merged: list  = []
        per_sensor: dict = {}

        for e in self._entries:
            try:
                result   = e["sensor"].tick_gpu(e["pos"], e["quat"])
                dets     = result.get("detections",   [])
                doa      = result.get("doa_azimuths", [])
                w_dets   = _project_detections(
                    dets, doa, e["pos"], e["quat"], e["name"]
                )
                result["world_detections"] = w_dets
                per_sensor[e["name"]]      = result
                merged.extend(w_dets)
            except Exception as ex:
                print(f"[FMCWRadarArray] '{e['name']}' tick error: {ex}")

        # Sort merged list by power descending
        merged.sort(key=lambda d: -d[4])

        return {
            "merged_detections": merged,
            "per_sensor":        per_sensor,
            "n_sensors":         len(self._entries),
            "total_detections":  len(merged),
        }

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    def shutdown(self):
        for e in self._entries:
            e["sensor"] = None
        self._entries.clear()
        print("[FMCWRadarArray] Shutdown.")
