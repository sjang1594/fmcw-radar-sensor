"""
Isaac Sim Extension — FMCW Radar Sensor (Phase 6)
==================================================
omni.ext.IExt lifecycle:

  on_startup   : init GPU processor, build omni.ui widget, subscribe to timeline,
                 start optional ROS2 publisher
  PLAY event   : load USD mesh prims into Warp BVH (single or array)
  TICK event   : run GPU radar pipeline, update RD map widget, debug draw hits,
                 publish ROS2 detections
  on_shutdown  : release GPU resources, destroy widget, shutdown ROS2 node

Configuration (set before enabling extension or via UI):
  MESH_PRIMS        : list of (prim_path, radial_vel_mps) — scene collision meshes
  SENSOR_POS        : radar position in world space [m]  (single-sensor mode)
  SENSOR_QUAT       : radar orientation quaternion [x,y,z,w]  (single-sensor mode)
  _ENABLE_ROS2      : set True to publish /fmcw_radar/detections (PointCloud2)
  _ROS2_RD_MAP      : set True to also publish /fmcw_radar/rd_map (Float32MultiArray)
  _MULTI_RADAR      : set True to use 4-sensor vehicle array (Phase 6)
  _RADAR_ARRAY_CONFIG: list of (name, pos, quat) entries for array mode
"""

import time
import numpy as np

import omni.ext
import omni.usd
import omni.timeline
import warp as wp

from .radar_params import FMCWRadarParams
from .fmcw_sensor import FMCWRadarSensor
from .radar_array import FMCWRadarArray, _project_detections
from .rd_widget import FMCWRadarWidget
from .ros2_publisher import FMCWRos2Publisher
from .tracker import RadarTracker


# ── Extension configuration ────────────────────────────────────────────────────
# Edit these to match your USD scene.
_DEFAULT_MESH_PRIMS = [
    # (prim_path,                     radial_vel_mps)
    ("/World/defaultGroundPlane/Plane",  0.0),
    # Add dynamic target prims here:
    # ("/World/car_01",               15.0),   # approaching at 15 m/s
]

_SENSOR_POS  = np.array([0.0, 0.0, 0.5])       # radar position [m]
_SENSOR_QUAT = np.array([0.0, 0.0, 0.0, 1.0])  # identity (facing +X)

# ── ROS2 output (Phase 5) ──────────────────────────────────────────────────────
_ENABLE_ROS2  = False   # set True to publish /fmcw_radar/detections
_ROS2_RD_MAP  = False   # set True to also publish /fmcw_radar/rd_map

# ── Multi-sensor array (Phase 6) ──────────────────────────────────────────────
_MULTI_RADAR = False    # set True to activate 4-sensor vehicle array

# ── Dynamic BVH + Tracking (Phase 7) ──────────────────────────────────────────
# List prim paths that move each tick (kinematic rigid bodies).
# The BVH will be refitted every frame for these prims.
_DYNAMIC_PRIMS = [
    # "/World/car_01",    # example: uncomment and add your moving prims here
]

# Tracker settings — tune to your scene and frame rate
_TRACKER_DT        = 1.0 / 60.0   # simulation timestep [s]  (match Isaac Sim rate)
_TRACKER_GATE_DIST = 6.0           # max association distance [m]
_TRACKER_R_POS     = 0.25          # measurement noise [m²]  (≈ (range_res/2)²)

# 4-sensor vehicle layout — edit poses to match your rig.
# Each entry: (name, pos_world [x,y,z], quat_world [x,y,z,w])
_RADAR_ARRAY_CONFIG = [
    ("front",  [ 2.5,  0.0,  0.3], [0.0,  0.0,  0.0,      1.0    ]),
    ("rear",   [-2.5,  0.0,  0.3], [0.0,  0.0,  1.0,      0.0    ]),
    ("left",   [ 0.0,  1.5,  0.3], [0.0,  0.0,  0.70711,  0.70711]),
    ("right",  [ 0.0, -1.5,  0.3], [0.0,  0.0, -0.70711,  0.70711]),
]


class FMCWRadarSensorExtension(omni.ext.IExt):
    """
    FMCW Radar Sensor Extension for NVIDIA Isaac Sim.

    Phases implemented:
      Phase 1: Signal chain (CPU numpy)
      Phase 2: GPU IF synthesis + cuFFT Range-Doppler
      Phase 3: Doppler + DOA inter-element phase
      Phase 4: Isaac Sim integration + omni.ui widget (this file)
      Phase 5: ROS2 PointCloud2 publisher, CA-CFAR profiling
      Phase 6: MUSIC DOA, Flash-IF Triton kernel, multi-sensor array
    """

    def on_startup(self, ext_id: str):
        print(f"[fmcw.radar.sensor] on_startup  ext_id={ext_id}")

        # ── Warp init (idempotent) ────────────────────────────────────────────
        wp.init()

        # ── Radar parameters (TI AWR1843 defaults) ────────────────────────────
        self._params = FMCWRadarParams()
        self._params.print_summary()

        # ── Sensor / Array (GPU pipeline) ─────────────────────────────────────
        if _MULTI_RADAR:
            self._array = FMCWRadarArray()
            for name, pos, quat in _RADAR_ARRAY_CONFIG:
                self._array.add_sensor(name, pos, quat, self._params)
            self._sensor = None
            print(f"[fmcw.radar.sensor] Multi-radar mode: {self._array.n_sensors} sensors")
        else:
            self._sensor      = FMCWRadarSensor(self._params)
            self._array       = None
        self._sensor_pos  = _SENSOR_POS.copy()
        self._sensor_quat = _SENSOR_QUAT.copy()

        # ── Real-time Range-Doppler display widget ────────────────────────────
        self._widget = FMCWRadarWidget()

        # ── ROS2 publisher (optional — no-op if rclpy unavailable) ────────────
        self._ros2_pub = FMCWRos2Publisher(publish_rd_map=_ROS2_RD_MAP) \
                         if _ENABLE_ROS2 else None

        # ── Debug draw interface (optional) ───────────────────────────────────
        self._draw = None
        try:
            from omni.debugdraw import _debugDraw
            self._draw = _debugDraw.acquire_debug_draw_interface()
        except Exception:
            pass   # debug draw not available — non-fatal

        # ── Timeline subscription (PLAY / TICK) ───────────────────────────────
        timeline = omni.timeline.get_timeline_interface()
        self._timeline_sub = timeline.get_timeline_event_stream().create_subscription_to_pop(
            self._on_timeline_event, name="fmcw_radar_tick"
        )

        # ── Multi-target tracker ───────────────────────────────────────────────
        self._tracker = RadarTracker(
            dt        = _TRACKER_DT,
            gate_dist = _TRACKER_GATE_DIST,
            r_pos     = _TRACKER_R_POS,
        )

        self._stage_ready  = False
        self._frame_count  = 0
        print("[fmcw.radar.sensor] Extension started. Press Play to begin.")

    # ── Timeline events ───────────────────────────────────────────────────────

    def _on_timeline_event(self, event):
        import omni.timeline

        if event.type == int(omni.timeline.TimelineEventType.PLAY):
            if not self._stage_ready:
                self._on_play()

        elif event.type == int(omni.timeline.TimelineEventType.CURRENT_TIME_TICKED):
            if self._stage_ready:
                self._tick()

        elif event.type == int(omni.timeline.TimelineEventType.STOP):
            self._stage_ready = False
            self._frame_count = 0
            self._tracker.reset()
            print("[fmcw.radar.sensor] Stopped.")

    def _on_play(self):
        """Called once when simulation starts — load USD mesh into Warp BVH."""
        stage = omni.usd.get_context().get_stage()
        if stage is None:
            print("[fmcw.radar.sensor] WARNING: No stage available.")
            return

        print("[fmcw.radar.sensor] Loading USD mesh prims into Warp BVH...")

        if _MULTI_RADAR and self._array is not None:
            face_infos = self._array.attach_to_stage(stage, _DEFAULT_MESH_PRIMS)
            if face_infos:
                self._stage_ready = True
                print(f"[fmcw.radar.sensor] Multi-radar ready — "
                      f"{self._array.n_sensors} sensors attached.")
            else:
                print("[fmcw.radar.sensor] WARNING: No prims loaded for array.")
        else:
            face_info = self._sensor.attach_to_stage(stage, _DEFAULT_MESH_PRIMS)
            if face_info:
                self._stage_ready = True
                # Register dynamic prims for per-tick BVH refit
                for dyn_path in _DYNAMIC_PRIMS:
                    self._sensor.mark_dynamic(dyn_path)
                print(f"[fmcw.radar.sensor] Ready — {len(face_info)} prims in BVH  "
                      f"({len(_DYNAMIC_PRIMS)} dynamic).")
            else:
                print(
                    "[fmcw.radar.sensor] WARNING: No prims loaded.\n"
                    "  Edit _DEFAULT_MESH_PRIMS in extension.py to match your scene."
                )

    # ── Per-frame tick ────────────────────────────────────────────────────────

    def _tick(self):
        if _MULTI_RADAR and self._array is not None:
            self._tick_array()
        else:
            self._tick_single()

    def _tick_single(self):
        t0 = time.perf_counter()
        try:
            # ── Dynamic BVH refit (moving prims) ──────────────────────────────
            if _DYNAMIC_PRIMS:
                stage = omni.usd.get_context().get_stage()
                self._sensor.update_dynamic_prims(stage)

            # ── Optional: update velocities for dynamic rigid bodies ──────────
            # Example (uncomment and adapt for your scene):
            #   from isaacsim.core.prims import RigidPrim
            #   car = RigidPrim("/World/car_01")
            #   v_world = car.get_linear_velocity()         # [3]
            #   sensor_fwd = np.array([1.0, 0.0, 0.0])     # sensor forward
            #   v_radial = float(np.dot(v_world, sensor_fwd))
            #   self._sensor.set_prim_velocity("/World/car_01", v_radial)

            # ── GPU radar frame ───────────────────────────────────────────────
            result = self._sensor.tick_gpu(self._sensor_pos, self._sensor_quat)

        except Exception as e:
            print(f"[fmcw.radar.sensor] Tick error: {e}")
            return

        frame_ms = (time.perf_counter() - t0) * 1000.0
        self._frame_count += 1

        dets    = result.get("detections",   [])
        doa     = result.get("doa_azimuths", [])
        n_hits  = result.get("n_hits", 0)
        rd_map  = result.get("rd_map", None)

        # ── Project detections to world frame for tracker ──────────────────────
        w_dets = _project_detections(
            dets, doa,
            self._sensor_pos.astype(np.float64),
            self._sensor_quat.astype(np.float64),
            "single",
        )

        # ── Tracker update ────────────────────────────────────────────────────
        confirmed_tracks = self._tracker.update(w_dets)

        # ── Debug print (every 30 frames) ─────────────────────────────────────
        if self._frame_count % 30 == 1:
            print(
                f"[FMCWRadar] frame={self._frame_count}  "
                f"hits={n_hits}  dets={len(dets)}  "
                f"tracks={len(confirmed_tracks)}  {frame_ms:.1f}ms"
            )
            for t in confirmed_tracks[:3]:
                print(f"  Track#{t.id}  pos=({t.pos[0]:.1f},{t.pos[1]:.1f})  "
                      f"vel=({t.vel_est[0]:+.2f},{t.vel_est[1]:+.2f}) m/s")

        # ── Update Range-Doppler widget ───────────────────────────────────────
        range_bins = result.get("range_bins", np.array([]))
        vel_bins   = result.get("vel_bins",   np.array([]))
        if rd_map is not None:
            self._widget.update(
                rd_map     = rd_map,
                range_bins = range_bins,
                vel_bins   = vel_bins,
                detections = dets,
                n_hits     = n_hits,
                frame_ms   = frame_ms,
            )

        # ── ROS2 publish ──────────────────────────────────────────────────────
        if self._ros2_pub is not None:
            self._ros2_pub.publish(
                detections = dets,
                rd_map     = rd_map,
                range_bins = range_bins,
                vel_bins   = vel_bins,
                sensor_pos = self._sensor_pos,
            )
            self._ros2_pub.spin_once()

        # ── Debug draw: ray hit points (green) ────────────────────────────────
        if self._draw is not None and n_hits > 0:
            self._draw_ray_hits(result)

    def _tick_array(self):
        """Per-frame tick for multi-sensor array mode."""
        t0 = time.perf_counter()
        try:
            array_result = self._array.tick_gpu()
        except Exception as e:
            print(f"[fmcw.radar.sensor] Array tick error: {e}")
            return

        frame_ms = (time.perf_counter() - t0) * 1000.0
        self._frame_count += 1

        merged = array_result.get("merged_detections", [])
        n_det  = array_result.get("total_detections",  0)

        # ── Tracker update (world-frame merged detections) ─────────────────────
        confirmed_tracks = self._tracker.update(merged)

        # ── Debug print (every 30 frames) ─────────────────────────────────────
        if self._frame_count % 30 == 1:
            print(
                f"[FMCWArray] frame={self._frame_count}  "
                f"sensors={array_result.get('n_sensors', 0)}  "
                f"merged_dets={n_det}  tracks={len(confirmed_tracks)}  {frame_ms:.1f}ms"
            )
            for t in confirmed_tracks[:4]:
                print(f"  Track#{t.id}  pos=({t.pos[0]:.1f},{t.pos[1]:.1f})  "
                      f"vel=({t.vel_est[0]:+.2f},{t.vel_est[1]:+.2f}) m/s")

        # ── Update widget using front-sensor RD map (if available) ────────────
        front = array_result.get("per_sensor", {}).get("front", {})
        rd_map = front.get("rd_map", None)
        if rd_map is not None:
            self._widget.update(
                rd_map     = rd_map,
                range_bins = front.get("range_bins", np.array([])),
                vel_bins   = front.get("vel_bins",   np.array([])),
                detections = front.get("detections", []),
                n_hits     = 0,
                frame_ms   = frame_ms,
            )

        # ── ROS2 publish (merged world-frame detections as PointCloud2) ────────
        if self._ros2_pub is not None:
            # Convert world-frame to PointCloud2-compatible format
            dets_ros = [(x, y, pwr, vel) for x, y, z, vel, pwr, _ in merged]
            self._ros2_pub.publish(
                detections = [(0.0, vel, pwr) for _, _, _, vel, pwr, _ in merged],
                rd_map     = rd_map,
                range_bins = front.get("range_bins", np.array([])),
                vel_bins   = front.get("vel_bins",   np.array([])),
                sensor_pos = self._sensor_pos,
            )
            self._ros2_pub.spin_once()

    def _draw_ray_hits(self, result):
        """Draw CFAR detection positions as green points in the 3D viewport."""
        try:
            dets = result.get("detections", [])
            if not dets:
                return
            sensor_fwd = np.array([1.0, 0.0, 0.0])   # +X forward
            for r_m, v_mps, pdb in dets[:32]:          # limit draw calls
                hit_pos = self._sensor_pos + r_m * sensor_fwd
                self._draw.draw_point(
                    hit_pos[0], hit_pos[1], hit_pos[2],
                    0xFF00FF00,   # RGBA: green
                    5.0,          # point size [px]
                )
        except Exception:
            pass   # debug draw failure is non-fatal

    # ── Shutdown ──────────────────────────────────────────────────────────────

    def on_shutdown(self):
        self._timeline_sub = None
        self._stage_ready  = False
        self._widget.destroy()
        self._widget = None
        self._sensor = None
        if self._array is not None:
            self._array.shutdown()
            self._array = None
        if self._ros2_pub is not None:
            self._ros2_pub.shutdown()
            self._ros2_pub = None
        print("[fmcw.radar.sensor] Shutdown complete.")
