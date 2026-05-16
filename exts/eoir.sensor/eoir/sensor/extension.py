"""
Isaac Sim Extension — EO/IR Dual-Modal Sensor
==============================================
omni.ext.IExt lifecycle:

  on_startup   : init Warp, build sensor + widget, subscribe to timeline,
                 start optional ROS2 publisher
  PLAY event   : load USD mesh prims into LWIR and VIS Warp BVHs
  TICK event   : run GPU EO/IR pipeline, update dual-panel widget, publish ROS2
  on_shutdown  : release GPU resources, destroy widget, shutdown ROS2 node

Configuration (edit the blocks below before enabling the extension):
  _THERMAL_PROPS  : {prim_path: (T_K, emissivity)} — LWIR material properties
  _VIS_PROPS      : {prim_path: albedo}              — VIS material properties
  _LWIR_POS/QUAT  : LWIR camera pose in world space
  _VIS_POS/QUAT   : VIS camera pose (offset from LWIR)
  _ENABLE_ROS2    : set True to publish /eoir/lwir and /eoir/vis
  _DYNAMIC_PRIMS  : prim paths that move each tick (BVH refitted per frame)
"""

import time
import numpy as np

import omni.ext
import omni.usd
import omni.timeline
import warp as wp

from .sensor_params      import LWIRSensorParams, VISSensorParams
from .eoir_sensor        import EOIRSensor
from .sensor_widget      import EOIRSensorWidget
from .ros2_publisher     import EOIRRos2Publisher


# ── Material configuration ────────────────────────────────────────────────────
# Edit prim_path keys to match your USD scene.

_THERMAL_PROPS = {
    # prim_path                 : (T_K,   emissivity)
    "/World/Ground":              (293.0,  0.95),
    "/World/Road":                (296.0,  0.94),
    "/World/Person_01":           (310.0,  0.98),   # body temp ~37°C
    "/World/Person_02":           (309.5,  0.98),
    "/World/Car_01":              (315.0,  0.89),   # engine heat
    "/World/Car_02":              (313.0,  0.90),
    "/World/Building":            (290.0,  0.93),
    "/World/Sky":                 (270.0,  0.85),
}

_VIS_PROPS = {
    # prim_path                 : albedo (0~1)
    "/World/Ground":              0.20,
    "/World/Road":                0.15,
    "/World/Person_01":           0.35,
    "/World/Person_02":           0.35,
    "/World/Car_01":              0.25,
    "/World/Car_02":              0.28,
    "/World/Building":            0.45,
    "/World/Sky":                 0.80,
}

# ── Sensor poses ──────────────────────────────────────────────────────────────

# LWIR camera position / orientation (world space)
_LWIR_POS  = np.array([0.0, 0.0, 0.5])       # [m]
_LWIR_QUAT = np.array([0.0, 0.0, 0.0, 1.0])  # identity → facing +X

# VIS camera: same orientation, +0.1 m vertical offset (dual-camera rig)
_VIS_POS   = np.array([0.0, 0.0, 0.6])
_VIS_QUAT  = np.array([0.0, 0.0, 0.0, 1.0])

# ── Options ───────────────────────────────────────────────────────────────────

_ENABLE_ROS2 = False   # set True to publish /eoir/lwir and /eoir/vis

# Kinematic prims — BVH refitted every tick for these paths
_DYNAMIC_PRIMS = [
    # "/World/Person_01",   # example: moving pedestrian
]


# ── Extension class ───────────────────────────────────────────────────────────

class EOIRSensorExtension(omni.ext.IExt):
    """
    EO/IR Dual-Modal Sensor Extension for NVIDIA Isaac Sim.

    Simulates a co-boresighted LWIR thermal imager (FLIR Boson 640)
    and visible-light camera (Sony IMX490) using physics-based radiance
    modelling and Warp GPU ray casting.
    """

    def on_startup(self, ext_id: str):
        print(f"[eoir.sensor] on_startup  ext_id={ext_id}")

        # ── Warp init ─────────────────────────────────────────────────────
        wp.init()

        # ── Sensor parameters ─────────────────────────────────────────────
        self._lwir_params = LWIRSensorParams()
        self._vis_params  = VISSensorParams()
        self._lwir_params.print_summary()
        self._vis_params.print_summary()

        # ── EO/IR sensor (GPU pipeline) ───────────────────────────────────
        self._sensor = EOIRSensor(self._lwir_params, self._vis_params)

        self._lwir_pos  = _LWIR_POS.copy()
        self._lwir_quat = _LWIR_QUAT.copy()
        self._vis_pos   = _VIS_POS.copy()
        self._vis_quat  = _VIS_QUAT.copy()

        # ── UI widget ─────────────────────────────────────────────────────
        self._widget = EOIRSensorWidget(self._lwir_params, self._vis_params)

        # ── ROS2 publisher (optional) ─────────────────────────────────────
        self._ros2_pub = EOIRRos2Publisher() if _ENABLE_ROS2 else None

        # ── Timeline subscription ─────────────────────────────────────────
        timeline = omni.timeline.get_timeline_interface()
        self._timeline_sub = timeline.get_timeline_event_stream().create_subscription_to_pop(
            self._on_timeline_event, name="eoir_sensor_tick"
        )

        self._stage_ready = False
        self._frame_count = 0
        print("[eoir.sensor] Extension started. Press Play to begin.")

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
            print("[eoir.sensor] Stopped.")

    def _on_play(self):
        """Called once when simulation starts — load USD meshes into Warp BVHs."""
        stage = omni.usd.get_context().get_stage()
        if stage is None:
            print("[eoir.sensor] WARNING: No stage available.")
            return

        print("[eoir.sensor] Loading USD mesh prims into Warp BVHs...")
        ok = self._sensor.attach_to_stage(stage, _THERMAL_PROPS, _VIS_PROPS)

        if ok:
            # Register dynamic prims for per-tick BVH refit
            for dyn_path in _DYNAMIC_PRIMS:
                self._sensor.mark_dynamic(dyn_path)
            self._stage_ready = True
            print(f"[eoir.sensor] Ready  ({len(_DYNAMIC_PRIMS)} dynamic prims).")
        else:
            print(
                "[eoir.sensor] WARNING: No geometry loaded.\n"
                "  Edit _THERMAL_PROPS / _VIS_PROPS in extension.py to match your scene."
            )

    # ── Per-frame tick ────────────────────────────────────────────────────────

    def _tick(self):
        t0 = time.perf_counter()
        try:
            # Refit BVH for moving prims
            if _DYNAMIC_PRIMS:
                stage = omni.usd.get_context().get_stage()
                self._sensor.update_dynamic_prims(stage)

            lwir_result, vis_result = self._sensor.tick(
                self._lwir_pos,  self._lwir_quat,
                self._vis_pos,   self._vis_quat,
            )
        except Exception as e:
            print(f"[eoir.sensor] Tick error: {e}")
            return

        frame_ms = (time.perf_counter() - t0) * 1000.0
        self._frame_count += 1

        # ── Debug print (every 30 frames) ─────────────────────────────────
        if self._frame_count % 30 == 1:
            T_min = lwir_result.get("T_min", 0.0)
            T_max = lwir_result.get("T_max", 0.0)
            snr   = vis_result.get("snr_db", 0.0)
            print(
                f"[EOIRSensor] frame={self._frame_count}  "
                f"LWIR T=[{T_min:.0f},{T_max:.0f}]K  "
                f"VIS SNR={snr:.1f}dB  {frame_ms:.1f}ms"
            )

        # ── Widget update ──────────────────────────────────────────────────
        self._widget.update(lwir_result, vis_result, frame_ms)

        # ── ROS2 publish ───────────────────────────────────────────────────
        if self._ros2_pub is not None:
            self._ros2_pub.publish(lwir_result, vis_result)
            self._ros2_pub.spin_once()

    # ── Shutdown ──────────────────────────────────────────────────────────────

    def on_shutdown(self):
        self._timeline_sub = None
        self._stage_ready  = False
        self._widget.destroy()
        self._widget  = None
        self._sensor  = None
        if self._ros2_pub is not None:
            self._ros2_pub.shutdown()
            self._ros2_pub = None
        print("[eoir.sensor] Shutdown complete.")
