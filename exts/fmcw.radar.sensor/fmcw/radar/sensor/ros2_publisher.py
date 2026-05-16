"""
FMCW Radar Phase 5 — ROS2 Publisher
=====================================
Publishes radar detections and (optionally) the Range-Doppler map as ROS2 msgs.

Topics:
  /fmcw_radar/detections  — sensor_msgs/PointCloud2
                            Fields: x, y, z [m], intensity [dB], velocity [m/s]
  /fmcw_radar/rd_map      — std_msgs/Float32MultiArray  [N_dop × N_rng, dB]

Design:
  - Graceful no-op when rclpy is not available (no ImportError crash)
  - Thin wrapper — no spin thread; caller drives spin_once() if needed
  - sensor forward = +X; azimuth not estimated in Phase 5 (y = z = 0)

Usage (Isaac Sim extension):
  from fmcw.radar.sensor.ros2_publisher import FMCWRos2Publisher

  pub = FMCWRos2Publisher()
  # in _tick():
  pub.publish(detections, rd_map=rd_map, range_bins=range_bins,
              vel_bins=vel_bins, sensor_pos=sensor_pos)
  pub.spin_once()
  # on shutdown:
  pub.shutdown()

Standalone test (no ROS2 required):
  python -m fmcw.radar.sensor.ros2_publisher
"""

import struct
import numpy as np


# ── Graceful rclpy import ─────────────────────────────────────────────────────

try:
    import rclpy
    from rclpy.node import Node
    from sensor_msgs.msg import PointCloud2, PointField
    from std_msgs.msg    import Float32MultiArray, MultiArrayDimension, Header
    _ROS2_OK = True
except ImportError:
    _ROS2_OK = False
    print("[FMCWRos2Publisher] rclpy not found — publisher disabled (no-op mode).")


# ── Message builders (importable without ROS2) ────────────────────────────────

def build_pointcloud2(
    detections: list,          # [(range_m, vel_mps, power_db), ...]
    sensor_pos: np.ndarray,    # [3] world position [m]
    frame_id:   str = "radar",
    stamp                    = None,
) -> bytes:
    """
    Serialise detections into a flat binary buffer matching PointCloud2 layout.
    Each point: x, y, z, intensity, velocity  (5 × float32 = 20 bytes).

    Sensor-frame convention (Phase 5):
      x = sensor_pos[0] + range_m   (forward)
      y = sensor_pos[1]             (no azimuth yet)
      z = sensor_pos[2]
      intensity = power_db
      velocity  = vel_mps
    """
    buf = bytearray()
    for r_m, v_mps, p_db in detections:
        x = float(sensor_pos[0]) + r_m
        y = float(sensor_pos[1])
        z = float(sensor_pos[2])
        buf += struct.pack("5f", x, y, z, p_db, v_mps)
    return bytes(buf)


def make_pointcloud2_msg(
    detections: list,
    sensor_pos: np.ndarray,
    frame_id:   str = "radar",
    stamp                   = None,
) -> "PointCloud2":
    """Build sensor_msgs/PointCloud2 from CFAR detection list."""
    POINT_STEP = 20   # 5 × float32
    fields = [
        PointField(name="x",        offset=0,  datatype=PointField.FLOAT32, count=1),
        PointField(name="y",        offset=4,  datatype=PointField.FLOAT32, count=1),
        PointField(name="z",        offset=8,  datatype=PointField.FLOAT32, count=1),
        PointField(name="intensity",offset=12, datatype=PointField.FLOAT32, count=1),
        PointField(name="velocity", offset=16, datatype=PointField.FLOAT32, count=1),
    ]
    data = build_pointcloud2(detections, sensor_pos)

    msg               = PointCloud2()
    msg.header        = Header()
    msg.header.frame_id = frame_id
    if stamp is not None:
        msg.header.stamp = stamp
    msg.height        = 1
    msg.width         = len(detections)
    msg.fields        = fields
    msg.is_bigendian  = False
    msg.point_step    = POINT_STEP
    msg.row_step      = POINT_STEP * len(detections)
    msg.data          = data
    msg.is_dense      = True
    return msg


def make_rd_multiarray_msg(
    rd_map:     np.ndarray,   # [N_dop, N_rng] float32 dB
    range_bins: np.ndarray,   # [N_rng] float32 m
    vel_bins:   np.ndarray,   # [N_dop] float32 m/s
) -> "Float32MultiArray":
    """Pack Range-Doppler map into std_msgs/Float32MultiArray (row-major)."""
    n_dop, n_rng = rd_map.shape
    msg = Float32MultiArray()
    msg.layout.dim = [
        MultiArrayDimension(label="doppler", size=n_dop, stride=n_dop * n_rng),
        MultiArrayDimension(label="range",   size=n_rng, stride=n_rng),
    ]
    msg.data = rd_map.astype(np.float32).flatten().tolist()
    return msg


# ── Publisher class ───────────────────────────────────────────────────────────

class FMCWRos2Publisher:
    """
    Publishes FMCW radar output as ROS2 messages.

    Gracefully no-ops when rclpy is not installed — safe to instantiate
    in any environment (standalone, Isaac Sim without ROS2).
    """

    NODE_NAME = "fmcw_radar_sensor"

    def __init__(self, publish_rd_map: bool = False):
        """
        Args:
            publish_rd_map: Also publish /fmcw_radar/rd_map (Float32MultiArray).
                            Adds ~2 MB/frame at default resolution — disable
                            for bandwidth-constrained setups.
        """
        self._ok         = _ROS2_OK
        self._node       = None
        self._pub_dets   = None
        self._pub_rd     = None
        self._publish_rd = publish_rd_map
        self._n_published = 0

        if not self._ok:
            return

        rclpy.init(args=None)
        self._node = rclpy.create_node(self.NODE_NAME)
        self._pub_dets = self._node.create_publisher(
            PointCloud2, "/fmcw_radar/detections", qos_profile=10
        )
        if publish_rd_map:
            self._pub_rd = self._node.create_publisher(
                Float32MultiArray, "/fmcw_radar/rd_map", qos_profile=10
            )

        print(f"[FMCWRos2Publisher] Node '{self.NODE_NAME}' ready.")
        print(f"  -> /fmcw_radar/detections  (PointCloud2, 5×float32/pt)")
        if publish_rd_map:
            print(f"  -> /fmcw_radar/rd_map      (Float32MultiArray)")

    # ── Publish one frame ─────────────────────────────────────────────────────

    def publish(
        self,
        detections:  list,
        rd_map:      np.ndarray = None,
        range_bins:  np.ndarray = None,
        vel_bins:    np.ndarray = None,
        sensor_pos:  np.ndarray = None,
    ):
        """
        Publish one radar frame.

        Args:
            detections : [(range_m, vel_mps, power_db), ...]
            rd_map     : [N_dop, N_rng] float32 dB  — required if publish_rd_map=True
            range_bins : [N_rng] float32 m
            vel_bins   : [N_dop] float32 m/s
            sensor_pos : [3] world position (default [0, 0, 0])
        """
        if not self._ok or self._node is None:
            return

        pos   = sensor_pos if sensor_pos is not None else np.zeros(3, dtype=np.float32)
        stamp = self._node.get_clock().now().to_msg()

        # Detections -> PointCloud2
        pc2 = make_pointcloud2_msg(detections, pos, stamp=stamp)
        self._pub_dets.publish(pc2)

        # Range-Doppler map (optional)
        if self._publish_rd and self._pub_rd is not None and rd_map is not None:
            rd_msg = make_rd_multiarray_msg(rd_map, range_bins, vel_bins)
            self._pub_rd.publish(rd_msg)

        self._n_published += 1

    def spin_once(self, timeout_sec: float = 0.0):
        """Non-blocking callback processing — call from extension tick."""
        if self._ok and self._node is not None:
            rclpy.spin_once(self._node, timeout_sec=timeout_sec)

    @property
    def frames_published(self) -> int:
        return self._n_published

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    def shutdown(self):
        """Destroy ROS2 node and call rclpy.shutdown()."""
        if self._ok and self._node is not None:
            self._node.destroy_node()
            rclpy.shutdown()
            self._node = None
            print(f"[FMCWRos2Publisher] Shutdown. "
                  f"({self._n_published} frames published)")

    def __del__(self):
        self.shutdown()


# ── Standalone self-test ──────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=== FMCWRos2Publisher self-test ===\n")

    # Test binary builder without ROS2
    fake_dets = [
        (10.5,  5.0, 42.3),
        (22.1, -3.0, 38.1),
        (35.0,  0.0, 28.7),
    ]
    fake_pos = np.array([0.0, 0.0, 0.5], dtype=np.float32)

    buf = build_pointcloud2(fake_dets, fake_pos)
    assert len(buf) == len(fake_dets) * 20, "Expected 20 bytes per point"
    print(f"  build_pointcloud2: {len(buf)} bytes for {len(fake_dets)} points  [PASS]")

    # Verify first point unpacked correctly
    x, y, z, intensity, velocity = struct.unpack("5f", buf[:20])
    expected_x = fake_pos[0] + fake_dets[0][0]   # 0.0 + 10.5 = 10.5
    assert abs(x - expected_x) < 1e-5, f"x mismatch: {x} vs {expected_x}"
    print(f"  First point: x={x:.2f}m  v={velocity:.2f}m/s  P={intensity:.1f}dB  [PASS]")

    # Publisher (will no-op if rclpy not available)
    print()
    pub = FMCWRos2Publisher(publish_rd_map=False)
    pub.publish(fake_dets, sensor_pos=fake_pos)
    pub.spin_once()

    if _ROS2_OK:
        print(f"  Published {pub.frames_published} frame(s) to ROS2.")
    else:
        print("  Publisher no-op (rclpy unavailable).")

    pub.shutdown()
    print("\n=== Self-test complete ===")
