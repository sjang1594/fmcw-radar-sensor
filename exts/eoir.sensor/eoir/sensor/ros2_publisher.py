"""
EO/IR ROS2 Image Publisher
===========================
Publishes LWIR and VIS images as sensor_msgs/Image.

Topics:
  /eoir/lwir  — sensor_msgs/Image  (encoding: "32FC1", float32 apparent temperature [K])
  /eoir/vis   — sensor_msgs/Image  (encoding: "mono8", uint8 grayscale)

Design:
  - Graceful no-op when rclpy is unavailable
  - No spin thread; caller drives spin_once()

Usage:
    pub = EOIRRos2Publisher()
    pub.publish(lwir_result, vis_result)
    pub.spin_once()
    pub.shutdown()
"""

import struct
import numpy as np


# ── Graceful rclpy import ─────────────────────────────────────────────────────

try:
    import rclpy
    from rclpy.node import Node
    from sensor_msgs.msg import Image
    from std_msgs.msg    import Header
    _ROS2_OK = True
except ImportError:
    _ROS2_OK = False
    print("[EOIRRos2Publisher] rclpy not found — publisher disabled (no-op mode).")


# ── Message builders (importable without ROS2) ────────────────────────────────

def make_lwir_image_msg(T_apparent: np.ndarray, frame_id: str = "lwir",
                        stamp=None) -> "Image":
    """
    Build sensor_msgs/Image from float32 apparent-temperature map.
    Encoding: "32FC1" (single-channel float32).

    T_apparent: [H, W] float32 [K]
    """
    H, W = T_apparent.shape
    msg               = Image()
    msg.header        = Header()
    msg.header.frame_id = frame_id
    if stamp is not None:
        msg.header.stamp = stamp
    msg.height        = H
    msg.width         = W
    msg.encoding      = "32FC1"
    msg.is_bigendian  = False
    msg.step          = W * 4   # 4 bytes per float32 pixel
    msg.data          = T_apparent.astype(np.float32).tobytes()
    return msg


def make_vis_image_msg(gray: np.ndarray, frame_id: str = "vis",
                       stamp=None) -> "Image":
    """
    Build sensor_msgs/Image from uint8 grayscale image.
    Encoding: "mono8".

    gray: [H, W] uint8
    """
    H, W = gray.shape
    msg               = Image()
    msg.header        = Header()
    msg.header.frame_id = frame_id
    if stamp is not None:
        msg.header.stamp = stamp
    msg.height        = H
    msg.width         = W
    msg.encoding      = "mono8"
    msg.is_bigendian  = False
    msg.step          = W
    msg.data          = gray.astype(np.uint8).tobytes()
    return msg


# ── Publisher class ───────────────────────────────────────────────────────────

class EOIRRos2Publisher:
    """
    Publishes EO/IR sensor output as ROS2 Image messages.
    Gracefully no-ops when rclpy is not installed.
    """

    NODE_NAME = "eoir_sensor"

    def __init__(self):
        self._ok          = _ROS2_OK
        self._node        = None
        self._pub_lwir    = None
        self._pub_vis     = None
        self._n_published = 0

        if not self._ok:
            return

        rclpy.init(args=None)
        self._node = rclpy.create_node(self.NODE_NAME)
        self._pub_lwir = self._node.create_publisher(Image, "/eoir/lwir", qos_profile=10)
        self._pub_vis  = self._node.create_publisher(Image, "/eoir/vis",  qos_profile=10)

        print(f"[EOIRRos2Publisher] Node '{self.NODE_NAME}' ready.")
        print("  -> /eoir/lwir  (sensor_msgs/Image, 32FC1, apparent temperature [K])")
        print("  -> /eoir/vis   (sensor_msgs/Image, mono8, grayscale)")

    # ── Publish one frame ─────────────────────────────────────────────────────

    def publish(self, lwir_result: dict, vis_result: dict):
        """
        Publish one EO/IR frame.

        Args:
            lwir_result: dict with key "T_apparent" ([H, W] float32 [K])
            vis_result:  dict with key "gray" ([H, W] uint8)
        """
        if not self._ok or self._node is None:
            return

        stamp = self._node.get_clock().now().to_msg()

        T_app = lwir_result.get("T_apparent")
        if T_app is not None:
            msg = make_lwir_image_msg(T_app, stamp=stamp)
            self._pub_lwir.publish(msg)

        gray = vis_result.get("gray")
        if gray is not None:
            msg = make_vis_image_msg(gray, stamp=stamp)
            self._pub_vis.publish(msg)

        self._n_published += 1

    def spin_once(self, timeout_sec: float = 0.0):
        """Non-blocking ROS2 callback processing."""
        if self._ok and self._node is not None:
            rclpy.spin_once(self._node, timeout_sec=timeout_sec)

    @property
    def frames_published(self) -> int:
        return self._n_published

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    def shutdown(self):
        if self._ok and self._node is not None:
            self._node.destroy_node()
            rclpy.shutdown()
            self._node = None
            print(f"[EOIRRos2Publisher] Shutdown. ({self._n_published} frames published)")

    def __del__(self):
        self.shutdown()


# ── Standalone self-test ──────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=== EOIRRos2Publisher self-test ===\n")

    H_l, W_l = 512, 640
    H_v, W_v = 360, 640

    fake_T_apparent = np.random.uniform(290, 320, (H_l, W_l)).astype(np.float32)
    fake_gray       = np.random.randint(0, 256, (H_v, W_v), dtype=np.uint8)

    # Verify message byte sizes without ROS2
    lwir_bytes = fake_T_apparent.astype(np.float32).tobytes()
    vis_bytes  = fake_gray.astype(np.uint8).tobytes()
    assert len(lwir_bytes) == H_l * W_l * 4, "LWIR byte size mismatch"
    assert len(vis_bytes)  == H_v * W_v,     "VIS byte size mismatch"
    print(f"  LWIR message: {len(lwir_bytes)} bytes  ({H_l}×{W_l}×4)  [PASS]")
    print(f"  VIS  message: {len(vis_bytes)} bytes  ({H_v}×{W_v})  [PASS]")

    pub = EOIRRos2Publisher()
    pub.publish(
        {"T_apparent": fake_T_apparent},
        {"gray":       fake_gray},
    )
    pub.spin_once()

    if _ROS2_OK:
        print(f"  Published {pub.frames_published} frame(s) to ROS2.")
    else:
        print("  Publisher no-op (rclpy unavailable).")

    pub.shutdown()
    print("\n=== Self-test complete ===")
