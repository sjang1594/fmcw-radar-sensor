"""
Phase 14 -- Isaac Sim Test Scene Setup
========================================
Run this script from Isaac Sim's Script Editor (Window > Script Editor)
AFTER enabling the eoir.sensor extension.

What it does:
  1. Creates a simple USD stage with 8 box prims matching _THERMAL_PROPS
  2. Positions them in a scene the LWIR/VIS cameras can see
  3. Registers the extension (if not already active)
  4. Plays the simulation for 60 frames and prints timing stats

Expected result:
  - LWIR widget: Person prims bright (310 K), Car prims bright-yellow (315 K),
                 Ground/Road dark (293-296 K)
  - VIS widget:  Person brighter (albedo 0.35), Road darkest (0.15)
  - Frame time:  < 10 ms (target for RTX 4090 at 640x512 LWIR + 640x360 VIS)

Layout (top view, sensor at origin, looking +X):
                      Building (30m)
       Person_01  Car_01  Car_02  Person_02
       (5m)       (8m)    (10m)   (12m)
  ====== Road (ground plane, z=0) ======
                   [Sensor]  (x=0)
"""

import numpy as np

# ── Imports (available inside Isaac Sim Python) ───────────────────────────────
import omni.usd
import omni.timeline
from pxr import UsdGeom, Gf, Sdf, UsdPhysics

# ── Helper: create a box mesh prim ───────────────────────────────────────────

def _make_box(stage, path: str,
              center: tuple, size: tuple,
              rotate_y_deg: float = 0.0):
    """
    Create a triangulated box mesh at `path`.
    center: (x, y, z) world position [m]
    size:   (w, d, h) full extents [m]
    """
    xform = UsdGeom.Xform.Define(stage, path)
    xform.AddTranslateOp().Set(Gf.Vec3d(*center))
    if abs(rotate_y_deg) > 0.01:
        xform.AddRotateYOp().Set(float(rotate_y_deg))

    mesh_path = path + "/Mesh"
    mesh = UsdGeom.Mesh.Define(stage, mesh_path)

    w, d, h = [s / 2.0 for s in size]
    # 8 box vertices
    pts = [
        Gf.Vec3f(-w, -d, 0),   Gf.Vec3f( w, -d, 0),
        Gf.Vec3f( w,  d, 0),   Gf.Vec3f(-w,  d, 0),
        Gf.Vec3f(-w, -d, h*2), Gf.Vec3f( w, -d, h*2),
        Gf.Vec3f( w,  d, h*2), Gf.Vec3f(-w,  d, h*2),
    ]
    # 12 triangles (2 per face, 6 faces)
    tris = [
        0,1,2, 0,2,3,   # bottom
        4,5,6, 4,6,7,   # top
        0,1,5, 0,5,4,   # front
        2,3,7, 2,7,6,   # back
        0,3,7, 0,7,4,   # left
        1,2,6, 1,6,5,   # right
    ]
    mesh.GetPointsAttr().Set(pts)
    mesh.GetFaceVertexIndicesAttr().Set(tris)
    mesh.GetFaceVertexCountsAttr().Set([3] * 12)
    return mesh_path


def _make_ground(stage, path: str, half_size: float = 50.0):
    """Create a large flat ground plane (2 triangles)."""
    mesh = UsdGeom.Mesh.Define(stage, path)
    s = half_size
    pts  = [Gf.Vec3f(-s, -s, 0), Gf.Vec3f(s, -s, 0),
            Gf.Vec3f(s,  s, 0), Gf.Vec3f(-s,  s, 0)]
    tris = [0, 1, 2, 0, 2, 3]
    mesh.GetPointsAttr().Set(pts)
    mesh.GetFaceVertexIndicesAttr().Set(tris)
    mesh.GetFaceVertexCountsAttr().Set([3, 3])
    return path


# ── Scene creation ────────────────────────────────────────────────────────────

def create_test_scene():
    """
    Create the USD test scene and configure the EO/IR extension prims.
    Call once before pressing Play.
    """
    ctx   = omni.usd.get_context()
    stage = ctx.get_stage()
    if stage is None:
        print("[EOIRTest] ERROR: No stage. Create a new stage first.")
        return

    print("[EOIRTest] Creating test scene...")

    # ── Ground plane ──────────────────────────────────────────────────────
    _make_ground(stage, "/World/Ground")
    _make_ground(stage, "/World/Road")
    # Road slightly above ground for z-fighting avoidance
    r = UsdGeom.Xform.Define(stage, "/World/Road")
    r.AddTranslateOp().Set(Gf.Vec3d(10.0, 0.0, 0.001))

    # ── Pedestrians (1.8 m tall, 0.5 m wide) ─────────────────────────────
    _make_box(stage, "/World/Person_01",
              center=(5.0,  -1.5, 0.0), size=(0.5, 0.5, 1.8))
    _make_box(stage, "/World/Person_02",
              center=(12.0,  1.0, 0.0), size=(0.5, 0.5, 1.8))

    # ── Cars (4.5 m long, 1.8 m wide, 1.5 m tall) ─────────────────────────
    _make_box(stage, "/World/Car_01",
              center=(8.0,  1.5, 0.0), size=(4.5, 1.8, 1.5))
    _make_box(stage, "/World/Car_02",
              center=(10.0, -2.0, 0.0), size=(4.5, 1.8, 1.5), rotate_y_deg=15.0)

    # ── Building (10 m x 8 m x 12 m) ─────────────────────────────────────
    _make_box(stage, "/World/Building",
              center=(30.0, 0.0, 0.0), size=(10.0, 8.0, 12.0))

    # ── Sky dome placeholder (large sphere at 200 m) ──────────────────────
    # (simple sphere — extension handles miss rays as sky internally)
    sky = UsdGeom.Sphere.Define(stage, "/World/Sky")
    sky.GetRadiusAttr().Set(200.0)
    UsdGeom.Xformable(sky.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(0, 0, 0))

    print("[EOIRTest] Scene created:")
    prims = ["/World/Ground", "/World/Road",
             "/World/Person_01", "/World/Person_02",
             "/World/Car_01", "/World/Car_02",
             "/World/Building", "/World/Sky"]
    for p in prims:
        prim = stage.GetPrimAtPath(p)
        print(f"  {'OK' if prim.IsValid() else 'MISSING':6s}  {p}")

    return stage


# ── Extension verification ────────────────────────────────────────────────────

def verify_extension():
    """Check that eoir.sensor extension is enabled."""
    try:
        import omni.kit.app
        manager = omni.kit.app.get_app().get_extension_manager()
        enabled = manager.is_extension_enabled("eoir.sensor")
        if enabled:
            print("[EOIRTest] Extension 'eoir.sensor' is ENABLED.")
        else:
            print("[EOIRTest] WARNING: Extension 'eoir.sensor' is NOT enabled.")
            print("  Enable it via: Extensions > search 'eoir' > Enable")
        return enabled
    except Exception as e:
        print(f"[EOIRTest] Could not check extension status: {e}")
        return False


# ── Timing harness ────────────────────────────────────────────────────────────

def run_timing_test(n_frames: int = 60):
    """
    Play simulation for n_frames, collect tick timings from the extension,
    and print a summary. The extension logs timing every 30 frames.

    This function just triggers Play and waits. Timing output appears in
    the Isaac Sim console as:
        [EOIRSensor] frame=N  LWIR T=[min,max]K  VIS SNR=Xdb  Y.Yms
    """
    import time
    timeline = omni.timeline.get_timeline_interface()

    print(f"\n[EOIRTest] Starting simulation for {n_frames} frames...")
    print("  Watch the EO/IR Dual-Modal Sensor widget and the console output.")
    timeline.play()

    # Wait for simulation to run
    frame_dt = 1.0 / 60.0
    time.sleep(n_frames * frame_dt + 1.0)

    timeline.stop()
    print("[EOIRTest] Simulation stopped.")
    print("  Expected console pattern:")
    print("    [EOIRSensor] frame=1  LWIR T=[292,315]K  VIS SNR=~35dB  <10ms")


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("EO/IR Isaac Sim Scene Setup (Phase 14)")
    print("=" * 60)

    verify_extension()
    create_test_scene()

    print("\n[EOIRTest] Setup complete.")
    print("  Next steps:")
    print("  1. Enable 'eoir.sensor' extension if not already active")
    print("  2. Press Play in Isaac Sim (or call run_timing_test())")
    print("  3. Observe the EO/IR Dual-Modal Sensor widget")
    print("  4. Check console for: [EOIRSensor] frame=30 ...")
    print("\n  To run timing test automatically:")
    print("    run_timing_test(n_frames=60)")


main()
