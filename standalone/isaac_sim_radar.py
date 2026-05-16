"""
Isaac Sim Standalone - FMCW Radar with Warp Ray Casting
=========================================================
SimulationApp (headless) 으로 Isaac Sim 시작 후:
  1. 씬 생성: ground plane + 타겟 큐브 3개 (10m / 20m / 35m)
  2. USD Mesh -> warp.Mesh 변환 (BVH 빌드)
  3. 매 step 마다 FMCW 레이더 tick (Warp ray cast + IF synthesis + FFT)
  4. Range-Doppler map PNG 저장

Run (headless):
  isaac-sim-standalone-5.1.0/python.bat standalone/isaac_sim_radar.py

Run (with GUI):
  isaac-sim-standalone-5.1.0/python.bat standalone/isaac_sim_radar.py --gui
"""

import sys
import os
import argparse

# ── SimulationApp 은 반드시 가장 먼저 생성 ────────────────────────────────────
from isaacsim import SimulationApp

parser = argparse.ArgumentParser()
parser.add_argument("--gui", action="store_true", help="Show Isaac Sim window")
parser.add_argument("--steps", type=int, default=10, help="Simulation steps to run")
args, _ = parser.parse_known_args()

launch_config = {"headless": not args.gui}
if not args.gui:
    launch_config["renderer"] = "RasterizerOpenGL"   # headless 모드: rasterizer 사용
sim_app = SimulationApp(launch_config)

# ── 이후 Isaac Sim 모듈 import ────────────────────────────────────────────────
import numpy as np
import warp as wp
from pxr import UsdGeom, Gf, Vt

import omni.usd
from isaacsim.core.api import World
from isaacsim.core.api.objects import VisualCuboid, VisualSphere

# Extension 경로 추가 (fmcw 패키지)
_EXT_PATH = os.path.join(os.path.dirname(__file__), "..", "exts", "fmcw.radar.sensor")
if _EXT_PATH not in sys.path:
    sys.path.insert(0, _EXT_PATH)

from fmcw.radar.sensor.radar_params import FMCWRadarParams
from fmcw.radar.sensor.if_signal import IFSignalSynthesizer
from fmcw.radar.sensor.signal_processor import SignalProcessor
from fmcw.radar.sensor.ray_caster import WarpRayCaster


# ── Warp kernel: FOV ray direction 생성 ──────────────────────────────────────
@wp.kernel
def generate_rays_kernel(
    sensor_pos:  wp.vec3,
    sensor_rot:  wp.quat,
    fov_az_half: float,
    fov_el_half: float,
    n_az: int,
    n_el: int,
    ray_origins: wp.array(dtype=wp.vec3),
    ray_dirs:    wp.array(dtype=wp.vec3),
):
    tid = wp.tid()
    if tid >= n_az * n_el:
        return

    az_idx = tid % n_az
    el_idx = tid // n_az

    az = -fov_az_half + (float(az_idx) / float(n_az - 1)) * 2.0 * fov_az_half
    el = -fov_el_half + (float(el_idx) / float(n_el - 1)) * 2.0 * fov_el_half

    cos_el = wp.cos(el)
    local_dir = wp.vec3(wp.cos(az) * cos_el, wp.sin(az) * cos_el, wp.sin(el))
    world_dir = wp.quat_rotate(sensor_rot, local_dir)

    ray_origins[tid] = sensor_pos
    ray_dirs[tid] = world_dir


# ── Warp kernel: ray casting ─────────────────────────────────────────────────
@wp.kernel
def cast_rays_kernel(
    mesh:        wp.uint64,
    ray_origins: wp.array(dtype=wp.vec3),
    ray_dirs:    wp.array(dtype=wp.vec3),
    max_range:   float,
    n_rays:      int,
    hit_dist:    wp.array(dtype=float),
    hit_normal:  wp.array(dtype=wp.vec3),
    hit_amp:     wp.array(dtype=float),
):
    tid = wp.tid()
    if tid >= n_rays:
        return

    query = wp.mesh_query_ray(mesh, ray_origins[tid], ray_dirs[tid], max_range)

    if query.result:
        hit_dist[tid]  = query.t
        hit_normal[tid] = query.normal
        cos_theta = wp.dot(query.normal, -ray_dirs[tid])
        hit_amp[tid]   = wp.max(cos_theta, 0.0)
    else:
        hit_dist[tid]  = float(-1.0)
        hit_normal[tid] = wp.vec3(0.0, 0.0, 0.0)
        hit_amp[tid]   = float(0.0)


# ── USD Mesh -> warp.Mesh 변환 ────────────────────────────────────────────────
def build_warp_mesh_from_stage(stage, prim_paths: list):
    """
    여러 prim의 삼각형 mesh를 합쳐 단일 warp.Mesh 생성.
    USD quad face -> triangulate 처리 포함.
    """
    all_verts   = []
    all_indices = []
    vert_offset = 0

    for path in prim_paths:
        prim = stage.GetPrimAtPath(path)
        if not prim.IsValid():
            print(f"  [WarpMesh] prim not found: {path}")
            continue

        # World transform
        xform = UsdGeom.Xformable(prim)
        world_xform = xform.ComputeLocalToWorldTransform(0)

        mesh_prim = UsdGeom.Mesh(prim)
        pts   = mesh_prim.GetPointsAttr().Get()
        faces = mesh_prim.GetFaceVertexIndicesAttr().Get()
        counts = mesh_prim.GetFaceVertexCountsAttr().Get()

        if pts is None or faces is None:
            print(f"  [WarpMesh] no geometry at: {path}")
            continue

        # Apply world transform to vertices
        verts = np.array([[world_xform.Transform(Gf.Vec3d(p[0], p[1], p[2]))[i]
                           for i in range(3)] for p in pts], dtype=np.float32)
        all_verts.append(verts)

        # Triangulate (fan triangulation for convex polygons)
        faces_np  = np.array(faces, dtype=np.int32)
        counts_np = np.array(counts, dtype=np.int32)
        tris = []
        fi = 0
        for c in counts_np:
            if c == 3:
                tris.extend([faces_np[fi], faces_np[fi+1], faces_np[fi+2]])
            elif c == 4:  # quad -> 2 tris
                tris.extend([faces_np[fi], faces_np[fi+1], faces_np[fi+2]])
                tris.extend([faces_np[fi], faces_np[fi+2], faces_np[fi+3]])
            else:          # polygon fan
                for k in range(1, c - 1):
                    tris.extend([faces_np[fi], faces_np[fi+k], faces_np[fi+k+1]])
            fi += c

        indices = np.array(tris, dtype=np.int32) + vert_offset
        all_indices.append(indices)
        vert_offset += len(verts)
        print(f"  [WarpMesh] {path}: {len(verts)} verts, {len(tris)//3} tris")

    if not all_verts:
        return None

    verts_all   = np.concatenate(all_verts,   axis=0)
    indices_all = np.concatenate(all_indices, axis=0)

    wp_verts   = wp.array(verts_all,   dtype=wp.vec3)
    wp_indices = wp.array(indices_all, dtype=int)
    mesh = wp.Mesh(points=wp_verts, indices=wp_indices)
    print(f"  [WarpMesh] Total: {len(verts_all)} verts, {len(indices_all)//3} tris -> BVH ready")
    return mesh


def main():
    wp.init()

    params = FMCWRadarParams()
    params.print_summary()

    # ── 씬 구성 ───────────────────────────────────────────────────────────────
    world = World(stage_units_in_meters=1.0)
    world.scene.add_default_ground_plane()

    # 타겟 큐브: 센서(원점) 기준 X축 방향으로 10m / 20m / 35m
    targets_info = [
        ("/World/target_10m", np.array([10.0, 0.0, 1.0]), 1.0, "10m"),
        ("/World/target_20m", np.array([20.0, 1.0, 1.0]), 1.5, "20m"),
        ("/World/target_35m", np.array([35.0,-1.0, 0.5]), 0.8, "35m"),
    ]
    for path, pos, size, label in targets_info:
        world.scene.add(VisualCuboid(
            prim_path=path, name=label,
            position=pos, size=size,
            color=np.array([1.0, 0.3, 0.0]),
        ))
        print(f"  Target [{label}]: pos={pos}")

    # Sensor 위치 표시용 sphere
    world.scene.add(VisualSphere(
        prim_path="/World/sensor", name="sensor_marker",
        position=np.array([0.0, 0.0, 0.5]),
        radius=0.15,
        color=np.array([0.0, 1.0, 0.0]),
    ))

    world.reset()

    # ── Warp Mesh 빌드 (2 step 후 geometry 확정) ──────────────────────────────
    for _ in range(2):
        world.step(render=args.gui)

    stage = omni.usd.get_context().get_stage()
    mesh_prim_paths = [
        "/World/defaultGroundPlane/Plane",   # 지면
        "/World/target_10m",
        "/World/target_20m",
        "/World/target_35m",
    ]
    print("\nBuilding Warp BVH mesh...")
    warp_mesh = build_warp_mesh_from_stage(stage, mesh_prim_paths)
    if warp_mesh is None:
        print("[ERROR] Failed to build Warp mesh. Exiting.")
        sim_app.close()
        return

    # ── GPU arrays ───────────────────────────────────────────────────────────
    n_rays = params.n_rays_az * params.n_rays_el
    ray_origins = wp.zeros(n_rays, dtype=wp.vec3)
    ray_dirs    = wp.zeros(n_rays, dtype=wp.vec3)
    hit_dist    = wp.zeros(n_rays, dtype=float)
    hit_normal  = wp.zeros(n_rays, dtype=wp.vec3)
    hit_amp     = wp.zeros(n_rays, dtype=float)

    # ── 센서 pose ────────────────────────────────────────────────────────────
    sensor_pos_np  = np.array([0.0, 0.0, 0.5])           # 원점 (0.5m 높이)
    sensor_quat_np = np.array([0.0, 0.0, 0.0, 1.0])      # X축 방향 forward
    sensor_pos  = wp.vec3(0.0, 0.0, 0.5)
    sensor_quat = wp.quat(0.0, 0.0, 0.0, 1.0)

    fov_az_half = float(np.deg2rad(params.fov_azimuth_deg  / 2.0))
    fov_el_half = float(np.deg2rad(params.fov_elevation_deg / 2.0))

    if_synth  = IFSignalSynthesizer(params)
    processor = SignalProcessor(params)

    # ── Simulation loop ───────────────────────────────────────────────────────
    print(f"\n=== Running {args.steps} simulation steps ===")
    all_detections = []

    for step in range(args.steps):
        world.step(render=args.gui)

        # 1. Ray generation
        wp.launch(generate_rays_kernel, dim=n_rays,
                  inputs=[sensor_pos, sensor_quat,
                          fov_az_half, fov_el_half,
                          params.n_rays_az, params.n_rays_el,
                          ray_origins, ray_dirs])

        # 2. Ray casting (Warp BVH)
        wp.launch(cast_rays_kernel, dim=n_rays,
                  inputs=[warp_mesh.id, ray_origins, ray_dirs,
                          params.max_range, n_rays,
                          hit_dist, hit_normal, hit_amp])
        wp.synchronize()

        dist_np = hit_dist.numpy()
        amp_np  = hit_amp.numpy()

        n_hits = int(np.sum(dist_np > 0))

        # 3. IF synthesis
        adc = if_synth.synthesize(dist_np, amp_np)

        # 4. Range-Doppler processing
        result = processor.process(adc)
        dets   = result["detections"]
        all_detections.append(dets)

        print(f"  step {step+1:3d}: {n_hits:4d} ray hits | {len(dets):3d} detections")
        if dets and step == 0:
            top5 = sorted(dets, key=lambda x: -x[2])[:5]
            for r_m, v_mps, pdb in top5:
                print(f"           R={r_m:.2f}m  V={v_mps:+.2f}m/s  P={pdb:.1f}dB")

    # ── Range-Doppler Map 저장 (마지막 frame) ─────────────────────────────────
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        rd_map = result["rd_map"]
        r_bins = result["range_bins"]
        v_bins = result["vel_bins"]

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # Range-Doppler map
        ax = axes[0]
        im = ax.imshow(
            rd_map,
            extent=[r_bins[0], r_bins[-1], v_bins[-1], v_bins[0]],
            aspect="auto", cmap="jet",
            vmin=np.percentile(rd_map, 10),
            vmax=np.percentile(rd_map, 99),
        )
        plt.colorbar(im, ax=ax, label="Power [dB]")
        if dets:
            det_r = [d[0] for d in dets]
            det_v = [d[1] for d in dets]
            ax.scatter(det_r, det_v, c="white", s=8, alpha=0.5, label="CFAR detections")
            ax.legend(loc="upper right", fontsize=8)
        ax.set_xlabel("Range [m]")
        ax.set_ylabel("Velocity [m/s]")
        ax.set_title("Range-Doppler Map (Warp ray cast)")
        # Mark expected targets
        for _, pos, _, label in targets_info:
            ax.axvline(pos[0], color="cyan", linestyle="--", linewidth=1, alpha=0.7)
            ax.text(pos[0]+0.3, v_bins[-1]*0.8, label, color="cyan", fontsize=8)

        # Range profile (zero-Doppler slice)
        ax2 = axes[1]
        zero_dop_idx = len(v_bins) // 2
        ax2.plot(r_bins, rd_map[zero_dop_idx], lw=1.2, color="royalblue")
        ax2.set_xlabel("Range [m]")
        ax2.set_ylabel("Power [dB]")
        ax2.set_title("Range Profile (zero-Doppler slice)")
        ax2.grid(True, alpha=0.3)
        for _, pos, _, label in targets_info:
            ax2.axvline(pos[0], color="red", linestyle="--", linewidth=1)
            ax2.text(pos[0]+0.2, ax2.get_ylim()[0], label, color="red", fontsize=8)

        out_path = os.path.join(os.path.dirname(__file__), "rd_map_warp.png")
        plt.tight_layout()
        plt.savefig(out_path, dpi=150, bbox_inches="tight")
        print(f"\nRange-Doppler map saved: {out_path}")
    except Exception as e:
        print(f"[Plot] Error: {e}")

    # ── Summary ───────────────────────────────────────────────────────────────
    print("\n=== Detection Summary ===")
    print(f"Expected targets: 10m / 20m / 35m")
    last_dets = sorted(all_detections[-1], key=lambda x: -x[2])[:10]
    for r_m, v_mps, pdb in last_dets:
        print(f"  R={r_m:6.2f}m  V={v_mps:+6.3f}m/s  P={pdb:.1f}dB")

    sim_app.close()


if __name__ == "__main__":
    main()
