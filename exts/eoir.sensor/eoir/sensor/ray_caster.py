"""
EO/IR Ray Caster (Pinhole Camera)
==================================
Warp-based GPU ray caster for EO/IR sensors.  Uses a pinhole camera model
instead of the spherical FOV grid used by the FMCW radar.

Pipeline:
  1. Sensor pose → per-pixel ray directions via pinhole projection
  2. warp.mesh_query_ray() → hit distance, face index, normal
  3. Returns raw Warp arrays for downstream radiance processing

Dynamic BVH support (inherited from FMCW radar ray_caster.py):
  mark_dynamic(prim_path)     — flag a prim as kinematic
  update_dynamic_prims(stage) — re-transform marked prims, refit BVH
"""

import numpy as np
import warp as wp


# ── Warp kernel: pinhole camera ray generation ────────────────────────────────

@wp.kernel
def generate_pinhole_rays_kernel(
    sensor_pos:  wp.vec3,
    sensor_rot:  wp.quat,       # sensor orientation in world space
    fx:          float,
    fy:          float,
    cx:          float,
    cy:          float,
    width:       int,
    height:      int,
    ray_origins: wp.array(dtype=wp.vec3),
    ray_dirs:    wp.array(dtype=wp.vec3),
):
    """
    One thread per pixel.
    tid = v * width + u   (row-major)

    local_dir = normalize([(u - cx) / fx,  (v - cy) / fy,  1.0])
    world_dir = quat_rotate(sensor_rot, local_dir)
    """
    tid = wp.tid()
    if tid >= width * height:
        return

    u = tid % width
    v = tid // width

    # Pinhole back-projection (camera coords: x=right, y=down, z=forward)
    dx = (float(u) - cx) / fx
    dy = (float(v) - cy) / fy
    dz = float(1.0)

    # Normalise
    inv_len = float(1.0) / wp.sqrt(dx * dx + dy * dy + dz * dz)
    local_dir = wp.vec3(dx * inv_len, dy * inv_len, dz * inv_len)

    # Rotate from camera frame to world frame
    world_dir = wp.quat_rotate(sensor_rot, local_dir)

    ray_origins[tid] = sensor_pos
    ray_dirs[tid]    = world_dir


# ── Warp kernel: BVH ray cast ─────────────────────────────────────────────────

@wp.kernel
def cast_rays_kernel(
    mesh:        wp.uint64,
    ray_origins: wp.array(dtype=wp.vec3),
    ray_dirs:    wp.array(dtype=wp.vec3),
    max_range:   float,
    n_rays:      int,
    hit_dist:    wp.array(dtype=float),    # range [m]; -1 = miss
    hit_normal:  wp.array(dtype=wp.vec3),  # surface normal at hit
    hit_face:    wp.array(dtype=int),      # BVH triangle face index; -1 = miss
):
    tid = wp.tid()
    if tid >= n_rays:
        return

    query = wp.mesh_query_ray(mesh, ray_origins[tid], ray_dirs[tid], max_range)

    if query.result:
        hit_dist[tid]   = query.t
        hit_normal[tid] = query.normal
        hit_face[tid]   = query.face
    else:
        hit_dist[tid]   = float(-1.0)
        hit_normal[tid] = wp.vec3(0.0, 0.0, 0.0)
        hit_face[tid]   = int(-1)


# ── EoirRayCaster ─────────────────────────────────────────────────────────────

class EoirRayCaster:
    """
    Pinhole-camera BVH ray caster for EO/IR sensors.

    Accepts either LWIRSensorParams or VISSensorParams (both expose
    .width, .height, .fx, .fy, .cx, .cy, .n_rays).

    Usage:
        caster = EoirRayCaster(params)
        face_info = caster.load_meshes_from_stage(stage, prim_paths)
        # per tick:
        hit_dist, hit_face, hit_normal, ray_dirs = caster.cast_warp(pos, quat)
    """

    MAX_RANGE = 500.0   # maximum ray distance [m]

    def __init__(self, params):
        self.params = params
        n = params.n_rays

        # Pre-allocated GPU arrays (reused every frame)
        self.ray_origins = wp.zeros(n, dtype=wp.vec3)
        self.ray_dirs    = wp.zeros(n, dtype=wp.vec3)
        self.hit_dist    = wp.zeros(n, dtype=float)
        self.hit_normal  = wp.zeros(n, dtype=wp.vec3)
        self.hit_face    = wp.zeros(n, dtype=int)

        self._mesh    = None
        self._mesh_id = None

        # Dynamic BVH bookkeeping
        self._dynamic_prims:    set  = set()
        self._prim_local_verts: dict = {}   # {path: np.ndarray [N,3]}
        self._prim_vert_ranges: dict = {}   # {path: (vert_start, vert_end)}
        self._verts_all_np: np.ndarray = None

    # ── Mesh loading ──────────────────────────────────────────────────────────

    def load_meshes_from_stage(self, stage, prim_paths: list) -> list:
        """
        Load USD mesh prims into one combined Warp BVH.

        prim_paths: list of USD prim path strings.

        Returns list of (prim_path, face_start, face_end) for face-to-prim LUT.
        """
        from pxr import UsdGeom, Gf

        all_verts   = []
        all_indices = []
        face_info   = []
        vert_offset = 0
        face_offset = 0

        self._prim_local_verts.clear()
        self._prim_vert_ranges.clear()

        for prim_path in prim_paths:
            prim = stage.GetPrimAtPath(prim_path)
            if not prim.IsValid():
                print(f"[EoirRayCaster] Prim not found: {prim_path}")
                continue

            xformable   = UsdGeom.Xformable(prim)
            world_xform = xformable.ComputeLocalToWorldTransform(0)
            mesh_prim   = UsdGeom.Mesh(prim)

            pts    = mesh_prim.GetPointsAttr().Get()
            faces  = mesh_prim.GetFaceVertexIndicesAttr().Get()
            counts = mesh_prim.GetFaceVertexCountsAttr().Get()

            if pts is None or faces is None:
                print(f"[EoirRayCaster] No geometry at: {prim_path}")
                continue

            local_verts = np.array(pts, dtype=np.float32)
            world_verts = np.array(
                [[world_xform.Transform(Gf.Vec3d(*p))[i] for i in range(3)]
                 for p in pts],
                dtype=np.float32,
            )

            faces_np  = np.array(faces,  dtype=np.int32)
            counts_np = np.array(counts, dtype=np.int32)
            tris, fi  = [], 0
            for c in counts_np:
                if c == 3:
                    tris.extend([faces_np[fi], faces_np[fi+1], faces_np[fi+2]])
                elif c == 4:
                    tris.extend([faces_np[fi], faces_np[fi+1], faces_np[fi+2]])
                    tris.extend([faces_np[fi], faces_np[fi+2], faces_np[fi+3]])
                else:
                    for k in range(1, c - 1):
                        tris.extend([faces_np[fi], faces_np[fi+k], faces_np[fi+k+1]])
                fi += c

            n_tris  = len(tris) // 3
            indices = np.array(tris, dtype=np.int32) + vert_offset
            n_verts = len(world_verts)

            self._prim_local_verts[prim_path] = local_verts
            self._prim_vert_ranges[prim_path] = (vert_offset, vert_offset + n_verts)

            all_verts.append(world_verts)
            all_indices.append(indices)
            face_info.append((prim_path, face_offset, face_offset + n_tris))

            vert_offset += n_verts
            face_offset += n_tris
            print(f"  [EoirMesh] {prim_path}: {n_verts} verts, {n_tris} tris")

        if not all_verts:
            return []

        verts_all   = np.concatenate(all_verts)
        indices_all = np.concatenate(all_indices)
        self._verts_all_np = verts_all.copy()

        self._mesh    = wp.Mesh(
            points  = wp.array(verts_all,   dtype=wp.vec3),
            indices = wp.array(indices_all, dtype=int),
        )
        self._mesh_id = self._mesh.id
        print(f"[EoirRayCaster] Combined BVH: {len(verts_all)} verts, "
              f"{len(indices_all)//3} tris  ({len(face_info)} prims)")
        return face_info

    # ── Ray cast ──────────────────────────────────────────────────────────────

    def _launch_kernels(self, sensor_pos: np.ndarray, sensor_quat: np.ndarray):
        if self._mesh is None:
            raise RuntimeError("Mesh not loaded. Call load_meshes_from_stage() first.")

        p = self.params
        sp = wp.vec3(float(sensor_pos[0]), float(sensor_pos[1]), float(sensor_pos[2]))
        sq = wp.quat(float(sensor_quat[0]), float(sensor_quat[1]),
                     float(sensor_quat[2]), float(sensor_quat[3]))

        wp.launch(
            generate_pinhole_rays_kernel,
            dim=p.n_rays,
            inputs=[sp, sq,
                    float(p.fx), float(p.fy), float(p.cx), float(p.cy),
                    int(p.width), int(p.height),
                    self.ray_origins, self.ray_dirs],
        )
        wp.launch(
            cast_rays_kernel,
            dim=p.n_rays,
            inputs=[self._mesh.id, self.ray_origins, self.ray_dirs,
                    float(self.MAX_RANGE), int(p.n_rays),
                    self.hit_dist, self.hit_normal, self.hit_face],
        )

    def cast_warp(self, sensor_pos: np.ndarray, sensor_quat: np.ndarray):
        """
        GPU ray cast — returns raw Warp arrays (no CPU copy).
        Returns: (hit_dist_wp, hit_face_wp, hit_normal_wp, ray_dirs_wp)
        """
        self._launch_kernels(sensor_pos, sensor_quat)
        wp.synchronize()
        return self.hit_dist, self.hit_face, self.hit_normal, self.ray_dirs

    # ── Dynamic BVH ──────────────────────────────────────────────────────────

    def mark_dynamic(self, prim_path: str):
        """Flag a prim as kinematic — BVH refitted every tick."""
        if prim_path not in self._prim_local_verts:
            print(f"[EoirRayCaster] mark_dynamic: prim not in BVH: {prim_path}")
            return
        self._dynamic_prims.add(prim_path)
        print(f"[EoirRayCaster] '{prim_path}' marked dynamic")

    def update_dynamic_prims(self, stage) -> bool:
        """Re-transform dynamic prims and refit BVH. Call before cast_warp()."""
        if not self._dynamic_prims or self._mesh is None:
            return False

        from pxr import UsdGeom, Gf

        updated = False
        for prim_path in self._dynamic_prims:
            vs, ve = self._prim_vert_ranges.get(prim_path, (None, None))
            if vs is None:
                continue
            prim = stage.GetPrimAtPath(prim_path)
            if not prim.IsValid():
                continue

            world_xform = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0)
            local_verts = self._prim_local_verts[prim_path]
            new_world = np.array(
                [[world_xform.Transform(Gf.Vec3d(*p))[i] for i in range(3)]
                 for p in local_verts],
                dtype=np.float32,
            )
            self._verts_all_np[vs:ve] = new_world
            updated = True

        if updated:
            wp.copy(
                self._mesh.points,
                wp.array(self._verts_all_np, dtype=wp.vec3),
            )
            self._mesh.refit()

        return updated
