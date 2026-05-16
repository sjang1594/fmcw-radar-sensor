"""
Warp-based Ray Caster for FMCW Radar
======================================
warp.mesh_query_ray() 를 사용해 BVH ray casting 수행.
Isaac Sim 내 USD Mesh를 warp.Mesh 로 변환 후 GPU에서 병렬 ray casting.

Pipeline:
  1. 센서 pose → ray direction 생성 (uniform grid over FOV)
  2. warp.mesh_query_ray() → hit position, normal, distance
  3. hit 결과를 IF signal synthesis 로 전달
"""
import numpy as np
import warp as wp
from .radar_params import FMCWRadarParams


# ── Warp kernel: FOV ray direction 생성 ──────────────────────────────────────
@wp.kernel
def generate_rays_kernel(
    sensor_pos:   wp.vec3,
    sensor_rot:   wp.quat,           # sensor orientation (world space)
    fov_az_half:  float,             # half FOV azimuth [rad]
    fov_el_half:  float,             # half FOV elevation [rad]
    n_az:         int,
    n_el:         int,
    ray_origins:  wp.array(dtype=wp.vec3),
    ray_dirs:     wp.array(dtype=wp.vec3),
):
    """
    ray_origins[i] = sensor_pos  (all same)
    ray_dirs[i]    = rotated direction for grid point (az_i, el_i)
    """
    tid = wp.tid()
    if tid >= n_az * n_el:
        return

    az_idx = tid % n_az
    el_idx = tid // n_az

    # Uniform grid in angle space
    az = -fov_az_half + (float(az_idx) / float(n_az - 1)) * 2.0 * fov_az_half
    el = -fov_el_half + (float(el_idx) / float(n_el - 1)) * 2.0 * fov_el_half

    # Local direction (x=forward, y=left, z=up)
    cos_el = wp.cos(el)
    local_dir = wp.vec3(
        wp.cos(az) * cos_el,
        wp.sin(az) * cos_el,
        wp.sin(el),
    )

    # Rotate to world space
    world_dir = wp.quat_rotate(sensor_rot, local_dir)

    ray_origins[tid] = sensor_pos
    ray_dirs[tid]    = world_dir


# ── Warp kernel: ray casting + RCS-weighted amplitude 계산 ──────────────────
@wp.kernel
def cast_rays_kernel(
    mesh:         wp.uint64,
    ray_origins:  wp.array(dtype=wp.vec3),
    ray_dirs:     wp.array(dtype=wp.vec3),
    max_range:    float,
    n_rays:       int,
    hit_dist:     wp.array(dtype=float),   # range to hit [m], -1 = miss
    hit_normal:   wp.array(dtype=wp.vec3), # surface normal at hit
    hit_amp:      wp.array(dtype=float),   # Lambertian amplitude
    hit_face:     wp.array(dtype=int),     # Phase 3/4: BVH triangle face index
):
    tid = wp.tid()
    if tid >= n_rays:
        return

    origin    = ray_origins[tid]
    direction = ray_dirs[tid]

    query = wp.mesh_query_ray(mesh, origin, direction, max_range)

    if query.result:
        hit_dist[tid]   = query.t
        hit_normal[tid] = query.normal
        cos_theta       = wp.dot(query.normal, -direction)
        hit_amp[tid]    = wp.max(cos_theta, 0.0)
        hit_face[tid]   = query.face      # triangle index in combined BVH
    else:
        hit_dist[tid]   = float(-1.0)
        hit_normal[tid] = wp.vec3(0.0, 0.0, 0.0)
        hit_amp[tid]    = float(0.0)
        hit_face[tid]   = int(-1)         # miss


class WarpRayCaster:
    """
    USD scene의 mesh를 warp.Mesh 로 변환하고 ray casting 수행.

    Dynamic BVH support (Phase 7):
      mark_dynamic(prim_path)          — flag a prim as kinematic/moving
      update_dynamic_prims(stage)      — re-transform marked prims, refit BVH
                                         call once per tick before cast_warp()
    """

    def __init__(self, params: FMCWRadarParams):
        self.params = params
        self.n_rays = params.n_rays_az * params.n_rays_el

        # Warp GPU arrays (pre-allocated, reused every frame)
        self.ray_origins = wp.zeros(self.n_rays, dtype=wp.vec3)
        self.ray_dirs    = wp.zeros(self.n_rays, dtype=wp.vec3)
        self.hit_dist    = wp.zeros(self.n_rays, dtype=float)
        self.hit_normal  = wp.zeros(self.n_rays, dtype=wp.vec3)
        self.hit_amp     = wp.zeros(self.n_rays, dtype=float)
        self.hit_face    = wp.zeros(self.n_rays, dtype=int)   # Phase 3/4

        self._mesh    = None
        self._mesh_id = None

        # Dynamic BVH state
        self._dynamic_prims: set         = set()
        self._prim_local_verts: dict     = {}   # {path: np.ndarray [N,3] local-space}
        self._prim_vert_ranges: dict     = {}   # {path: (vert_start, vert_end)}
        self._verts_all_np: np.ndarray   = None # combined vertex array (CPU mirror)

    def load_mesh_from_stage(self, stage, prim_path: str):
        """
        USD Stage에서 mesh prim을 읽어 warp.Mesh 로 변환.
        Isaac Sim Scene에서 호출.
        """
        import omni.usd
        from pxr import UsdGeom
        import warp as wp

        prim = stage.GetPrimAtPath(prim_path)
        if not prim.IsValid():
            print(f"[FMCWRadar] Prim not found: {prim_path}")
            return False

        mesh_prim = UsdGeom.Mesh(prim)
        points_attr  = mesh_prim.GetPointsAttr().Get()
        indices_attr = mesh_prim.GetFaceVertexIndicesAttr().Get()

        if points_attr is None or indices_attr is None:
            print(f"[FMCWRadar] Invalid mesh at: {prim_path}")
            return False

        verts   = np.array(points_attr,  dtype=np.float32)   # [N, 3]
        indices = np.array(indices_attr, dtype=np.int32)      # [M]  (triangulated)

        wp_verts   = wp.array(verts,   dtype=wp.vec3)
        wp_indices = wp.array(indices, dtype=int)

        self._mesh = wp.Mesh(points=wp_verts, indices=wp_indices)
        self._mesh_id = self._mesh.id
        print(f"[FMCWRadar] Mesh loaded: {verts.shape[0]} verts, {len(indices)//3} tris")
        return True

    def _launch_ray_kernels(self, sensor_pos: np.ndarray, sensor_quat: np.ndarray):
        """Internal: launch generate + cast kernels. Call wp.synchronize() after."""
        if self._mesh is None:
            raise RuntimeError("Mesh not loaded. Call load_mesh_from_stage() first.")

        fov_az_half = float(np.deg2rad(self.params.fov_azimuth_deg  / 2.0))
        fov_el_half = float(np.deg2rad(self.params.fov_elevation_deg / 2.0))

        sp = wp.vec3(float(sensor_pos[0]), float(sensor_pos[1]), float(sensor_pos[2]))
        sq = wp.quat(float(sensor_quat[0]), float(sensor_quat[1]),
                     float(sensor_quat[2]), float(sensor_quat[3]))

        wp.launch(
            generate_rays_kernel,
            dim=self.n_rays,
            inputs=[sp, sq, fov_az_half, fov_el_half,
                    self.params.n_rays_az, self.params.n_rays_el,
                    self.ray_origins, self.ray_dirs],
        )
        wp.launch(
            cast_rays_kernel,
            dim=self.n_rays,
            inputs=[self._mesh.id, self.ray_origins, self.ray_dirs,
                    self.params.max_range, self.n_rays,
                    self.hit_dist, self.hit_normal, self.hit_amp, self.hit_face],
        )

    def cast_warp(self, sensor_pos: np.ndarray, sensor_quat: np.ndarray):
        """
        GPU ray cast — returns raw Warp arrays (no CPU copy, Phase 3/4).
        Returns: (hit_dist_wp, hit_amp_wp, hit_face_wp, ray_dirs_wp)
        """
        self._launch_ray_kernels(sensor_pos, sensor_quat)
        wp.synchronize()
        return self.hit_dist, self.hit_amp, self.hit_face, self.ray_dirs

    def cast(self, sensor_pos: np.ndarray, sensor_quat: np.ndarray):
        """
        CPU-facing ray cast — returns numpy arrays (Phase 1/2 compatibility).
        Returns: (hit_dist_np, hit_amp_np)
        """
        self._launch_ray_kernels(sensor_pos, sensor_quat)
        wp.synchronize()
        return self.hit_dist.numpy(), self.hit_amp.numpy()

    def load_meshes_from_stage(self, stage, prim_configs: list) -> list:
        """
        Load multiple USD mesh prims into one combined Warp BVH.

        prim_configs: list of (prim_path, vel_mps)
          prim_path  : USD prim path string
          vel_mps    : radial velocity toward sensor [m/s]

        Returns list of (prim_path, face_start, face_end, vel_mps).
        face_start/face_end index into the combined BVH triangle array.
        """
        from pxr import UsdGeom, Gf

        all_verts   = []
        all_indices = []
        face_info   = []
        vert_offset = 0
        face_offset = 0

        # Reset dynamic-BVH bookkeeping for this load
        self._prim_local_verts.clear()
        self._prim_vert_ranges.clear()

        for prim_path, vel_mps in prim_configs:
            prim = stage.GetPrimAtPath(prim_path)
            if not prim.IsValid():
                print(f"[FMCWRadar] Prim not found: {prim_path}")
                continue

            xformable   = UsdGeom.Xformable(prim)
            world_xform = xformable.ComputeLocalToWorldTransform(0)

            mesh_prim = UsdGeom.Mesh(prim)
            pts    = mesh_prim.GetPointsAttr().Get()
            faces  = mesh_prim.GetFaceVertexIndicesAttr().Get()
            counts = mesh_prim.GetFaceVertexCountsAttr().Get()

            if pts is None or faces is None:
                print(f"[FMCWRadar] No geometry at: {prim_path}")
                continue

            # local_verts: local-space coordinates (for dynamic re-transform)
            local_verts = np.array(pts, dtype=np.float32)   # [N, 3]

            # world_verts: apply current transform (used at BVH build time)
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

            # Store per-prim data for dynamic updates
            n_verts = len(world_verts)
            self._prim_local_verts[prim_path] = local_verts
            self._prim_vert_ranges[prim_path] = (vert_offset, vert_offset + n_verts)

            all_verts.append(world_verts)
            all_indices.append(indices)
            face_info.append((prim_path, face_offset, face_offset + n_tris, float(vel_mps)))

            vert_offset += n_verts
            face_offset += n_tris
            print(f"  [WarpMesh] {prim_path}: {n_verts} verts, {n_tris} tris  vel={vel_mps:+.1f}m/s")

        if not all_verts:
            return []

        verts_all   = np.concatenate(all_verts)
        indices_all = np.concatenate(all_indices)

        # Keep a CPU mirror of the combined vertex array for dynamic updates
        self._verts_all_np = verts_all.copy()

        self._mesh    = wp.Mesh(points=wp.array(verts_all,   dtype=wp.vec3),
                                indices=wp.array(indices_all, dtype=int))
        self._mesh_id = self._mesh.id
        print(f"[FMCWRadar] Combined BVH: {len(verts_all)} verts, {len(indices_all)//3} tris")
        return face_info

    # ── Dynamic BVH (Phase 7) ─────────────────────────────────────────────────

    def mark_dynamic(self, prim_path: str):
        """
        Flag a prim as kinematic/moving.  Its vertices will be re-transformed
        and the BVH refitted every call to update_dynamic_prims().

        Call after attach_to_stage() / load_meshes_from_stage().
        """
        if prim_path not in self._prim_local_verts:
            print(f"[WarpRayCaster] mark_dynamic: prim not in BVH: {prim_path}")
            return
        self._dynamic_prims.add(prim_path)
        print(f"[WarpRayCaster] '{prim_path}' marked dynamic")

    def update_dynamic_prims(self, stage) -> bool:
        """
        Re-transform all marked dynamic prims and refit the BVH.

        Call once per simulation tick, BEFORE cast_warp(), when any
        dynamic prim has moved.

        Returns True if any prim was updated (BVH refitted).
        """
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

            # Read current world transform
            world_xform = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0)

            # Re-apply to local-space vertices
            local_verts = self._prim_local_verts[prim_path]   # [N, 3]
            new_world = np.array(
                [[world_xform.Transform(Gf.Vec3d(*p))[i] for i in range(3)]
                 for p in local_verts],
                dtype=np.float32,
            )

            # Update CPU mirror
            self._verts_all_np[vs:ve] = new_world
            updated = True

        if updated:
            # Push updated vertices to GPU and refit BVH (O(N), no tree rebuild)
            wp.copy(
                self._mesh.points,
                wp.array(self._verts_all_np, dtype=wp.vec3),
            )
            self._mesh.refit()

        return updated
