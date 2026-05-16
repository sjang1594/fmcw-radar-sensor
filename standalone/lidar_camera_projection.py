"""
LiDAR Point Cloud Processing & Camera Projection
=================================================
Loads a nuScenes LIDAR_TOP sweep, removes the ground plane via RANSAC,
colorizes above-ground points by height, and projects them onto the
CAM_FRONT image using the dataset calibration chain.

A synthetic scene is generated automatically if no dataset is available,
so the script is always runnable.

Processing pipeline
-------------------
  1. Load point cloud  (nuScenes .pcd.bin  OR  synthetic)
  2. RANSAC ground-plane removal  (pure numpy — no Open3D needed)
  3. Height colormap (viridis)
  4. Project above-ground points → camera image
       lidar sensor → ego → camera sensor → image plane
       (same transform chain as nuscenes_radar_projection.py)
  5. 2-panel figure:
       Left  : Bird's-eye — ground (grey), above-ground (height colour)
       Right : Camera image with LiDAR overlay

RANSAC plane fitting
--------------------
  repeat N_ITER:
    sample 3 random points
    compute plane normal n̂, offset d
    count inliers: |pts · n̂ + d| < THRESH
  keep best model → ground mask

nuScenes prerequisites  (optional — synthetic fallback used otherwise)
-------------------------------
  pip install nuscenes-devkit pillow
  Dataset: https://www.nuscenes.org/nuscenes#download  (mini, ~4 GB)

Usage
-----
  python standalone/lidar_camera_projection.py                     # synthetic
  python standalone/lidar_camera_projection.py --dataroot D:/nuscenes
  python standalone/lidar_camera_projection.py --dataroot D:/nuscenes --scene 0 --sample 5

Output
------
  standalone/lidar_projection.png
"""

import argparse
import os
import sys

import numpy as np


# ── RANSAC ground-plane removal ───────────────────────────────────────────────

def ransac_ground(
    pts:       np.ndarray,   # [N, 3]  XYZ in sensor or ego frame
    n_iter:    int   = 200,
    thresh:    float = 0.20,  # inlier distance threshold [m]
    min_ratio: float = 0.10,  # minimum inlier fraction to accept a plane
) -> np.ndarray:
    """
    Fit dominant horizontal plane (ground) via RANSAC.

    Returns bool mask [N] where True = ground point.

    Algorithm
    ---------
    For each iteration:
      1. Sample 3 random points.
      2. Compute plane: normal n̂ = (p2-p1) × (p3-p1),  d = -n̂·p1
      3. Count inliers: points with |pts·n̂ + d| < thresh
    Keep the plane with the most inliers.
    Final ground mask = inliers of the best plane.

    Note: we additionally require the plane normal to be roughly vertical
    (|n_z| > 0.8) so slanted walls are not mistaken for the ground.
    """
    n     = len(pts)
    best_mask  = np.zeros(n, dtype=bool)
    best_count = 0

    rng = np.random.default_rng(0)
    for _ in range(n_iter):
        idx      = rng.choice(n, 3, replace=False)
        p1, p2, p3 = pts[idx]

        normal = np.cross(p2 - p1, p3 - p1)
        norm   = np.linalg.norm(normal)
        if norm < 1e-6:
            continue
        normal /= norm

        # Reject planes that are far from horizontal
        if abs(normal[2]) < 0.8:
            continue

        d    = -normal @ p1
        dist = np.abs(pts @ normal + d)
        mask = dist < thresh

        if mask.sum() > best_count:
            best_count = int(mask.sum())
            best_mask  = mask

    return best_mask


# ── Height colormap (viridis approximation, no matplotlib dep here) ───────────

def height_to_rgb(z: np.ndarray, z_lo: float = -0.5, z_hi: float = 4.0) -> np.ndarray:
    """
    Map height values to RGB [N, 3] float 0-1 using a viridis-like ramp.
    Clamps outside [z_lo, z_hi].
    """
    t = np.clip((z - z_lo) / max(z_hi - z_lo, 1e-3), 0.0, 1.0)  # [0,1]

    # Piecewise linear viridis approximation (4 keypoints)
    #   t=0.0 : (0.267, 0.005, 0.329)  dark purple
    #   t=0.33: (0.128, 0.563, 0.551)  teal
    #   t=0.67: (0.369, 0.788, 0.383)  green
    #   t=1.0 : (0.993, 0.906, 0.144)  yellow
    keys = np.array([
        [0.267, 0.005, 0.329],
        [0.128, 0.563, 0.551],
        [0.369, 0.788, 0.383],
        [0.993, 0.906, 0.144],
    ])
    ts = np.array([0.0, 0.333, 0.667, 1.0])

    rgb = np.zeros((len(t), 3))
    for ch in range(3):
        rgb[:, ch] = np.interp(t, ts, keys[:, ch])
    return rgb


# ── Quaternion / SE3 (same convention as nuscenes_radar_projection.py) ────────

def quat_to_rot(q: list) -> np.ndarray:
    """nuScenes [w, x, y, z] → 3×3 rotation matrix."""
    w, x, y, z = q
    return np.array([
        [1-2*(y*y+z*z),   2*(x*y-z*w),   2*(x*z+y*w)],
        [  2*(x*y+z*w), 1-2*(x*x+z*z),   2*(y*z-x*w)],
        [  2*(x*z-y*w),   2*(y*z+x*w), 1-2*(x*x+y*y)],
    ], dtype=np.float64)


def sensor_extrinsic(nusc, sd_token: str) -> tuple:
    """(R [3,3], t [3]) for sensor-frame → ego-frame."""
    sd = nusc.get("sample_data", sd_token)
    cs = nusc.get("calibrated_sensor", sd["calibrated_sensor_token"])
    return quat_to_rot(cs["rotation"]), np.array(cs["translation"], dtype=np.float64)


def camera_intrinsic(nusc, sd_token: str) -> np.ndarray:
    sd = nusc.get("sample_data", sd_token)
    cs = nusc.get("calibrated_sensor", sd["calibrated_sensor_token"])
    return np.array(cs["camera_intrinsic"], dtype=np.float64)


# ── nuScenes data loaders ─────────────────────────────────────────────────────

def load_lidar_nusc(nusc, sample_token: str) -> np.ndarray:
    """
    Load LIDAR_TOP point cloud for one sample.
    Returns [N, 4]: x, y, z, intensity  in LiDAR sensor frame.
    nuScenes binary format: N × 5 float32  (x,y,z,intensity,ring).
    """
    from nuscenes.utils.data_classes import LidarPointCloud

    sample = nusc.get("sample", sample_token)
    sd     = nusc.get("sample_data", sample["data"]["LIDAR_TOP"])
    path   = os.path.join(nusc.dataroot, sd["filename"])
    pc     = LidarPointCloud.from_file(path)
    return pc.points[:4].T   # [N, 4]  x,y,z,intensity


def load_image_nusc(nusc, sample_token: str) -> np.ndarray:
    from PIL import Image
    sample = nusc.get("sample", sample_token)
    sd     = nusc.get("sample_data", sample["data"]["CAM_FRONT"])
    path   = os.path.join(nusc.dataroot, sd["filename"])
    return np.array(Image.open(path))


# ── Synthetic fallback scene ──────────────────────────────────────────────────

def make_synthetic_scene(rng=None) -> tuple:
    """
    Generate a synthetic point cloud and a blank camera image.

    Scene (sensor at z=1.8 m, looking +X):
      - Ground plane  at z = -1.8 m  (relative to sensor)
      - 3 vehicle boxes at various distances
      - A building wall at 25 m

    Returns (pts [N,4], img [H,W,3], K [3,3], R_l2e, t_l2e, R_c2e, t_c2e)
    where the extrinsics are identity / simple offsets.
    """
    if rng is None:
        rng = np.random.default_rng(0)

    pts_list = []

    # Ground plane: dense grid, z = 0 + noise  (in ego frame, sensor at +1.8 m)
    gx = np.arange(-20, 40, 0.3)
    gy = np.arange(-15, 15, 0.3)
    GX, GY = np.meshgrid(gx, gy)
    GZ = rng.normal(0.0, 0.04, GX.shape)
    GI = rng.uniform(0.1, 0.3, GX.shape)
    ground = np.stack([GX.ravel(), GY.ravel(), GZ.ravel(), GI.ravel()], axis=1)
    pts_list.append(ground)

    # Vehicle boxes: (cx, cy, cz, lx, ly, lz, n_pts)
    vehicles = [
        (12.0,  3.0, 0.75, 4.5, 2.0, 1.5, 400),
        (20.0, -4.0, 0.75, 4.5, 2.0, 1.5, 300),
        ( 8.0, -1.0, 0.75, 4.5, 2.0, 1.5, 350),
    ]
    for cx, cy, cz, lx, ly, lz, n in vehicles:
        vx = rng.uniform(cx - lx/2, cx + lx/2, n)
        vy = rng.uniform(cy - ly/2, cy + ly/2, n)
        vz = rng.uniform(cz - lz/2, cz + lz/2, n)
        vi = rng.uniform(0.5, 0.9, n)
        pts_list.append(np.stack([vx, vy, vz, vi], axis=1))

    # Wall at x=25, y ∈ [-8, 8], z ∈ [0, 6]
    wy = rng.uniform(-8, 8, 500)
    wz = rng.uniform( 0, 6, 500)
    wx = rng.normal(25.0, 0.05, 500)
    wi = rng.uniform(0.3, 0.6, 500)
    pts_list.append(np.stack([wx, wy, wz, wi], axis=1))

    pts = np.concatenate(pts_list, axis=0)

    # LiDAR sensor at ego origin (z = 0 in ego frame, ground at -1.8 m relative to sensor)
    # Shift z so that LiDAR origin is at 1.8 m above ground
    pts[:, 2] -= 1.8       # ground now at z ≈ -1.8 m in sensor/ego frame

    # Camera: same origin, facing +X, mounted at z=1.5 m above ground → z=-0.3 in ego
    H, W = 900, 1600
    fx = fy = 1262.0
    K = np.array([[fx,  0, W/2],
                  [ 0, fy, H/2],
                  [ 0,  0,   1]], dtype=np.float64)
    img = np.full((H, W, 3), 40, dtype=np.uint8)   # dark grey background

    # Simple sky gradient
    for row in range(H // 2):
        img[row] = [40 + row//4, 50 + row//4, 80 + row//3]

    # Identity extrinsics for simplicity (LiDAR and camera co-located in ego frame)
    R_l2e = np.eye(3); t_l2e = np.zeros(3)
    R_c2e = np.eye(3); t_c2e = np.array([0.0, 0.0, -0.3])   # camera 30 cm below LiDAR

    return pts, img, K, R_l2e, t_l2e, R_c2e, t_c2e


# ── Projection ────────────────────────────────────────────────────────────────

def project_lidar(
    pts_xyz:   np.ndarray,   # [N, 3] in LiDAR sensor frame
    R_l2e: np.ndarray, t_l2e: np.ndarray,
    R_c2e: np.ndarray, t_c2e: np.ndarray,
    K:     np.ndarray,
    W: int, H: int,
    margin: int = 3,
) -> tuple:
    """
    Project LiDAR points to image pixels.

    Returns (uv [M, 2], depth [M], indices [M]) for in-image points.
    """
    # LiDAR sensor → ego
    p_ego = (R_l2e @ pts_xyz.T).T + t_l2e   # [N, 3]

    # Ego → camera sensor
    p_cam = (R_c2e.T @ (p_ego - t_c2e).T).T  # [N, 3]

    depth = p_cam[:, 2]
    front = depth > 0.5

    p_front = p_cam[front]
    d_front = depth[front]
    idx_front = np.where(front)[0]

    if len(p_front) == 0:
        return np.empty((0, 2)), np.empty(0), np.empty(0, dtype=int)

    proj = (K @ (p_front / d_front[:, None]).T).T   # [M, 3]
    uv   = proj[:, :2]                               # [M, 2]

    in_img = (
        (uv[:, 0] >= margin) & (uv[:, 0] < W - margin) &
        (uv[:, 1] >= margin) & (uv[:, 1] < H - margin)
    )
    return uv[in_img], d_front[in_img], idx_front[in_img]


# ── Plot ──────────────────────────────────────────────────────────────────────

def plot_results(
    pts:         np.ndarray,   # [N, 4] x,y,z,intensity in ego/sensor frame
    ground_mask: np.ndarray,   # [N] bool
    img:         np.ndarray,
    uv_above:    np.ndarray,   # [M, 2] pixels of above-ground points
    z_above:     np.ndarray,   # [M] height for colour
    depth_above: np.ndarray,   # [M] depth [m]
    title:       str,
    out_path:    str,
):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.cm as cm

    n_total  = len(pts)
    n_ground = int(ground_mask.sum())
    n_above  = n_total - n_ground

    fig, axes = plt.subplots(1, 2, figsize=(20, 8))

    # ── Left: bird's-eye view ─────────────────────────────────────────────────
    ax = axes[0]
    ax.set_facecolor("#111118")

    above = ~ground_mask

    # Ground points (grey, small)
    gx = pts[ground_mask, 0]
    gy = pts[ground_mask, 1]
    ax.scatter(gx, gy, c="#444455", s=0.4, alpha=0.5, zorder=1, label="Ground")

    # Above-ground: colour by height
    ax_pts = pts[above]
    z_vals = ax_pts[:, 2]
    colors = height_to_rgb(z_vals, z_lo=z_vals.min(), z_hi=min(z_vals.max(), 5.0))
    ax.scatter(ax_pts[:, 0], ax_pts[:, 1],
               c=colors, s=1.5, alpha=0.8, zorder=2, label="Above-ground (height)")

    # Sensor origin
    ax.plot(0, 0, "D", ms=10, color="#F44336", zorder=5, label="Sensor (ego origin)")

    # Colorbar
    sm = plt.cm.ScalarMappable(
        cmap=plt.cm.viridis,
        norm=plt.Normalize(vmin=z_vals.min(), vmax=min(z_vals.max(), 5.0)),
    )
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, fraction=0.025, pad=0.01)
    cbar.set_label("Height [m]", fontsize=9)

    ax.set_xlim(-5, 35); ax.set_ylim(-15, 15)
    ax.set_xlabel("X [m]"); ax.set_ylabel("Y [m]")
    ax.set_title(
        f"Bird's-Eye View — RANSAC Ground Removal\n"
        f"{n_total:,} pts total  |  {n_ground:,} ground  |  {n_above:,} above-ground",
        fontsize=10,
    )
    ax.legend(fontsize=8, loc="upper left", framealpha=0.7)
    ax.grid(True, alpha=0.15, color="white")
    ax.set_aspect("equal")

    # ── Right: camera image with LiDAR overlay ────────────────────────────────
    ax2 = axes[1]
    ax2.imshow(img)

    if len(uv_above) > 0:
        # Sort by depth descending so near points plot on top
        order = np.argsort(-depth_above)
        uv_s  = uv_above[order]
        z_s   = z_above[order]
        d_s   = depth_above[order]

        colors2 = height_to_rgb(z_s, z_lo=z_s.min(), z_hi=min(z_s.max(), 5.0))

        # Point size inversely proportional to depth (near = bigger)
        sizes = np.clip(800 / (d_s + 1e-3), 2, 25)

        ax2.scatter(uv_s[:, 0], uv_s[:, 1],
                    c=colors2, s=sizes, alpha=0.75,
                    linewidths=0, zorder=3)

        # Colorbar for camera panel
        sm2 = plt.cm.ScalarMappable(
            cmap=plt.cm.viridis,
            norm=plt.Normalize(vmin=z_s.min(), vmax=min(z_s.max(), 5.0)),
        )
        sm2.set_array([])
        cbar2 = plt.colorbar(sm2, ax=ax2, fraction=0.025, pad=0.01)
        cbar2.set_label("Height [m]", fontsize=9)

    H_img, W_img = img.shape[:2]
    ax2.set_xlim(0, W_img); ax2.set_ylim(H_img, 0)
    ax2.set_title(
        f"LIDAR_TOP → CAM_FRONT Projection  |  {len(uv_above):,} points in FOV\n"
        f"Depth range: {depth_above.min():.1f}–{depth_above.max():.1f} m  "
        f"|  point size ∝ 1/depth",
        fontsize=10,
    )
    ax2.axis("off")

    fig.suptitle(
        f"LiDAR Processing Pipeline  —  {title}\n"
        "RANSAC ground removal (pure numpy)  |  Height colormap  |  Pinhole projection",
        fontsize=12, fontweight="bold",
    )
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved → {os.path.abspath(out_path)}")


# ── nuScenes mode ─────────────────────────────────────────────────────────────

def run_nuscenes(args):
    from nuscenes.nuscenes import NuScenes

    print(f"Loading {args.version} from {args.dataroot} ...")
    nusc = NuScenes(version=args.version, dataroot=args.dataroot, verbose=False)

    scene   = nusc.scene[args.scene]
    print(f"Scene: {scene['name']}")

    # Walk to the requested sample
    token = scene["first_sample_token"]
    for _ in range(args.sample):
        s = nusc.get("sample", token)
        if not s["next"]:
            break
        token = s["next"]
    sample = nusc.get("sample", token)

    sd_lidar = sample["data"]["LIDAR_TOP"]
    sd_cam   = sample["data"]["CAM_FRONT"]

    pts_ego  = load_lidar_nusc(nusc, token)                   # [N, 4]
    img      = load_image_nusc(nusc, token)
    K        = camera_intrinsic(nusc, sd_cam)
    R_l2e, t_l2e = sensor_extrinsic(nusc, sd_lidar)
    R_c2e, t_c2e = sensor_extrinsic(nusc, sd_cam)

    # Transform to ego frame for RANSAC (consistent height reference)
    xyz_ego = (R_l2e @ pts_ego[:, :3].T).T + t_l2e

    title = f"nuScenes — {scene['name']}  sample {args.sample}"
    return pts_ego, xyz_ego, img, K, R_l2e, t_l2e, R_c2e, t_c2e, title


# ── Synthetic mode ────────────────────────────────────────────────────────────

def run_synthetic():
    print("No --dataroot provided → running synthetic scene.\n")
    pts, img, K, R_l2e, t_l2e, R_c2e, t_c2e = make_synthetic_scene()
    # pts already in ego/sensor frame
    title = "Synthetic Scene (vehicles + ground + wall)"
    return pts, pts.copy(), img, K, R_l2e, t_l2e, R_c2e, t_c2e, title


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="LiDAR processing & camera projection (nuScenes or synthetic)"
    )
    parser.add_argument("--dataroot", default=None,
                        help="nuScenes root directory (omit for synthetic scene)")
    parser.add_argument("--version",  default="v1.0-mini",
                        choices=["v1.0-mini", "v1.0-trainval", "v1.0-test"])
    parser.add_argument("--scene",    type=int, default=0)
    parser.add_argument("--sample",   type=int, default=5)
    args = parser.parse_args()

    print("=== LiDAR Point Cloud Processing & Camera Projection ===\n")

    # ── Load data ─────────────────────────────────────────────────────────────
    try:
        if args.dataroot:
            pts, xyz_ego, img, K, R_l2e, t_l2e, R_c2e, t_c2e, title = \
                run_nuscenes(args)
        else:
            raise ValueError("no dataroot")
    except Exception as e:
        if args.dataroot:
            print(f"[WARNING] nuScenes load failed ({e}) — falling back to synthetic.")
        pts, xyz_ego, img, K, R_l2e, t_l2e, R_c2e, t_c2e, title = run_synthetic()

    H_img, W_img = img.shape[:2]
    print(f"Point cloud : {len(pts):,} points")
    print(f"Image       : {W_img} × {H_img} px")
    print(f"K           : fx={K[0,0]:.1f}  fy={K[1,1]:.1f}  "
          f"cx={K[0,2]:.1f}  cy={K[1,2]:.1f}\n")

    # ── RANSAC ground removal (in ego frame for stable height axis) ───────────
    print("RANSAC ground removal ...")
    ground_mask = ransac_ground(xyz_ego[:, :3], n_iter=300, thresh=0.20)
    n_ground    = int(ground_mask.sum())
    n_above     = len(pts) - n_ground
    print(f"  Ground : {n_ground:,}  ({100*n_ground/len(pts):.1f}%)")
    print(f"  Above  : {n_above:,}  ({100*n_above/len(pts):.1f}%)\n")

    # ── Project above-ground points onto camera ───────────────────────────────
    above_idx = np.where(~ground_mask)[0]
    pts_above = pts[above_idx, :3]            # [M, 3] in LiDAR sensor frame

    uv, depth, proj_idx = project_lidar(
        pts_above, R_l2e, t_l2e, R_c2e, t_c2e, K, W_img, H_img
    )

    z_above_ego = xyz_ego[above_idx[proj_idx], 2]   # height in ego frame

    print(f"Projected in-image : {len(uv):,} above-ground points")
    if len(uv) > 0:
        print(f"  Depth  : {depth.min():.1f}–{depth.max():.1f} m")
        print(f"  Height : {z_above_ego.min():.2f}–{z_above_ego.max():.2f} m")

    # ── Plot ──────────────────────────────────────────────────────────────────
    out = os.path.join(os.path.dirname(__file__), "lidar_projection.png")
    try:
        plot_results(
            pts        = xyz_ego,           # [N,4] in ego frame for bird's-eye
            ground_mask= ground_mask,
            img        = img,
            uv_above   = uv,
            z_above    = z_above_ego,
            depth_above= depth,
            title      = title,
            out_path   = out,
        )
    except Exception as e:
        print(f"[Plot] {e}")

    print(f"\n=== LiDAR Pipeline Complete ===")
    print(f"Steps: load → RANSAC ground removal → height colormap → pinhole projection")
    print(f"Ground removal: RANSAC  (n_iter=300, thresh=0.20 m)  — pure numpy, no Open3D")


if __name__ == "__main__":
    main()
