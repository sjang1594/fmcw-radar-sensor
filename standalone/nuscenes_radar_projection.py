"""
nuScenes Camera–Radar Projection
=================================
Load a real nuScenes scene, project RADAR_FRONT point clouds onto
CAM_FRONT images using the dataset's calibration files.

Demonstrates
------------
  - nuScenes SDK: calibrated_sensor, ego_pose, sample traversal
  - Sensor transform chain: radar → ego → camera → pixel
  - Radial velocity coloring from compensated velocity fields
  - Temporal consistency: 6-frame strip from one scene

Transform chain (same timestamp → no ego-pose step needed)
-----------------------------------------------------------
  p_ego  = R_radar @ p_radar + t_radar     (radar sensor → ego vehicle)
  p_cam  = R_cam.T @ (p_ego  - t_cam)      (ego vehicle → camera sensor)
  pixel  = K @ p_cam / p_cam[2]            (camera sensor → image plane)

  (R, t come from calibrated_sensor.rotation / .translation)

nuScenes radar channels (18 per point)
---------------------------------------
  [0] x  [1] y  [2] z        position in sensor frame [m]
  [5] rcs                    radar cross-section [dBsm]
  [8] vx_comp [9] vy_comp    ego-motion compensated velocity [m/s]

Prerequisites
-------------
  pip install nuscenes-devkit pillow matplotlib

  Download nuScenes mini (~4 GB, free):
    https://www.nuscenes.org/nuscenes#download
    → "Mini" under "Full dataset (v1.0)"
  Extract so that:
    <dataroot>/v1.0-mini/
    <dataroot>/samples/
    <dataroot>/sweeps/

Usage
-----
  python standalone/nuscenes_radar_projection.py --dataroot /path/to/nuscenes
  python standalone/nuscenes_radar_projection.py --dataroot D:/nuscenes --scene 1 --sample 8

Output
------
  standalone/nuscenes_projection.png       — single frame, full detail
  standalone/nuscenes_strip.png            — 6-frame temporal strip
"""

import argparse
import os
import sys

import numpy as np


# ── Quaternion / SE3 helpers ──────────────────────────────────────────────────

def quat_to_rot(q: list) -> np.ndarray:
    """
    nuScenes quaternion [w, x, y, z] → 3×3 rotation matrix.
    Represents the rotation that maps sensor frame to ego frame.
    """
    w, x, y, z = q
    return np.array([
        [1 - 2*(y*y + z*z),     2*(x*y - z*w),     2*(x*z + y*w)],
        [    2*(x*y + z*w), 1 - 2*(x*x + z*z),     2*(y*z - x*w)],
        [    2*(x*z - y*w),     2*(y*z + x*w), 1 - 2*(x*x + y*y)],
    ], dtype=np.float64)


def xform(pts: np.ndarray, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Apply SE3 (R, t) to [3, N] points: R @ pts + t."""
    return R @ pts + t[:, None]


# ── nuScenes calibration loaders ──────────────────────────────────────────────

def sensor_extrinsic(nusc, sd_token: str) -> tuple:
    """
    Return (R [3,3], t [3]) for sensor-frame → ego-frame transform.
    Both R and t come from calibrated_sensor record.
    """
    sd = nusc.get("sample_data", sd_token)
    cs = nusc.get("calibrated_sensor", sd["calibrated_sensor_token"])
    return quat_to_rot(cs["rotation"]), np.array(cs["translation"], dtype=np.float64)


def camera_intrinsic(nusc, sd_token: str) -> np.ndarray:
    """Return K [3×3] for a camera sample_data token."""
    sd = nusc.get("sample_data", sd_token)
    cs = nusc.get("calibrated_sensor", sd["calibrated_sensor_token"])
    return np.array(cs["camera_intrinsic"], dtype=np.float64)


# ── Radar point cloud loader ──────────────────────────────────────────────────

def load_radar(nusc, sd_token: str) -> dict:
    """
    Load radar point cloud from a sample_data token.

    Returns dict:
      xyz      [3, N]  position in radar sensor frame [m]
      vr       [N]     radial velocity toward sensor (+ = approaching) [m/s]
      rcs      [N]     radar cross-section [dBsm]
      range    [N]     Euclidean range from sensor [m]
    """
    from nuscenes.utils.data_classes import RadarPointCloud

    sd   = nusc.get("sample_data", sd_token)
    path = os.path.join(nusc.dataroot, sd["filename"])
    pts  = RadarPointCloud.from_file(path).points  # [18, N]

    xyz     = pts[:3, :]          # x, y, z
    vx_comp = pts[8,  :]          # compensated velocity x [m/s]
    vy_comp = pts[9,  :]          # compensated velocity y [m/s]
    rcs     = pts[5,  :]          # RCS [dBsm]

    r  = np.hypot(xyz[0], xyz[1]).clip(min=1e-3)
    vr = -(vx_comp * xyz[0] + vy_comp * xyz[1]) / r   # positive = approaching

    return {"xyz": xyz, "vr": vr, "rcs": rcs, "range": r}


# ── Camera image loader ───────────────────────────────────────────────────────

def load_image(nusc, sd_token: str) -> np.ndarray:
    """Load camera image as [H, W, 3] uint8 numpy array."""
    from PIL import Image
    sd   = nusc.get("sample_data", sd_token)
    path = os.path.join(nusc.dataroot, sd["filename"])
    return np.array(Image.open(path))


# ── Projection ────────────────────────────────────────────────────────────────

def project(
    radar_xyz:  np.ndarray,    # [3, N] radar sensor frame
    R_r2e: np.ndarray, t_r2e: np.ndarray,   # radar  → ego
    R_c2e: np.ndarray, t_c2e: np.ndarray,   # camera → ego (inverse applied)
    K: np.ndarray,                           # [3, 3] camera intrinsic
) -> tuple:
    """
    Project radar points to image pixels.

    Returns
    -------
    uv    [2, N]  pixel coordinates (float, not rounded)
    depth [N]     camera-frame Z depth [m]
    valid [N]     bool — positive depth AND sensible range
    """
    p_ego = xform(radar_xyz, R_r2e, t_r2e)            # radar → ego
    p_cam = R_c2e.T @ (p_ego - t_c2e[:, None])        # ego   → camera

    depth = p_cam[2]
    valid = depth > 0.5                                # 50 cm minimum

    uv = np.full((2, radar_xyz.shape[1]), np.nan)
    if valid.any():
        proj        = K @ (p_cam[:, valid] / depth[valid])
        uv[:, valid] = proj[:2]

    return uv, depth, valid


def in_image(uv: np.ndarray, W: int, H: int, margin: int = 5) -> np.ndarray:
    """Bool mask: pixel inside image rectangle."""
    return (
        (uv[0] >= margin) & (uv[0] < W - margin) &
        (uv[1] >= margin) & (uv[1] < H - margin)
    )


# ── Velocity colormap ─────────────────────────────────────────────────────────

def vel_color(vr: np.ndarray, vmax: float = 10.0) -> np.ndarray:
    """
    Radial velocity → RGB (float 0-1).
      approaching (vr > 0) → red
      static      (vr = 0) → white
      receding    (vr < 0) → blue
    """
    t   = np.clip(vr / vmax, -1.0, 1.0)
    rgb = np.ones((len(vr), 3), dtype=np.float64)

    pos = t > 0                         # approaching → reduce G and B
    rgb[pos, 1] = 1.0 - t[pos]
    rgb[pos, 2] = 1.0 - t[pos]

    neg = t < 0                         # receding    → reduce R and G
    rgb[neg, 0] = 1.0 + t[neg]
    rgb[neg, 1] = 1.0 + t[neg]

    return rgb


# ── Single-frame visualization ────────────────────────────────────────────────

def draw_single(
    img: np.ndarray,
    uv:  np.ndarray,     # [2, M] pixels of in-image radar returns
    vr:  np.ndarray,     # [M]
    rcs: np.ndarray,     # [M]
    depth: np.ndarray,   # [M]
    scene_name: str,
    out_path: str,
):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches

    H, W = img.shape[:2]
    fig, ax = plt.subplots(figsize=(W / 100, H / 100), dpi=100)
    ax.imshow(img)

    colors = vel_color(vr)
    rcs_n  = np.clip((rcs - rcs.min()) / (np.ptp(rcs) + 1e-3), 0, 1)
    radii  = (8 + rcs_n * 16).astype(int)           # 8–24 px

    for i in range(len(vr)):
        ax.add_patch(plt.Circle(
            (uv[0, i], uv[1, i]), radii[i],
            color=colors[i], alpha=0.88, linewidth=0,
        ))

    # Colorbar
    sm = plt.cm.ScalarMappable(
        cmap=plt.cm.RdBu_r,
        norm=plt.Normalize(vmin=-10, vmax=10),
    )
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, fraction=0.02, pad=0.01)
    cbar.set_label("Radial velocity [m/s]\n(+ approaching  /  − receding)",
                   fontsize=9)

    legend_patches = [
        mpatches.Patch(color="#FF4444", label="Approaching"),
        mpatches.Patch(color="#FFFFFF", label="Static",
                       linewidth=0.8, edgecolor="gray"),
        mpatches.Patch(color="#4444FF", label="Receding"),
        mpatches.Patch(color="gray",   label="○ size ∝ RCS"),
    ]
    ax.legend(handles=legend_patches, loc="upper left",
              fontsize=9, framealpha=0.75)

    ax.set_title(
        f"RADAR_FRONT → CAM_FRONT  |  {scene_name}\n"
        f"{len(vr)} returns  |  "
        f"range {depth.min():.1f}–{depth.max():.1f} m  |  "
        f"vel {vr.min():.1f}–{vr.max():.1f} m/s",
        fontsize=10,
    )
    ax.axis("off")

    plt.tight_layout(pad=0.3)
    fig.savefig(out_path, dpi=100, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved → {os.path.abspath(out_path)}")


# ── 6-frame temporal strip ────────────────────────────────────────────────────

def draw_strip(frames: list, out_path: str):
    """
    frames: list of dicts {img, uv, vr, depth, t_offset}
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n   = len(frames)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 3))
    if n == 1:
        axes = [axes]

    for ax, f in zip(axes, frames):
        ax.imshow(f["img"])
        colors = vel_color(f["vr"])
        for i in range(f["uv"].shape[1]):
            ax.add_patch(plt.Circle(
                (f["uv"][0, i], f["uv"][1, i]), 5,
                color=colors[i], alpha=0.85, linewidth=0,
            ))
        ax.set_title(
            f"t+{f['t_offset']:.1f}s\n{f['uv'].shape[1]} returns",
            fontsize=8,
        )
        ax.axis("off")

    fig.suptitle(
        "RADAR_FRONT → CAM_FRONT  (nuScenes) — Temporal Strip",
        fontsize=11, fontweight="bold",
    )
    plt.tight_layout()
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  Strip saved → {os.path.abspath(out_path)}")


# ── Scene traversal ───────────────────────────────────────────────────────────

def collect_keyframe_tokens(nusc, scene_idx: int) -> list:
    """
    Return ordered list of (sample_token, timestamp) for all keyframes
    in a scene.
    """
    scene = nusc.scene[scene_idx]
    tokens, timestamps = [], []

    token = scene["first_sample_token"]
    while token:
        sample = nusc.get("sample", token)
        tokens.append(token)
        timestamps.append(sample["timestamp"])
        token = sample["next"]

    return list(zip(tokens, timestamps))


# ── Single sample processing ──────────────────────────────────────────────────

def process_sample(nusc, sample_token: str) -> dict | None:
    """
    Project RADAR_FRONT onto CAM_FRONT for one sample.

    Returns dict with projected data, or None if no in-image returns.
    """
    sample = nusc.get("sample", sample_token)

    # Check sensors present
    if "RADAR_FRONT" not in sample["data"] or "CAM_FRONT" not in sample["data"]:
        print("  [skip] RADAR_FRONT or CAM_FRONT not in sample")
        return None

    sd_radar = sample["data"]["RADAR_FRONT"]
    sd_cam   = sample["data"]["CAM_FRONT"]

    # Load data
    radar = load_radar(nusc, sd_radar)
    img   = load_image(nusc, sd_cam)
    K     = camera_intrinsic(nusc, sd_cam)
    H, W  = img.shape[:2]

    # Extrinsics
    R_r2e, t_r2e = sensor_extrinsic(nusc, sd_radar)
    R_c2e, t_c2e = sensor_extrinsic(nusc, sd_cam)

    # Project
    uv, depth, valid = project(radar["xyz"], R_r2e, t_r2e, R_c2e, t_c2e, K)

    # Keep only in-image returns
    keep = valid & in_image(uv, W, H)
    if not keep.any():
        print("  [skip] no radar returns in camera FOV")
        return None

    return {
        "img":   img,
        "uv":    uv[:, keep],
        "vr":    radar["vr"][keep],
        "rcs":   radar["rcs"][keep],
        "depth": depth[keep],
        "K":     K,
        "R_r2e": R_r2e, "t_r2e": t_r2e,
        "R_c2e": R_c2e, "t_c2e": t_c2e,
    }


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="nuScenes RADAR_FRONT → CAM_FRONT projection"
    )
    parser.add_argument(
        "--dataroot", required=True,
        help="Root directory of nuScenes dataset  (contains 'v1.0-mini/' etc.)",
    )
    parser.add_argument(
        "--version", default="v1.0-mini",
        choices=["v1.0-mini", "v1.0-trainval", "v1.0-test"],
        help="Dataset version  (default: v1.0-mini)",
    )
    parser.add_argument(
        "--scene",  type=int, default=0,
        help="Scene index  (default: 0)",
    )
    parser.add_argument(
        "--sample", type=int, default=5,
        help="Keyframe index within scene for detail view  (default: 5)",
    )
    parser.add_argument(
        "--strip-frames", type=int, default=6,
        help="Number of frames in temporal strip  (default: 6)",
    )
    args = parser.parse_args()

    # ── Load nuScenes ─────────────────────────────────────────────────────────
    try:
        from nuscenes.nuscenes import NuScenes
    except ImportError:
        print("[ERROR] nuscenes-devkit not installed.")
        print("        pip install nuscenes-devkit")
        sys.exit(1)

    print(f"=== nuScenes Camera–Radar Projection ===\n")
    print(f"Loading {args.version} from {args.dataroot} ...")
    nusc = NuScenes(version=args.version, dataroot=args.dataroot, verbose=False)

    n_scenes = len(nusc.scene)
    print(f"  {n_scenes} scenes  |  {len(nusc.sample)} samples total\n")

    if args.scene >= n_scenes:
        print(f"[ERROR] scene index {args.scene} out of range (0–{n_scenes-1})")
        sys.exit(1)

    scene_name = nusc.scene[args.scene]["name"]
    print(f"Scene [{args.scene}]: {scene_name}")

    # Collect keyframe tokens
    keyframes = collect_keyframe_tokens(nusc, args.scene)
    t0        = keyframes[0][1] / 1e6   # µs → s
    print(f"  {len(keyframes)} keyframes  "
          f"({(keyframes[-1][1] - keyframes[0][1]) / 1e6:.1f} s)\n")

    # ── Detail frame ──────────────────────────────────────────────────────────
    fidx = min(args.sample, len(keyframes) - 1)
    print(f"Processing detail frame [{fidx}] ...")
    detail = process_sample(nusc, keyframes[fidx][0])

    if detail is not None:
        n_ret = detail["uv"].shape[1]
        print(f"  {n_ret} returns in image  "
              f"|  range {detail['depth'].min():.1f}–{detail['depth'].max():.1f} m  "
              f"|  vel {detail['vr'].min():.1f}–{detail['vr'].max():.1f} m/s")

        # Calibration summary (what an interviewer would ask about)
        print(f"\n  Calibration (sensor → ego):")
        print(f"    Radar  t = {detail['t_r2e']}")
        print(f"    Camera t = {detail['t_c2e']}")
        print(f"    K[0,0] = {detail['K'][0,0]:.1f} px  "
              f"(FOV ≈ {2*np.degrees(np.arctan(detail['img'].shape[1]/2/detail['K'][0,0])):.1f}°)")

        out_single = os.path.join(os.path.dirname(__file__), "nuscenes_projection.png")
        draw_single(
            img      = detail["img"],
            uv       = detail["uv"],
            vr       = detail["vr"],
            rcs      = detail["rcs"],
            depth    = detail["depth"],
            scene_name = scene_name,
            out_path = out_single,
        )
    else:
        print("  [!] Detail frame had no in-image returns — try a different --sample index")

    # ── Temporal strip ────────────────────────────────────────────────────────
    n_strip = min(args.strip_frames, len(keyframes))
    step    = max(1, len(keyframes) // n_strip)
    indices = list(range(0, len(keyframes), step))[:n_strip]

    print(f"\nBuilding {n_strip}-frame temporal strip ...")
    strip_frames = []
    for i in indices:
        tok, ts = keyframes[i]
        d = process_sample(nusc, tok)
        if d is None:
            continue
        strip_frames.append({
            "img":      d["img"],
            "uv":       d["uv"],
            "vr":       d["vr"],
            "t_offset": (ts / 1e6) - t0,
        })
        print(f"  frame {i:>3}  t+{(ts/1e6)-t0:.1f}s  "
              f"→ {d['uv'].shape[1]} returns in image")

    if strip_frames:
        out_strip = os.path.join(os.path.dirname(__file__), "nuscenes_strip.png")
        draw_strip(strip_frames, out_strip)

    # ── Summary ───────────────────────────────────────────────────────────────
    print(f"\n=== Projection Complete ===")
    print(f"Scene : {scene_name}")
    print(f"Sensor: RADAR_FRONT → CAM_FRONT")
    print(f"Transform: radar sensor → ego (calibrated_sensor) → camera sensor → pixel (K)")
    print(f"Velocity:  vx_comp/vy_comp → radial vel (ego-motion compensated)")


if __name__ == "__main__":
    main()
