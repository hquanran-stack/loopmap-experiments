"""Fit an indoor floor in LoopMap coordinates and level the entire glTF scene."""

from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import trimesh


def fit_floor(points, poses):
    """Return (up, height) for up @ point = height, or None if poorly supported."""
    # Ordered points use OpenCV axes (right, down, forward). The cross product
    # faces the observer, so an upward surface can be distinguished from a ceiling.
    grid = points[:, ::4, ::4]
    dx = grid[:, 1:-1, 2:] - grid[:, 1:-1, :-2]
    dy = grid[:, 2:, 1:-1] - grid[:, :-2, 1:-1]
    xyz = grid[:, 1:-1, 1:-1]
    normals = np.cross(dy, dx)
    lengths = np.linalg.norm(normals, axis=-1)
    valid = np.isfinite(xyz).all(-1) & np.isfinite(lengths) & (lengths > 0)
    normals = normals[valid] / lengths[valid, None]
    cameras = poses[:, :3, 3]
    up = -poses[:, :3, 1].mean(axis=0)
    if np.linalg.norm(up) < 0.25 or len(normals) < 100:
        return None
    up /= np.linalg.norm(up)
    # Camera up is only a prior. Refine with increasingly parallel surfaces.
    minimum = max(60, len(normals) // 100)
    for cutoff in (0.65, 0.83, 0.95, 0.97):
        aligned = normals[normals @ up > cutoff]
        if len(aligned) < minimum:
            return None
        up = aligned.mean(axis=0)
        up /= np.linalg.norm(up)

    # Work in relative units. Seed the lower surface below the cameras to
    # avoid fitting a large tabletop, then trim outliers around the fitted plane.
    scale = np.median(np.linalg.norm((xyz - cameras[:, None, None])[valid], axis=1))
    horizontal = normals @ up > 0.94
    candidates = xyz[valid][horizontal].astype(np.float64)
    views = np.nonzero(valid)[0][horizontal]
    below = candidates @ up < np.percentile(cameras @ up, 10)
    candidates, views = candidates[below], views[below]
    if len(candidates) < minimum or not np.isfinite(scale) or scale <= 0:
        return None
    height = np.percentile(candidates @ up, 8)
    for band in (0.09, 0.05, 0.03, 0.02):
        mask = np.abs(candidates @ up - height) < band * scale
        if mask.sum() < minimum or len(np.unique(views[mask])) < 2:
            return None
        support = candidates[mask]
        values, axes = np.linalg.eigh(np.cov(support.T))
        axis = axes[:, 0]
        if values[1] < (0.05 * scale) ** 2 or abs(axis @ up) < 0.98:
            return None
        up = axis if axis @ up > 0 else -axis
        height = support.mean(axis=0) @ up
    if np.percentile(cameras @ up, 5) <= height:
        return None
    return up, height


def floor_transform(up, height, origin):
    """OpenCV normal to glTF +Y, accounting for the exporter's recentering."""
    y = up * [1, -1, -1]
    x = np.cross(y, [0, 0, 1])
    if np.linalg.norm(x) < 1e-6:
        x = np.cross(y, [1, 0, 0])
    x /= np.linalg.norm(x)
    transform = np.eye(4)
    transform[:3, :3] = [x, y, np.cross(x, y)]
    transform[1, 3] = -(height + y @ origin)
    return transform


def level_scene(source: Path) -> Path:
    """Cache a separate leveled GLB, keeping the upstream files intact."""
    raw = source.with_name("K_stop.npz")
    target = source.with_name(f"leveled_{source.name}")
    if target.exists() and target.stat().st_mtime_ns >= max(
        raw.stat().st_mtime_ns, source.stat().st_mtime_ns
    ):
        return target
    with np.load(raw, allow_pickle=False) as data:
        poses = data["camera_to_world"]
        floor = fit_floor(data["points"], poses)
    if floor is None:
        return source
    scene = trimesh.load_scene(source, process=False)
    # Origin in the centered glTF file is recovered from camera 0.
    origin = scene.graph["camera_000"][0][:3, 3] - poses[0, :3, 3] * [1, -1, -1]
    scene.apply_transform(floor_transform(*floor, origin))
    with NamedTemporaryFile(dir=source.parent, delete_on_close=False) as tmp:
        tmp.write(scene.export(file_type="glb"))
        tmp.close()
        Path(tmp.name).replace(target)
    return target
