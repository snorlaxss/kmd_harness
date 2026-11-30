"""Conservative RGB-D workspace culling before 6D pose inference."""
import numpy as np


def outside_masks(masks, depth, scale, intrinsics, base_from_camera, bounds, margin):
    """Return original mask indices whose visible points all miss the expanded box on one axis."""
    if bounds is None or base_from_camera is None or not np.isfinite(scale) or scale <= 0:
        return set()
    if depth.shape != (intrinsics.height, intrinsics.width):
        return set()
    fx, fy, cx, cy = intrinsics.fx, intrinsics.fy, intrinsics.cx, intrinsics.cy
    if not np.isfinite([fx, fy, cx, cy, margin]).all() or min(fx, fy) <= 0 or margin < 0:
        return set()
    axes = [i for i, axis in enumerate("xyz") if axis + "_min" in bounds]
    low = np.array([bounds["xyz"[i] + "_min"] for i in axes])
    high = np.array([bounds["xyz"[i] + "_max"] for i in axes])
    if not np.isfinite([low, high]).all() or np.any(low > high):
        return set()
    outside = set()
    for index, mask in enumerate(masks):
        v, u = np.nonzero(mask)
        z = depth[v, u] * scale
        valid = np.isfinite(z) & (z > 0)
        count = np.count_nonzero(valid)
        if count < 32 or count < 0.9 * len(z):
            continue
        z = z[valid]
        points = np.column_stack(((u[valid] - cx) * z / fx, (v[valid] - cy) * z / fy, z))
        base = points @ base_from_camera[:3, :3].T + base_from_camera[:3, 3]
        coords = base[:, axes]
        if np.any(coords.max(axis=0) < low - margin) or np.any(coords.min(axis=0) > high + margin):
            outside.add(index)
    return outside
