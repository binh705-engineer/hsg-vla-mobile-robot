"""Camera geometry for the real Astra Pro (numpy only, used by both the ROS side and the detector venv).

The Astra Pro's RGB comes from a separate UVC camera. Depth may or may not be registered to it (depth_align), and the
UVC image may be mirrored (skid_robot_v2 ships a mirror_color_image.py). So nothing here assumes alignment: depth is
re-projected into the RGB image with the two intrinsics and the TF between the two optical frames.
"""
from __future__ import annotations

import numpy as np


def depth_in_rgb(depth: np.ndarray, K_d, K_rgb, T_rgb_depth: np.ndarray, rgb_hw: tuple[int, int],
                 step: int = 2) -> np.ndarray:
    """Depth image (metres, its own frame) -> sparse depth map in RGB pixels (metres along the RGB optical axis).

    z-buffered: the nearest point wins. step subsamples depth pixels (2 is plenty for box medians).
    """
    K_d = np.asarray(K_d, float).reshape(3, 3)
    K_rgb = np.asarray(K_rgb, float).reshape(3, 3)
    H, W = rgb_hw
    v, u = np.mgrid[0:depth.shape[0]:step, 0:depth.shape[1]:step]
    z = depth[v, u]
    ok = (z > 0.2) & (z < 10.0)
    u, v, z = u[ok].astype(float), v[ok].astype(float), z[ok]
    P = np.stack([(u - K_d[0, 2]) * z / K_d[0, 0], (v - K_d[1, 2]) * z / K_d[1, 1], z, np.ones_like(z)])
    Q = (T_rgb_depth @ P)[:3]
    front = Q[2] > 0.1
    Q = Q[:, front]
    pu = np.round(K_rgb[0, 0] * Q[0] / Q[2] + K_rgb[0, 2]).astype(int)
    pv = np.round(K_rgb[1, 1] * Q[1] / Q[2] + K_rgb[1, 2]).astype(int)
    inside = (pu >= 0) & (pu < W) & (pv >= 0) & (pv < H)
    pu, pv, zz = pu[inside], pv[inside], Q[2][inside]
    out = np.full((H, W), np.inf, np.float32)
    np.minimum.at(out, (pv, pu), zz.astype(np.float32))
    # fill the holes left by subsampling: an empty pixel takes its nearest (smallest) 3x3 neighbour
    if step > 1:
        pad = np.pad(out, 1, constant_values=np.inf)
        neigh = np.min(np.stack([pad[dy:dy + H, dx:dx + W] for dy in range(3) for dx in range(3)]), axis=0)
        out = np.where(np.isfinite(out), out, neigh)
    out[~np.isfinite(out)] = 0.0
    return out


def box_depth(dmap: np.ndarray, box, frac: float = 0.3) -> float | None:
    """Robust depth of a box: 30th percentile of the valid depths in its central region (nearer than the
    background that leaks in around chair legs and table tops)."""
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    w, h = (x1 - x0) * frac, (y1 - y0) * frac
    patch = dmap[int(max(0, cy - h)):int(cy + h) + 1, int(max(0, cx - w)):int(cx + w) + 1]
    vals = patch[patch > 0.2]
    if vals.size < 5:
        return None
    return float(np.percentile(vals, 30))


def box_to_frame(box, z: float, K_rgb, T_frame_rgb: np.ndarray) -> np.ndarray:
    """Centre of a box at depth z -> 3-D point in the target frame of T_frame_rgb."""
    K = np.asarray(K_rgb, float).reshape(3, 3)
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    p = np.array([(cx - K[0, 2]) * z / K[0, 0], (cy - K[1, 2]) * z / K[1, 1], z, 1.0])
    return (T_frame_rgb @ p)[:3]


def _grad(a: np.ndarray) -> np.ndarray:
    gx = np.zeros_like(a)
    gy = np.zeros_like(a)
    gx[:, 1:-1] = a[:, 2:] - a[:, :-2]
    gy[1:-1] = a[2:] - a[:-2]
    return np.hypot(gx, gy)


def mirror_score(rgb: np.ndarray, dmap: np.ndarray) -> dict:
    """Do RGB edges line up with depth edges as-is or after a left-right flip of the RGB image?

    Returns the correlation of the two edge maps for both cases. A clearly higher 'flipped' value means the UVC image
    is mirrored and must be flipped before detection (record_views.py --flip-rgb).
    """
    g = rgb.astype(np.float32).mean(axis=2)
    valid = dmap > 0
    d = np.where(valid, dmap, 0.0)
    de = _grad(d) * (valid & np.roll(valid, 1, 1) & np.roll(valid, -1, 1))
    de = (de > 0.15).astype(np.float32)          # depth jumps > 15 cm

    def corr(img):
        ge = _grad(img)
        m = valid
        a, b = ge[m], de[m]
        if a.std() < 1e-6 or b.std() < 1e-6:
            return 0.0
        return float(np.corrcoef(a, b)[0, 1])

    return dict(as_is=round(corr(g), 4), flipped=round(corr(g[:, ::-1]), 4))
