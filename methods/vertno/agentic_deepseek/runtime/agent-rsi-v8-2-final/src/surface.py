"""Fit a local vertical drawer front from a calibrated depth image and three observed bars."""
import numpy as np


def depth_points(depth, intrinsics, camera):
    z = np.asarray(depth, dtype=float).squeeze()
    intrinsics = np.asarray(intrinsics, dtype=float)
    camera = np.asarray(camera, dtype=float)
    y, x = np.indices(z.shape)
    cam = np.stack(((x-intrinsics[0, 2])*z/intrinsics[0, 0],
                    (y-intrinsics[1, 2])*z/intrinsics[1, 1], z), axis=-1)
    return cam @ camera[:3, :3].T + camera[:3, 3]


def front_surface(grid, anchors, rough, bars=()):
    rough = np.asarray(rough[:2], dtype=float)
    rough = rough / np.linalg.norm(rough)
    bar = np.array([-rough[1], rough[0]])
    points = grid[1:-1, 1:-1]
    dx = grid[1:-1, 2:] - grid[1:-1, :-2]
    dy = grid[2:, 1:-1] - grid[:-2, 1:-1]
    normals = np.cross(dx, dy)
    size = np.linalg.norm(normals, axis=2)
    normals /= np.maximum(size, 1e-12)[:, :, None]
    normals *= np.where(normals[:, :, :2] @ rough >= 0, 1., -1.)[:, :, None]
    center = np.mean(anchors, axis=0)
    delta = points - center
    offset = delta[:, :, :2] @ rough
    low, high = sorted(anchors[:, 2])
    valid = ((size > 1e-8) & (abs(normals[:, :, 2]) < .15) &
             (normals[:, :, :2] @ rough > .60) & (np.linalg.norm(dx, axis=2) < .026) &
             (np.linalg.norm(dy, axis=2) < .026) & (abs(delta[:, :, :2] @ bar) < .08) &
             (points[:, :, 2] > low-.014) & (points[:, :, 2] < high+.014) &
             (offset < -.003) & (offset > -.085))
    for level in (low, (low+high)/2, high):
        valid &= abs(points[:, :, 2]-level) > .010
    if valid.sum() < 20:
        return None
    observations = normals[valid, :2]
    normal = np.median(observations, axis=0)
    normal /= np.linalg.norm(normal)
    agree = observations @ normal >= np.cos(np.deg2rad(8))
    if agree.mean() < .60:
        return None
    tangent = np.array([-normal[1], normal[0]])
    axes = []
    for cloud in bars:
        if len(cloud) >= 10:
            values, vectors = np.linalg.eigh(np.cov(cloud[:, :2], rowvar=False))
            if values[-1] > 1.7*max(values[0], 1e-8):
                axes.append(abs(vectors[:, -1] @ tangent))
    if bars and (len(axes) < 2 or np.median(axes) < np.cos(np.deg2rad(20))):
        return None
    wall = points[valid][agree]
    plane = np.median(wall, axis=0)
    return np.r_[normal, 0.], plane, int(len(wall))
