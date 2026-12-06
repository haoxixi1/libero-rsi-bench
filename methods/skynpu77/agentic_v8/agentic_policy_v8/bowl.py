"""Fit a visible bowl rim and align the pinch with the current jaw direction."""
import numpy as np
from scipy import ndimage
from scipy.spatial.transform import Rotation

from .cans import CanScene


def rim_grasp(obs, click, plate, ramekin):
    scene = CanScene(obs)
    point = np.asarray(click, dtype=float)
    if point.shape != (2,) or not np.all((point >= 0) & (point <= 1000)):
        raise ValueError("Invalid bowl point")
    height, width = scene.z.shape
    u, v = point * [(width-1)/1000, (height-1)/1000]
    midpoint = (plate[:2] + ramekin[:2]) / 2
    mask = ((scene.z > scene.table + .023) & (scene.z < scene.table + .082)
            & (np.ptp(scene.rgb, axis=-1) < 34))
    labels, count = ndimage.label(mask, structure=np.ones((3, 3)))
    candidates = []
    for index in range(1, count + 1):
        region = labels == index
        if np.count_nonzero(region) < 80:
            continue
        pixels = scene.cloud[region]
        top = np.quantile(pixels[:, 2], .95)
        rim = pixels[pixels[:, 2] > top - .005]
        if len(rim) < 14:
            continue
        xy = rim[:, :2]
        origin = xy.mean(axis=0)
        xy = xy - origin
        system = np.column_stack((2 * xy, np.ones(len(xy))))
        params, _, rank, _ = np.linalg.lstsq(system, np.sum(xy*xy, axis=1), rcond=None)
        if rank < 3:
            continue
        center = params[:2] + origin
        distances = np.linalg.norm(rim[:, :2] - center, axis=1)
        radius = np.median(distances)
        if not .035 < radius < .080 or np.std(distances) > .009:
            continue
        nearest = np.min((scene.cols[region]-u)**2 + (scene.rows[region]-v)**2)
        relation_error = np.linalg.norm(center - midpoint)
        if relation_error < .15:
            score = relation_error + .15 * np.sqrt(nearest) / width
            candidates.append((score, center, radius, top))
    if not candidates:
        raise ValueError("No circular rim near the proposed bowl")
    _, center, radius, top = min(candidates, key=lambda c: c[0])
    jaw = Rotation.from_quat(obs['eef_quat']).as_matrix()[:2, 1].copy()
    jaw /= np.linalg.norm(jaw)
    if np.dot(scene.eef[:2] - center, jaw) < 0:
        jaw = -jaw
    offset = jaw * (.70 * (radius - .004))
    pinch = np.r_[center + offset, top - .021]
    return pinch, offset, top
