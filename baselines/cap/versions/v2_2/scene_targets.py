"""Task-specific targets from RGB and calibrated depth; no simulator object state."""
import numpy as np
from scipy.ndimage import binary_closing, find_objects, label
from scipy.signal import find_peaks
from scipy.spatial.transform import Rotation


def box_bounds(box, shape):
    height, width = shape[:2]
    x0, y0, x1, y1 = box
    return (max(0, int(x0)), max(0, int(y0)),
            min(width, int(np.ceil(x1))), min(height, int(np.ceil(y1))))


def plate_bowl_pair(rgb, candidates):
    best, best_score = None, -np.inf
    for plate in candidates["plate"]:
        x0, y0, x1, y1 = box_bounds(plate["box"], rgb.shape)
        pixels = rgb[y0:y1, x0:x1].astype(np.int16)
        if pixels.size == 0:
            continue
        r, g, b = np.moveaxis(pixels, -1, 0)
        rim = (r > 90) & (r - g > 18) & (r - b > 20) & (g - b < 17)
        pale = (b > 130) & (r - b < 24)
        plate_fit = float(rim.mean() * pale.mean())
        if plate_fit < 0.001:
            continue
        plate_xy = np.asarray(plate["xyz"][:2])
        for bowl in candidates["bowl"]:
            bowl_xy = np.asarray(bowl["xyz"][:2])
            d_plate = np.linalg.norm(bowl_xy - plate_xy)
            if d_plate < 0.060:
                continue
            for cup in candidates["ramekin"]:
                cup_xy = np.asarray(cup["xyz"][:2])
                if np.linalg.norm(cup_xy - bowl_xy) < 0.060:
                    continue
                mid = (plate_xy + cup_xy) / 2
                score = 9 * plate_fit - np.linalg.norm(bowl_xy - mid) + 0.12*cup["score"]
                if score > best_score:
                    best_score = score
                    best = {"plate":plate,"bowl":bowl,"ramekin":cup}
    return best


def drawer_target(rgb, world, cabinet, table, eef):
    if cabinet is None:
        return None
    x0, y0, x1, y1 = box_bounds(cabinet["box"], rgb.shape)
    width, height = x1 - x0, y1 - y0
    # Handles can extend past the cabinet box. Inspect the near face and its left edge.
    left, right = max(0, x0 - width//9), min(rgb.shape[1], x0+width//3)
    top, bottom = y0+height//7, y0+4*height//5
    pixels = rgb[top:bottom, left:right].astype(np.int16)
    neutral = (np.ptp(pixels, axis=-1) < 14) & (pixels.mean(-1) > 41) & (pixels.mean(-1) < 150)
    yy, xx = np.nonzero(neutral)
    points = world[yy+top, xx+left]
    if len(points) < 30:
        return None
    bins = np.arange(table + 0.02, table + 0.32, 0.004)
    histogram, edges = np.histogram(points[:,2], bins=bins)
    peaks, _ = find_peaks(histogram, prominence=8, distance=10)
    if len(peaks) < 3:
        return None
    strongest = sorted(peaks, key=lambda p: histogram[p], reverse=True)[:3]
    center_z = edges[sorted(strongest)[1]] + 0.002
    level = np.abs(points[:,2] - center_z) < 0.010
    near_face = np.median(points[level, 1]) if np.any(level) else 0
    level &= np.abs(points[:,1] - near_face) < 0.025
    band = points[level]
    if len(band) < 12:
        return None
    center = np.median(band, axis=0)
    center[2] -= 0.004
    horizontal = band[:,:2]
    _, _, axes = np.linalg.svd(horizontal - horizontal.mean(axis=0), full_matrices=False)
    normal = np.array([-axes[0,1], axes[0,0]])
    if np.dot(normal, np.asarray(eef[:2]) - center[:2]) < 0:
        normal *= -1
    handle_x, handle_y = xx[level]+left, yy[level]+top
    handle = {"xyz": center.tolist(), "box": [int(handle_x.min()), int(handle_y.min()),
              int(handle_x.max()),int(handle_y.max())], "source":"middle_metal_handle"}
    return handle, normal


def drawer_orientation(outward, current_quat):
    inward = np.array([-outward[0], -outward[1], 0.0])
    current = Rotation.from_quat(current_quat)
    options = []
    for closing in (np.array([0.,0.,1.]), np.array([0.,0.,-1.])):
        rotation = Rotation.from_matrix(np.column_stack((np.cross(closing, inward), closing, inward)))
        options.append(rotation)
    return min(options, key=lambda desired: (desired * current.inv()).magnitude()).as_rotvec()


def long_can_boxes(rgb):
    """Use the visible blue soup label and the stacked red/green sauce label."""
    r, g, b = np.moveaxis(np.asarray(rgb, dtype=np.int16), -1, 0)
    blue = (b-r >= 14) & (b-g >= 6) & (r <= 67) & (b >= 29)
    lid = (b-r >= 5) & (b-r <= 22) & (b-g >= 2) & (r >= 28) & (r <= 96)
    red = (r-g >= 18) & (r-b >= 16) & (r >= 37)
    green = (g-r >= 12) & (g-b >= 12) & (g >= 27)
    results = {"soup":[], "sauce":[]}
    for name, mask in (("soup", blue), ("sauce", lid)):
        components, _ = label(binary_closing(mask))
        for index, (rows, cols) in enumerate(find_objects(components), 1):
            x0, x1, y0, y1 = cols.start, cols.stop, rows.start, rows.stop
            w, h = x1-x0, y1-y0
            if not (11 <= w <= 36 and 5 <= h <= 35):
                continue
            py, px = np.nonzero((components[rows,cols] == index) & mask[rows,cols])
            if len(py) < 48:
                continue
            if name == "soup":
                region = (py+y0, px+x0)
                intensity = int(np.median((b-r)[region]))
                neutral_lid = lid[max(0,y0-w//2):min(len(r),y0+2),x0:x1]
                support = float(neutral_lid.mean()) if neutral_lid.size else 0.0
                if intensity < 22 or np.median(r[region]) > 43:
                    continue
                score = intensity/60 + support
                box = [x0-2,y0-w//3,x1+2,y1+3]
            else:
                x = slice(x0+w//5,x1-w//5)
                is_red = red[y1:y1+w//2,x]
                is_green = green[y1+w//4:y1+w,x]
                if not is_red.size or not is_green.size or is_red.mean() < 0.15 or is_green.mean() < 0.12:
                    continue
                score = float(is_red.mean()+is_green.mean())
                box = [x0-2,y0-2,x1+2,y1+w]
            results[name].append({"box":list(box_bounds(box,rgb.shape)), "score":score,
                                  "label_pixels":(py+y0,px+x0), "source":f"{name}_appearance"})
    return {k:sorted(v,key=lambda d:d["score"],reverse=True) for k,v in results.items()}


def soup_lid_center(world, table, candidate):
    rows, cols = candidate["label_pixels"]
    u = int(np.median(cols))
    v = int(np.percentile(rows, 10))
    radius = max(4, int(np.ptp(cols)//2))
    window = world[max(0,v-radius):v+4,max(0,u-radius):u+radius]
    lid = window[(window[...,2] > table+0.072) & (window[...,2] < table+0.114)]
    if len(lid) < 10:
        return None
    return np.median(lid, axis=0)


def bowl_rim(world, table, bowl, eef_quat):
    x0,y0,x1,y1 = box_bounds(bowl["box"],world.shape)
    points = world[y0:y1,x0:x1].reshape(-1,3)
    estimate = np.asarray(bowl["xyz"][:2])
    inside = np.linalg.norm(points[:,:2]-estimate,axis=1) < 0.082
    rim = points[inside & (points[:,2] > max(table+0.026,bowl["top"]-0.012))
                 & (points[:,2] < bowl["top"]+0.009)]
    if len(rim) < 12:
        return None
    edges = np.percentile(rim,[8,92],axis=0)
    center = edges.mean(axis=0)[:2]
    jaw = Rotation.from_quat(eef_quat).as_matrix()[:2,1].copy()
    jaw /= np.linalg.norm(jaw)
    radius = float(np.clip(np.percentile(np.abs((rim[:,:2]-center) @ jaw),90), 0.034, 0.055))
    return center, jaw*radius, max(table+0.017, float(np.median(rim[:,2]))-0.022)
