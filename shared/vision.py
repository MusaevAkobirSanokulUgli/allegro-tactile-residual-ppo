"""Calibrated RGB-D segmentation utilities. Quaternion convention: WXYZ."""

import numpy as np, cv2
from scipy.spatial.transform import Rotation


def as_numpy(x):
    return x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)


def wxyz(r):
    q = r.as_quat()
    return q[[3, 0, 1, 2]]


def matrix(q):
    return Rotation.from_quat(as_numpy(q)[[1, 2, 3, 0]]).as_matrix()


def look_at(camera, eye, target):
    eye = np.array(eye, float)
    z = np.array(target) - eye
    z /= np.linalg.norm(z)
    up = np.array([0.0, 0.0, 1.0])
    if abs(z @ up) > 0.98:
        up = np.array([0.0, 1.0, 0.0])
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    camera.set_world_pose(
        eye, wxyz(Rotation.from_matrix(np.column_stack([x, y, z]))), camera_axes="ros"
    )


def locate(rgb, depth, K, T, color="red", minimum=8, red_saturation=110):
    K = as_numpy(K)
    depth = as_numpy(depth)
    hsv = cv2.cvtColor(rgb[:, :, :3], cv2.COLOR_RGB2HSV)
    if color == "red":
        mask = (
            ((hsv[:, :, 0] < 12) | (hsv[:, :, 0] > 170))
            & (hsv[:, :, 1] > red_saturation)
            & (hsv[:, :, 2] > 65)
        )
    elif color == "green":
        mask = (
            (hsv[:, :, 0] > 35)
            & (hsv[:, :, 0] < 85)
            & (hsv[:, :, 1] > 95)
            & (hsv[:, :, 2] > 60)
        )
    else:
        raise ValueError(color)
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(mask.astype("uint8"))
    if n < 2:
        return None, {"valid": False, "reason": "no_component"}, rgb
    k = 1 + np.argmax(stats[1:, 4])
    x, y, w, h, count = stats[k]
    mask = labels == k
    valid = mask & np.isfinite(depth) & (depth > 0.01) & (depth < 30)
    if valid.sum() < minimum:
        return None, {"valid": False, "reason": "insufficient_depth"}, rgb
    yy, xx = np.nonzero(valid)
    zz = depth[yy, xx]
    points = np.column_stack(
        [(xx - K[0, 2]) / K[0, 0] * zz, (yy - K[1, 2]) / K[1, 1] * zz, zz]
    )
    world = points @ T[:3, :3].T + T[:3, 3]
    center = np.median(world, axis=0)
    annotated = rgb[:, :, :3].copy()
    cv2.rectangle(
        annotated, (int(x), int(y)), (int(x + w), int(y + h)), (0, 255, 100), 2
    )
    return (
        center,
        {
            "valid": True,
            "pixels": int(valid.sum()),
            "bbox": [int(v) for v in [x, y, w, h]],
            "depth_m": float(np.median(zz)),
        },
        annotated,
    )


def transform(camera):
    p, q = camera.get_world_pose(camera_axes="ros")
    t = np.eye(4)
    t[:3, :3] = matrix(q)
    t[:3, 3] = as_numpy(p)
    return t
