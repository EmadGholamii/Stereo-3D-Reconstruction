"""Linear triangulation, two-view quality checks and PLY export."""
from pathlib import Path
import cv2
import numpy as np


def projection_matrices(K0, K1, R, t):
    return K0 @ np.column_stack((np.eye(3), np.zeros(3))), K1 @ np.column_stack((R, t))


def project(points, P):
    p = np.column_stack((points, np.ones(len(points)))) @ P.T
    with np.errstate(divide="ignore", invalid="ignore"):
        return p[:, :2] / p[:, 2, None]


def reconstruct(pts0, pts1, K0, K1, R, t, max_error=3.0, min_parallax=0.1):
    """Return all candidate points, joint validity mask, projections and errors."""
    if max_error <= 0 or min_parallax < 0:
        raise ValueError("Quality thresholds must be nonnegative; error must be positive.")
    P0, P1 = projection_matrices(K0, K1, R, t)
    h = cv2.triangulatePoints(P0, P1, pts0.T, pts1.T).T
    valid_w = np.abs(h[:, 3]) > 1e-12
    xyz = np.full((len(h), 3), np.nan)
    xyz[valid_w] = h[valid_w, :3] / h[valid_w, 3, None]
    xyz1 = xyz @ R.T + t
    p0, p1 = project(xyz, P0), project(xyz, P1)
    e0 = np.linalg.norm(p0 - pts0, axis=1)
    e1 = np.linalg.norm(p1 - pts1, axis=1)
    center1 = -R.T @ t
    ray1 = xyz - center1
    with np.errstate(divide="ignore", invalid="ignore"):
        cos_angle = np.sum(xyz * ray1, axis=1) / (
            np.linalg.norm(xyz, axis=1) * np.linalg.norm(ray1, axis=1))
        parallax = np.degrees(np.arccos(np.clip(cos_angle, -1, 1)))
    valid = (valid_w & np.isfinite(xyz).all(axis=1) & (xyz[:, 2] > 0) & (xyz1[:, 2] > 0)
             & (e0 <= max_error) & (e1 <= max_error) & (parallax >= min_parallax))
    return xyz, valid, p0, p1, e0, e1, parallax


def sample_colors(image, pixels):
    h, w = image.shape[:2]
    xy = np.rint(pixels).astype(int)
    xy[:, 0] = np.clip(xy[:, 0], 0, w - 1)
    xy[:, 1] = np.clip(xy[:, 1], 0, h - 1)
    return image[xy[:, 1], xy[:, 0], ::-1]


def write_ply(path, points, colors):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if points.shape != colors.shape or points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("Points and RGB colors must be paired Nx3 arrays.")
    if not np.isfinite(points).all():
        raise ValueError("Cannot export non-finite vertices.")
    header = ("ply\nformat ascii 1.0\n"
              f"element vertex {len(points)}\n"
              "property float x\nproperty float y\nproperty float z\n"
              "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
    with path.open("w", encoding="ascii", newline="\n") as f:
        f.write(header)
        np.savetxt(f, np.column_stack((points, colors)), fmt=["%.9g"]*3 + ["%d"]*3)
