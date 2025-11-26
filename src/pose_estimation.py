"""Calibrated essential matrix and cheirality-based relative pose."""
import cv2
import numpy as np


def essential_matrix(F, K0, K1):
    E = K1.T @ F @ K0
    U, s, Vt = np.linalg.svd(E)
    mean = (s[0] + s[1]) / 2
    if mean < 1e-12:
        raise ValueError("Degenerate essential matrix.")
    return U @ np.diag([mean, mean, 0.0]) @ Vt


def normalize_points(points, K):
    # Middlebury images are rectified; distortion is assumed negligible.
    homogeneous = np.column_stack((points, np.ones(len(points))))
    rays = np.linalg.solve(K, homogeneous.T).T
    return rays[:, :2] / rays[:, 2, None]


def recover_pose(E, pts0, pts1, K0, K1):
    """Input must contain only F-RANSAC inliers; return the pose mask."""
    p = normalize_points(pts0, K0)
    q = normalize_points(pts1, K1)
    count, R, t, mask = cv2.recoverPose(E, p, q, np.eye(3))
    if count < 8:
        raise ValueError("Pose recovery found fewer than eight cheirality inliers.")
    return R, t.ravel() / np.linalg.norm(t), mask.ravel().astype(bool)
