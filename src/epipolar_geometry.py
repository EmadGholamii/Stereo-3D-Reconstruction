"""Fundamental matrix with RANSAC and a normalized eight-point refit."""
import cv2
import numpy as np


def _homogeneous(points):
    return np.column_stack((points, np.ones(len(points))))


def _normalize(points):
    center = points.mean(axis=0)
    mean_radius = np.linalg.norm(points - center, axis=1).mean()
    if mean_radius < 1e-12:
        raise ValueError("Degenerate point configuration.")
    s = np.sqrt(2) / mean_radius
    T = np.array([[s, 0, -s * center[0]], [0, s, -s * center[1]], [0, 0, 1]])
    return (T @ _homogeneous(points).T).T[:, :2], T


def eight_point(pts0, pts1):
    """Hartley-normalized linear estimation and rank-two enforcement."""
    if len(pts0) != len(pts1) or len(pts0) < 8:
        raise ValueError("At least eight paired points required.")
    p, T0 = _normalize(np.asarray(pts0, dtype=float))
    q, T1 = _normalize(np.asarray(pts1, dtype=float))
    x, y = p.T
    u, v = q.T
    A = np.column_stack((u*x, u*y, u, v*x, v*y, v, x, y, np.ones(len(x))))
    if np.linalg.matrix_rank(A) < 8:
        raise ValueError("Degenerate correspondences: design matrix has rank below eight.")
    _, _, Vt = np.linalg.svd(A, full_matrices=len(A) < 9)
    F = Vt[-1].reshape(3, 3)
    U, s, Vt = np.linalg.svd(F)
    s[-1] = 0
    F = T1.T @ (U @ np.diag(s) @ Vt) @ T0
    return F / np.linalg.norm(F)


def estimate_fundamental(pts0, pts1, threshold=1.0, confidence=0.99):
    if len(pts0) != len(pts1) or len(pts0) < 8 or threshold <= 0:
        raise ValueError("At least eight pairs and a positive RANSAC threshold required.")
    F, mask = cv2.findFundamentalMat(pts0, pts1, cv2.FM_RANSAC, threshold, confidence)
    if F is None or F.shape != (3, 3) or mask is None:
        raise ValueError("Fundamental matrix estimation failed.")
    inliers = mask.ravel().astype(bool)
    if inliers.sum() < 8:
        raise ValueError("Too few RANSAC inliers.")
    return eight_point(pts0[inliers], pts1[inliers]), inliers


def sampson_distance(F, pts0, pts1):
    """Approximate geometric distance in pixels (square root of Sampson error)."""
    x, y = _homogeneous(pts0), _homogeneous(pts1)
    Fx, Fty = x @ F.T, y @ F
    numerator = np.sum(y * Fx, axis=1) ** 2
    denominator = np.sum(Fx[:, :2] ** 2 + Fty[:, :2] ** 2, axis=1)
    return np.sqrt(np.divide(numerator, denominator, out=np.full_like(numerator, np.inf),
                             where=denominator > 1e-20))


def epipoles(F):
    """Left and right epipoles, in homogeneous image coordinates."""
    U, _, Vt = np.linalg.svd(F)
    return Vt[-1], U[:, -1]
