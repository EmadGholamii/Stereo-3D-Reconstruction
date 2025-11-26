"""Diagnostic plots from a single reconstruction run."""
from pathlib import Path
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from .epipolar_geometry import epipoles


def _save(fig, path):
    fig.savefig(path, dpi=135, bbox_inches="tight")
    plt.close(fig)


def _pair(images, titles, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 6), layout="constrained")
    for ax, image, title in zip(axes, images, titles):
        ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        ax.set_title(title)
        ax.axis("off")
    _save(fig, path)


def draw_features(im0, im1, kp0, kp1, out):
    imgs = [cv2.drawKeypoints(im, kp, None, color=(42, 220, 100),
                              flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
            for im, kp in [(im0, kp0), (im1, kp1)]]
    _pair(imgs, [f"Left: {len(kp0)} SIFT keypoints", f"Right: {len(kp1)} SIFT keypoints"], out)


def draw_matching(im0, im1, kp0, kp1, raw, good, inlier, out, seed):
    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(3, 1, figsize=(12, 11), layout="constrained")
    for ax, matches, name in zip(axes, [raw, good, inlier],
                                 ["Initial nearest neighbors", "Lowe ratio", "RANSAC inliers"]):
        ids = rng.choice(len(matches), size=min(80, len(matches)), replace=False)
        image = cv2.drawMatches(im0, kp0, im1, kp1, [matches[i] for i in ids], None,
                                matchColor=(50, 230, 120), flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
        ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        ax.set_title(f"{name}: {len(matches)} (showing {len(ids)})")
        ax.axis("off")
    _save(fig, out)


def clip_line(line, width, height):
    """Intersect ax+by+c=0 with image bounds without dividing by zero."""
    a, b, c = line
    candidates = []
    if abs(b) > 1e-12:
        for x in (0, width - 1):
            y = -(a * x + c) / b
            if 0 <= y <= height - 1:
                candidates.append((x, int(round(y))))
    if abs(a) > 1e-12:
        for y in (0, height - 1):
            x = -(b * y + c) / a
            if 0 <= x <= width - 1:
                candidates.append((int(round(x)), y))
    unique = list(dict.fromkeys(candidates))
    return unique[:2] if len(unique) >= 2 else None


def draw_epipolar(im0, im1, pts0, pts1, F, out, seed):
    rng = np.random.default_rng(seed)
    ids = rng.choice(len(pts0), min(10, len(pts0)), replace=False)
    p, q = pts0[ids], pts1[ids]
    a, b = im0.copy(), im1.copy()
    colors = rng.integers(65, 256, size=(len(ids), 3)).tolist()
    e0, e1 = epipoles(F)
    names = []
    for im, points, other, matrix, e, side in [(a, p, q, F.T, e0, "Left"), (b, q, p, F, e1, "Right")]:
        h, w = im.shape[:2]
        for point, corresponding, color in zip(points, other, colors):
            ends = clip_line(matrix @ np.r_[corresponding, 1], w, h)
            if ends:
                cv2.line(im, *ends, color, 2, cv2.LINE_AA)
            cv2.circle(im, tuple(np.rint(point).astype(int)), 5, color, -1)
        if abs(e[2]) < 1e-9:
            label = "epipole at infinity"
        else:
            xy = e[:2] / e[2]
            label = f"epipole ({xy[0]:.0f}, {xy[1]:.0f})"
            if 0 <= xy[0] < w and 0 <= xy[1] < h:
                cv2.circle(im, tuple(np.rint(xy).astype(int)), 10, (0, 0, 255), 3)
            else:
                label += " outside frame"
        names.append(f"{side}: {label}")
    _pair([a, b], names, out)


def draw_reprojections(im0, im1, pts0, pts1, p0, p1, out, seed):
    rng = np.random.default_rng(seed)
    ids = rng.choice(len(pts0), min(100, len(pts0)), replace=False)
    fig, axes = plt.subplots(1, 2, figsize=(12, 6), layout="constrained")
    for ax, im, observed, predicted, name in zip(axes, [im0, im1], [pts0, pts1], [p0, p1], ["Left", "Right"]):
        ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
        ax.scatter(*observed[ids].T, s=35, facecolors="none", edgecolors="#00ff99", label="Observed")
        ax.scatter(*predicted[ids].T, s=14, c="#ff754d", marker="+", label="Reprojected")
        ax.set_title(name)
        ax.axis("off")
        ax.legend(loc="lower right", fontsize=8)
    _save(fig, out)


def draw_cloud(points, colors, unit, out):
    fig = plt.figure(figsize=(9, 7), layout="constrained")
    ax = fig.add_subplot(111, projection="3d")
    ax.scatter(points[:, 0], points[:, 2], -points[:, 1], c=colors/255, s=4)
    ax.set(xlabel=f"X ({unit})", ylabel=f"Depth Z ({unit})", zlabel=f"Height -Y ({unit})",
           title=f"Sparse 3D reconstruction ({len(points):,} validated points)")
    ax.set_box_aspect(np.maximum(np.ptp(points[:, [0, 2, 1]], axis=0), 1e-6))
    ax.view_init(elev=20, azim=-65)
    _save(fig, out)
