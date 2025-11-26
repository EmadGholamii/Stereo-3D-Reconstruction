"""Brute-force L2 matching, Lowe ratio filtering and point extraction."""
import cv2
import numpy as np


def match_features(des0, des1, ratio=0.75):
    if not 0 < ratio < 1:
        raise ValueError("Lowe ratio must be between zero and one.")
    if len(des0) < 8 or len(des1) < 2:
        raise ValueError("Insufficient descriptors.")
    knn = cv2.BFMatcher(cv2.NORM_L2).knnMatch(des0, des1, k=2)
    raw = [pair[0] for pair in knn if pair]
    good = [pair[0] for pair in knn if len(pair) == 2 and pair[0].distance < ratio * pair[1].distance]
    if len(good) < 8:
        raise ValueError("Fewer than eight matches survived Lowe filtering.")
    return raw, good


def matched_points(kp0, kp1, matches):
    return (np.asarray([kp0[m.queryIdx].pt for m in matches], dtype=np.float64),
            np.asarray([kp1[m.trainIdx].pt for m in matches], dtype=np.float64))
