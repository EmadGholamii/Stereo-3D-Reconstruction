"""Generate an original, deterministic non-planar synthetic stereo test scene."""
from pathlib import Path
import json
import cv2
import numpy as np


def create_sample(directory, seed=12):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    w, h = 1000, 720
    K0 = np.array([[800., 0, 500], [0, 800, 360], [0, 0, 1]])
    K1 = np.array([[810., 0, 493], [0, 805, 358], [0, 0, 1]])
    R, _ = cv2.Rodrigues(np.array([0.002, 0.006, -0.002]))
    t = np.array([-0.40, 0.006, 0.012])
    canvases = [np.full((h, w, 3), (37, 39, 43), np.uint8) for _ in range(2)]
    tile_size = 100
    corner_pixels = np.array([[0, 0], [99, 0], [99, 99], [0, 99]], np.float32)

    def project(xyz, K):
        q = xyz @ K.T
        return (q[:, :2] / q[:, 2, None]).astype(np.float32)

    tiles = []
    for row in range(5):
        for col in range(7):
            u, v = 170 + col * 120, 100 + row * 125
            z = rng.uniform(4.0, 11.0)
            center = np.array([(u - 500) * z / 800, (v - 360) * z / 800, z])
            half = 40 * z / 800
            corners = center + half * np.array([[-1,-1,0],[1,-1,0],[1,1,0],[-1,1,0]])
            base = rng.integers(60, 200, 3).tolist()
            patch = np.full((tile_size, tile_size, 3), base, dtype=np.uint8)
            cv2.rectangle(patch, (1, 1), (98, 98), (210, 220, 230), 2)
            for _ in range(42):
                c = rng.integers(0, 255, 3).tolist()
                p = tuple(rng.integers(8, 92, 2))
                radius = int(rng.integers(2, 10))
                cv2.circle(patch, p, radius, c, -1, cv2.LINE_AA)
            for _ in range(9):
                p = tuple(rng.integers(5, 95, 2))
                q = tuple(rng.integers(5, 95, 2))
                cv2.line(patch, p, q, rng.integers(5, 250, 3).tolist(), 2, cv2.LINE_AA)
            cv2.putText(patch, f"{row}{col}", (20, 58), cv2.FONT_HERSHEY_DUPLEX,
                        .9, (250,250,250), 2, cv2.LINE_AA)
            tiles.append((z, corners, patch))
    for _, corners, patch in sorted(tiles, key=lambda a: a[0], reverse=True):
        for canvas, xyz, K in zip(canvases, [corners, corners @ R.T + t], [K0,K1]):
            dst = project(xyz, K)
            H = cv2.getPerspectiveTransform(corner_pixels, dst)
            warped = cv2.warpPerspective(patch, H, (w,h))
            mask = cv2.warpPerspective(np.full((100,100),255,np.uint8), H, (w,h),
                                       flags=cv2.INTER_NEAREST) > 0
            canvas[mask] = warped[mask]
    for name, image in zip(["im0.png", "im1.png"], canvases):
        if not cv2.imwrite(str(directory/name), image):
            raise OSError(f"Could not write {name}")
    def fmt(K):
        return "[" + "; ".join(" ".join(f"{v:g}" for v in row) for row in K) + "]"
    (directory/"calib.txt").write_text(
        f"cam0={fmt(K0)}\ncam1={fmt(K1)}\nbaseline={np.linalg.norm(t)*1000:.10f}\nwidth={w}\nheight={h}\n", encoding="utf-8")
    (directory/"ground_truth.json").write_text(json.dumps({
        "description":"Procedural synthetic textured cards at varying depths, not Middlebury",
        "seed":seed, "rotation":R.tolist(), "translation_m":t.tolist(),
        "baseline_mm":float(np.linalg.norm(t)*1000), "K0":K0.tolist(),"K1":K1.tolist(),
        "depth_range_m":[4,11]
    }, indent=2)+"\n", encoding="utf-8")
    return directory
