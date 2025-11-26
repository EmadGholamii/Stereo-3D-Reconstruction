"""Image loading and SIFT feature extraction."""
from pathlib import Path
import cv2


def load_images(left, right):
    images = []
    for path in (left, right):
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"Missing stereo image: {path}")
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Cannot decode image: {path}")
        images.append(image)
    return tuple(images)


def detect_sift(image, nfeatures=0):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    keypoints, descriptors = cv2.SIFT_create(nfeatures=nfeatures).detectAndCompute(gray, None)
    if descriptors is None or len(keypoints) < 8:
        raise ValueError("Too few SIFT features for two-view geometry.")
    return keypoints, descriptors
